//! A pair of local-only peers. No external signaling, ICE servers or device access.
pub(super) mod loopback;
mod video;

use std::io::{self, Read};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};
use bytes::Bytes;
use freefall::backend::sim_bridge::{SimBridgeBackend, upstream_event};
use serde_json::{Value, json};
use tokio::{
    sync::{mpsc, oneshot},
    time::timeout,
};
use webrtc::api::setting_engine::SettingEngine;
use webrtc::data_channel::RTCDataChannel;
use webrtc::ice::{mdns::MulticastDnsMode, network_type::NetworkType};
use webrtc::ice_transport::ice_connection_state::RTCIceConnectionState;
use webrtc::media::Sample;
use webrtc::peer_connection::{RTCPeerConnection, sdp::session_description::RTCSessionDescription};
use webrtc::rtp_transceiver::{
    rtp_codec::RTPCodecType, rtp_transceiver_direction::RTCRtpTransceiverDirection,
};
use webrtc::track::track_local::track_local_static_sample::TrackLocalStaticSample;

use super::{add_track, data_channel, rtc_api, send};

fn local_settings() -> SettingEngine {
    let mut settings = SettingEngine::default();
    settings.set_network_types(vec![NetworkType::Udp4]);
    settings.set_ice_multicast_dns_mode(MulticastDnsMode::Disabled);
    settings.set_include_loopback_candidate(true);
    settings.set_ip_filter(Box::new(|addr| addr == std::net::Ipv4Addr::LOCALHOST));
    settings
}

async fn remote_peer() -> Result<RTCPeerConnection> {
    Ok(rtc_api(local_settings())?
        .0
        .new_peer_connection(Default::default())
        .await?)
}

async fn describe(
    pc: &RTCPeerConnection,
    desc: RTCSessionDescription,
) -> Result<RTCSessionDescription> {
    let mut gather = pc.gathering_complete_promise().await;
    pc.set_local_description(desc).await?;
    gather.recv().await;
    let desc = pc
        .local_description()
        .await
        .context("no local description")?;
    let mut count = 0;
    for candidate in desc.sdp.lines().filter(|s| s.starts_with("a=candidate:")) {
        ensure!(
            candidate.split_whitespace().nth(4) == Some("127.0.0.1"),
            "non-loopback candidate"
        );
        count += 1;
    }
    ensure!(count > 0, "no loopback candidate");
    Ok(desc)
}

async fn negotiate(local: &RTCPeerConnection, remote: &RTCPeerConnection) -> Result<()> {
    let offer = describe(local, local.create_offer(None).await?).await?;
    remote.set_remote_description(offer).await?;
    let answer = describe(remote, remote.create_answer(None).await?).await?;
    local.set_remote_description(answer).await?;
    Ok(())
}

fn tracks(remote: &RTCPeerConnection) -> video::Tracks {
    let (tx, rx) = mpsc::channel(2);
    remote.on_track(Box::new(move |track, _, _| {
        let _ = tx.try_send(track);
        Box::pin(async {})
    }));
    rx
}

async fn close_peers(local: &RTCPeerConnection, remote: &RTCPeerConnection) -> Result<()> {
    let (a, b) = timeout(Duration::from_secs(3), async {
        tokio::join!(local.close(), remote.close())
    })
    .await
    .context("loopback shutdown timed out")?;
    a?;
    b?;
    Ok(())
}

async fn channel(
    pc: &RTCPeerConnection,
) -> Result<(Arc<RTCDataChannel>, oneshot::Receiver<Instant>)> {
    let dc = data_channel(pc).await?;
    let (tx, rx) = oneshot::channel();
    dc.on_open(Box::new(move || {
        Box::pin(async move {
            let _ = tx.send(Instant::now());
        })
    }));
    Ok((dc, rx))
}

fn events(
    local: &Arc<RTCDataChannel>,
    controller: &RTCDataChannel,
    backend: Arc<SimBridgeBackend>,
    start: Instant,
) {
    let reply = Arc::downgrade(local);
    local.on_message(Box::new(move |msg| {
        let backend = backend.clone();
        let reply = reply.upgrade();
        Box::pin(async move {
            let result: Result<()> = async {
                let at = start.elapsed().as_micros();
                let event: Value = serde_json::from_slice(&msg.data)?;
                send(json!({"kind":"received","type":event["type"],"at_us":at}));
                if let Some(ack) = backend.handle(&event, send).await? {
                    reply
                        .context("closed channel")?
                        .send_text(ack.to_string())
                        .await?;
                }
                Ok(())
            }
            .await;
            if result.is_err() {
                send(json!({"kind":"error","message":"command processing failed"}));
            }
        })
    }));
    controller.on_message(Box::new(move |msg| {
        Box::pin(async move {
            match serde_json::from_slice::<Value>(&msg.data) {
                Ok(event) => {
                    send(json!({"kind":"event","at_us":start.elapsed().as_micros(),"event":event}))
                }
                Err(_) => send(json!({"kind":"error","message":"invalid data channel JSON"})),
            }
        })
    }));
}

async fn control(
    event: Value,
    backend: &SimBridgeBackend,
    local: &RTCDataChannel,
    controller: &RTCDataChannel,
    start: Instant,
) -> Result<()> {
    match event["type"].as_str() {
        Some("sim.result") => {
            if !backend.confirm(event) {
                send(json!({"kind":"ignored_result"}));
            }
        }
        Some("computer.commands" | "computer.ink" | "annotations.clear") => {
            controller.send_text(event.to_string()).await?;
        }
        Some(_) => {
            send(json!({"kind":"submitted","at_us":start.elapsed().as_micros()}));
            local.send_text(upstream_event(event).to_string()).await?;
        }
        None => bail!("missing bridge event type"),
    }
    Ok(())
}

async fn audio_probe(audio: &TrackLocalStaticSample, tracks: &mut video::Tracks) -> Result<usize> {
    let mut encoder = opus::Encoder::new(48000, opus::Channels::Mono, opus::Application::Voip)?;
    let encoded = encoder.encode_vec(&[0; 960], 4000)?;
    audio
        .write_sample(&Sample {
            data: Bytes::from(encoded),
            duration: Duration::from_millis(20),
            ..Default::default()
        })
        .await?;
    let track = tracks.recv().await.context("no Opus track")?;
    ensure!(track.kind() == RTPCodecType::Audio, "wrong audio track");
    let (packet, _) = track.read_rtp().await?;
    ensure!(packet.header.payload_type == 111, "wrong Opus PT");
    let mut decoder = opus::Decoder::new(48000, opus::Channels::Mono)?;
    let samples = decoder.decode(&packet.payload, &mut [0; 5760], false)?;
    ensure!(samples == 960, "wrong Opus duration");
    Ok(samples)
}

pub(super) async fn run() -> Result<()> {
    let start = Instant::now();
    let (api, opus, h264) = rtc_api(local_settings())?;
    let local = api.new_peer_connection(Default::default()).await?;
    let remote = remote_peer().await?;
    let audio = add_track(&local, opus, "audio", RTCRtpTransceiverDirection::Sendrecv).await?;
    let video = add_track(&local, h264, "screen", RTCRtpTransceiverDirection::Sendonly).await?;
    let (display, opened) = channel(&local).await?;
    let (controller, accepted) = channel(&remote).await?;
    let backend = Arc::new(SimBridgeBackend::new(start));
    events(&display, &controller, backend.clone(), start);
    let mut tracks = tracks(&remote);
    let (connected, mut ice) = mpsc::channel(1);
    local.on_ice_connection_state_change(Box::new(move |state| {
        if matches!(
            state,
            RTCIceConnectionState::Connected | RTCIceConnectionState::Completed
        ) {
            let _ = connected.try_send(Instant::now());
        }
        Box::pin(async {})
    }));
    timeout(Duration::from_secs(8), async {
        negotiate(&local, &remote).await?;
        let sdp_us = start.elapsed().as_micros();
        let ice_us = (ice.recv().await.context("ICE closed")? - start).as_micros();
        let dc_us = (opened.await?.max(accepted.await?) - start).as_micros();
        let samples = audio_probe(&audio, &mut tracks).await?;
        send(
            json!({"kind":"ready","sdp_us":sdp_us,"ice_us":ice_us,"dc_us":dc_us,
            "peer":local.connection_state().to_string(),"sctp":local.sctp().state().to_string(),
            "channel":display.id(),"opus_samples":samples}),
        );
        Ok::<(), anyhow::Error>(())
    })
    .await
    .context("loopback negotiation timed out")??;

    let mut frames = video::Stream::new(video, tracks)?;
    let mut reader = io::stdin().lock();
    let mut tag = [0; 4];
    while reader.read(&mut tag[..1])? != 0 {
        reader.read_exact(&mut tag[1..])?;
        if &tag == b"EVNT" {
            let mut header = [0; 4];
            reader.read_exact(&mut header)?;
            let len = u32::from_be_bytes(header) as usize;
            ensure!((1..=16384).contains(&len), "invalid event length");
            let mut buf = vec![0; len];
            reader.read_exact(&mut buf)?;
            control(
                serde_json::from_slice(&buf)?,
                &backend,
                &display,
                &controller,
                start,
            )
            .await?;
        } else {
            frames.transfer(tag, &mut reader, &backend).await?;
        }
    }
    close_peers(&local, &remote).await
}
