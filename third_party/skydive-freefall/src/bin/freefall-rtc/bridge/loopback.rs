//! The regular worker's offline counterpart. All observations originate in
//! receiving callbacks or decoded RTP, including the initial session event.
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use tokio::{
    sync::{Notify, oneshot},
    time::timeout,
};
use webrtc::{data_channel::RTCDataChannel, peer_connection::RTCPeerConnection};

use super::{channel, close_peers, local_settings, negotiate, remote_peer, tracks, video};
use crate::{Mode, rtc_api, send};

pub(crate) struct Loopback {
    remote: RTCPeerConnection,
    pub(crate) controller: Arc<RTCDataChannel>,
    accepted: oneshot::Receiver<Instant>,
    pub(crate) video: video::Receiver,
    // Exactly one operation is outstanding: worker open, then one SCTP send
    // at a time in either direction. A callback may beat send_text's return.
    pub(crate) observed: Arc<Notify>,
}

impl Loopback {
    pub(crate) async fn connect(&mut self, local: &RTCPeerConnection) -> Result<()> {
        timeout(Duration::from_secs(8), async {
            negotiate(local, &self.remote).await?;
            (&mut self.accepted).await?;
            self.observed.notified().await;
            self.transmit(&self.controller, &json!({"type":"session.created"}))
                .await
        })
        .await
        .context("loopback negotiation timed out")?
    }

    pub(crate) async fn transmit(&self, channel: &RTCDataChannel, event: &Value) -> Result<()> {
        ensure!(event.is_object(), "expected data channel event object");
        timeout(Duration::from_secs(3), async {
            channel.send_text(event.to_string()).await?;
            // Await the receiver's NDJSON emission before reading a possible EOF.
            self.observed.notified().await;
            Ok(())
        })
        .await
        .context("loopback SCTP delivery timed out")?
    }
}

pub(crate) async fn run() -> Result<()> {
    let (api, opus, h264) = rtc_api(local_settings())?;
    let local = api.new_peer_connection(Default::default()).await?;
    let remote = remote_peer().await?;
    let (controller, accepted) = channel(&remote).await?;
    let observed = Arc::new(Notify::new());
    let delivered = observed.clone();
    controller.on_message(Box::new(move |msg| {
        let delivered = delivered.clone();
        Box::pin(async move {
            match serde_json::from_slice::<Value>(&msg.data) {
                Ok(event) => send(json!({"kind":"sim_event","event":event})),
                Err(_) => send(json!({"kind":"error","message":"invalid data channel JSON"})),
            }
            delivered.notify_one();
        })
    }));
    let mut peer = Loopback {
        video: video::Receiver::new(tracks(&remote))?,
        remote,
        controller,
        accepted,
        observed,
    };
    let result = crate::run(&local, opus, h264, Mode::Loopback(&mut peer)).await;
    let closed = close_peers(&local, &peer.remote).await;
    result.and(closed)
}
