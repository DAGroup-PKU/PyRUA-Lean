//! Piped RGB24 or planar I420. Keep one frame in flight and measure through
//! actual remote RTP depacketization and decoding, not write_sample completion.
use std::io::Read;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, ensure};
use freefall::backend::sim_bridge::{SCREEN, SimBridgeBackend};
use image::{ExtendedColorType, codecs::jpeg::JpegEncoder};
use openh264::{
    decoder::Decoder,
    encoder::Encoder,
    formats::{YUVBuffer, YUVSource},
};
use serde_json::json;
use tokio::{sync::mpsc, time::timeout};
use webrtc::media::Sample;
use webrtc::rtp::{codecs::h264::H264Packet, packetizer::Depacketizer};
use webrtc::rtp_transceiver::rtp_codec::RTPCodecType;
use webrtc::track::{
    track_local::track_local_static_sample::TrackLocalStaticSample, track_remote::TrackRemote,
};

use crate::{
    encode_frame, encoder,
    raw::{Format, H, W},
    send,
};

pub(super) type Tracks = mpsc::Receiver<Arc<TrackRemote>>;

pub(crate) struct Receiver {
    tracks: Tracks,
    receiver: Option<Arc<TrackRemote>>,
    decoder: Decoder,
    access_unit: Vec<u8>,
}

impl Receiver {
    pub(super) fn new(tracks: Tracks) -> Result<Self> {
        Ok(Self {
            tracks,
            receiver: None,
            decoder: Decoder::new()?,
            access_unit: Vec::new(),
        })
    }

    pub(crate) async fn transfer(
        &mut self,
        sender: &TrackLocalStaticSample,
        sample: &Sample,
    ) -> Result<Option<[u8; 4]>> {
        timeout(Duration::from_secs(3), async {
            sender.write_sample(sample).await?;
            self.receive().await
        })
        .await
        .context("loopback RTP timeout")?
    }

    async fn receive(&mut self) -> Result<Option<[u8; 4]>> {
        if self.receiver.is_none() {
            let track = self.tracks.recv().await.context("missing H.264 track")?;
            ensure!(track.kind() == RTPCodecType::Video, "expected video");
            self.receiver = Some(track);
        }
        let track = self.receiver.as_ref().unwrap();
        let mut depacketizer = H264Packet::default();
        self.access_unit.clear();
        loop {
            let (pkt, _) = track.read_rtp().await?;
            ensure!(pkt.header.payload_type == 102, "wrong H.264 PT");
            self.access_unit
                .extend_from_slice(&depacketizer.depacketize(&pkt.payload)?);
            if pkt.header.marker {
                break;
            }
        }
        let pic = self
            .decoder
            .decode(&self.access_unit)?
            .context("missing decoded picture")?;
        // A desktop JPEG can have other dimensions. Decode it to keep the
        // reference chain current, but only probe the simulation layout.
        if pic.dimensions() != (W, H) {
            return Ok(None);
        }
        let luma = |x: usize, y: usize| pic.y()[y * pic.strides().0 + x];
        Ok(Some([
            luma(416, 312),
            luma(1056, 156),
            luma(1056, 468),
            luma(640, 672),
        ]))
    }
}

pub(super) struct Stream {
    sender: Arc<TrackLocalStaticSample>,
    receiver: Receiver,
    encoder: Encoder,
    raw: Vec<u8>,
    rgb_scratch: Option<YUVBuffer>,
    jpeg: Vec<u8>,
    previous: Instant,
    index: u64,
}

impl Stream {
    pub(super) fn new(sender: Arc<TrackLocalStaticSample>, tracks: Tracks) -> Result<Self> {
        Ok(Self {
            sender,
            receiver: Receiver::new(tracks)?,
            encoder: encoder()?,
            raw: Vec::new(),
            rgb_scratch: None,
            jpeg: Vec::new(),
            previous: Instant::now(),
            index: 0,
        })
    }

    pub(super) async fn transfer(
        &mut self,
        tag: [u8; 4],
        reader: &mut impl Read,
        backend: &SimBridgeBackend,
    ) -> Result<()> {
        let jpeg = &tag == b"JPG3";
        let format = if jpeg {
            Format::Rgb24
        } else {
            Format::from_tag(&tag).context("unknown frame format")?
        };
        let captured = Instant::now();
        self.raw.resize(format.size(), 0);
        reader.read_exact(&mut self.raw)?;
        let start = Instant::now();
        let data = if jpeg {
            // Comparison only: same RGB bytes and JPEG quality as xcap, without a desktop.
            self.jpeg.clear();
            JpegEncoder::new_with_quality(&mut self.jpeg, 80).encode(
                &self.raw,
                SCREEN.width,
                SCREEN.height,
                ExtendedColorType::Rgb8,
            )?;
            encode_frame(&mut self.encoder, &self.jpeg)?
        } else {
            format.encode(&mut self.encoder, &mut self.rgb_scratch, &self.raw)?
        };
        let encoded = Instant::now();
        self.index += 1;
        if data.is_empty() {
            send(json!({"kind":"skipped","frame":self.index}));
            return Ok(());
        }
        let bytes = data.len();
        let duration =
            (encoded - self.previous).clamp(Duration::from_millis(1), Duration::from_millis(250));
        self.previous = encoded;
        let sample = Sample {
            data,
            duration,
            ..Default::default()
        };
        let luma = self
            .receiver
            .transfer(&self.sender, &sample)
            .await?
            .context("wrong frame dimensions")?;
        let decoded = Instant::now();
        backend.frame(self.index);
        send(
            json!({"kind":"frame","frame":self.index,"bytes":bytes,"luma":luma,
            "read_us":(start - captured).as_micros(),"encode_us":(encoded - start).as_micros(),
            "transport_decode_us":(decoded - encoded).as_micros()}),
        );
        Ok(())
    }
}
