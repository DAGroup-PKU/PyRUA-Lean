//! Fixed-size simulation frames. The worker borrows pixels directly from the
//! input packet; the standalone bridge supplies the same pixels after its tag.
use anyhow::{Result, ensure};
use bytes::Bytes;
use freefall::backend::sim_bridge::SCREEN;
use openh264::{
    encoder::Encoder,
    formats::{RgbSliceU8, YUVBuffer, YUVSlices},
};

pub(crate) const W: usize = SCREEN.width as usize;
pub(crate) const H: usize = SCREEN.height as usize;
const N: usize = W * H;

#[derive(Clone, Copy)]
pub(crate) enum Format {
    I420,
    Rgb24,
}

impl Format {
    pub(crate) fn from_tag(tag: &[u8]) -> Option<Self> {
        match tag {
            b"I420" => Some(Self::I420),
            b"RGB3" => Some(Self::Rgb24),
            _ => None,
        }
    }

    pub(crate) fn size(self) -> usize {
        match self {
            Self::I420 => N * 3 / 2,
            Self::Rgb24 => N * 3,
        }
    }

    pub(crate) fn encode(
        self,
        encoder: &mut Encoder,
        rgb_scratch: &mut Option<YUVBuffer>,
        pixels: &[u8],
    ) -> Result<Bytes> {
        let encoded = match self {
            Self::I420 => {
                let (y, chroma) = pixels.split_at(N);
                let (u, v) = chroma.split_at(N / 4);
                let planes = YUVSlices::new((y, u, v), (W, H), (W, W / 2, W / 2));
                encoder.encode(&planes)?
            }
            Self::Rgb24 => {
                let scratch = rgb_scratch.get_or_insert_with(|| YUVBuffer::new(W, H));
                scratch.read_rgb8(RgbSliceU8::new(pixels, (W, H)));
                encoder.encode(scratch)?
            }
        };
        Ok(encoded.to_vec().into())
    }
}

pub(crate) struct Frame<'a> {
    pub index: u64,
    pub format: Format,
    pub pixels: &'a [u8],
}

impl<'a> Frame<'a> {
    pub(crate) fn parse(packet: &'a [u8]) -> Result<Option<Self>> {
        let Some(format) = packet.get(..4).and_then(Format::from_tag) else {
            return Ok(None);
        };
        ensure!(
            packet.len() == 12 + format.size(),
            "invalid raw frame length"
        );
        Ok(Some(Self {
            index: u64::from_be_bytes(packet[4..12].try_into()?),
            format,
            pixels: &packet[12..],
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raw_packets_require_exact_planes_and_big_endian_index() -> Result<()> {
        let mut buf = vec![0; 12 + 1280 * 720 * 3 + 1];
        buf[4..12].copy_from_slice(&[0x80, 0, 0, 0, 0, 0, 0, 7]);
        for (tag, size) in [(b"I420", 1_382_400), (b"RGB3", 2_764_800)] {
            buf[..4].copy_from_slice(tag);
            let frame = Frame::parse(&buf[..12 + size])?.unwrap();
            assert_eq!(frame.index, (1 << 63) | 7);
            assert_eq!(frame.pixels.len(), size);
            for len in [4, 11, 12 + size - 1, 12 + size + 1] {
                assert!(Frame::parse(&buf[..len]).is_err());
            }
        }
        assert!(Frame::parse(b"{}")?.is_none());
        Ok(())
    }
}
