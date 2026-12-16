//! External simulator I/O for the native session. Never wait for a frame on the
//! control path: the adapter may send a result instead of the next picture.
use std::{
    io::{self, Read},
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};
use tokio::{
    sync::{Notify, mpsc},
    time::timeout,
};

use super::{Packet, Session};
use crate::backend::sim_bridge::{SCREEN, SimBridgeBackend, upstream_event};

struct Frame {
    id: u64,
    payload: Vec<u8>,
}

struct Latest {
    frame: Arc<Mutex<Option<Frame>>>,
    changed: mpsc::Sender<()>,
}

pub(super) struct SimPipe {
    backend: SimBridgeBackend,
    sending: Mutex<Option<u64>>,
    sent: Notify,
    start: Instant,
}

fn emit(msg: Value) {
    println!("{msg}");
}

fn read_records(
    mut input: impl Read,
    latest: &Latest,
    events: &mpsc::Sender<Result<Value>>,
) -> Result<()> {
    let pixels = (SCREEN.width * SCREEN.height) as usize;
    let mut id = 0u64;
    let mut tag = [0; 4];
    while input.read(&mut tag[..1])? != 0 {
        input
            .read_exact(&mut tag[1..])
            .context("truncated sim-pipe tag")?;
        let len = match &tag {
            b"I420" => pixels * 3 / 2,
            b"RGB3" => pixels * 3,
            b"EVNT" => {
                let mut header = [0; 4];
                input.read_exact(&mut header)?;
                let size = u32::from_be_bytes(header) as usize;
                ensure!((1..=8192).contains(&size), "invalid sim-pipe event size");
                let mut json = vec![0; size];
                input
                    .read_exact(&mut json)
                    .context("truncated sim-pipe event")?;
                let event = serde_json::from_slice(&json).context("invalid sim-pipe JSON")?;
                if events.blocking_send(Ok(event)).is_err() {
                    break;
                }
                continue;
            }
            _ => bail!("expected I420, RGB3 or EVNT"),
        };
        id += 1;
        // Reserve the worker's type and sequence header in the same allocation as the planes.
        let mut payload = vec![0; 12 + len];
        payload[..4].copy_from_slice(&tag);
        payload[4..12].copy_from_slice(&id.to_be_bytes());
        input
            .read_exact(&mut payload[12..])
            .context("truncated sim-pipe frame")?;
        let old = latest.frame.lock().unwrap().replace(Frame { id, payload });
        if let Some(old) = old {
            emit(json!({"kind":"skipped","frame":old.id,"reason":"superseded"}));
        }
        if let Err(mpsc::error::TrySendError::Closed(_)) = latest.changed.try_send(()) {
            break;
        }
    }
    Ok(())
}

impl SimPipe {
    pub(super) fn new(start: Instant) -> Self {
        Self {
            backend: SimBridgeBackend::new(start),
            sending: Mutex::new(None),
            sent: Notify::new(),
            start,
        }
    }

    pub(super) async fn run(&self, session: &Session<'_>) -> Result<()> {
        let latest = Arc::new(Mutex::new(None));
        let (changed, mut frames_ready) = mpsc::channel(1);
        let input = Latest {
            frame: latest.clone(),
            changed,
        };
        let (tx, mut events) = mpsc::channel(32);
        // Like terminal mode, a detached blocking reader cannot delay runtime shutdown on SIGINT.
        std::thread::Builder::new()
            .name("sim-pipe".into())
            .spawn(move || {
                if let Err(e) = read_records(io::stdin().lock(), &input, &tx) {
                    let _ = tx.blocking_send(Err(e));
                }
            })?;
        emit(json!({"kind":"ready", "loopback":session.opts.sim_loopback,
            "width":SCREEN.width, "height":SCREEN.height}));
        let frames = async {
            // The producer owns the clock. Keep one in flight and only its newest successor.
            while frames_ready.recv().await.is_some() {
                let Some(frame) = latest.lock().unwrap().take() else {
                    continue;
                };
                *self.sending.lock().unwrap() = Some(frame.id);
                session
                    .outgoing
                    .send(Packet::Frame(frame.payload, session.last_frame.clone()))
                    .await
                    .context("media worker closed")?;
                timeout(Duration::from_secs(4), self.sent.notified())
                    .await
                    .context("raw frame delivery stalled")?;
            }
            Ok::<(), anyhow::Error>(())
        };
        let controls = async {
            while let Some(event) = events.recv().await {
                self.control(session, event?).await?;
            }
            Ok(())
        };
        tokio::try_join!(controls, frames)?;
        Ok(())
    }

    async fn control(&self, session: &Session<'_>, event: Value) -> Result<()> {
        match event["type"].as_str() {
            Some("sim.result") => {
                if !self.backend.confirm(event) {
                    emit(json!({"kind":"ignored_result"}));
                }
            }
            Some("computer.commands" | "computer.ink" | "annotations.clear")
                if session.opts.sim_loopback =>
            {
                session
                    .send(json!({"kind":"sim_inject","event":event}))
                    .await?;
            }
            Some(_) => {
                if session.opts.sim_loopback {
                    emit(json!({"kind":"submitted","at_us":self.start.elapsed().as_micros()}));
                }
                session.event(upstream_event(event)).await?;
            }
            None => bail!("missing sim-pipe event type"),
        }
        Ok(())
    }

    pub(super) fn worker_event(&self, packet: &Value, loopback: bool) -> Result<bool> {
        match packet["kind"].as_str() {
            Some("sim_frame" | "sim_skipped") => {
                let id = self
                    .sending
                    .lock()
                    .unwrap()
                    .take()
                    .context("unsolicited frame acknowledgment")?;
                ensure!(packet["frame"] == id, "mismatched frame acknowledgment");
                if packet["kind"] == "sim_frame" {
                    // Pipe writes alone don't count: the worker must actually submit an encoded sample.
                    self.backend.frame(id);
                    let mut frame = packet.clone();
                    frame["kind"] = json!("frame");
                    emit(frame);
                } else {
                    emit(json!({"kind":"skipped","frame":id,"reason":"encoder"}));
                }
                self.sent.notify_one();
            }
            Some("sim_event") if loopback => {
                emit(
                    json!({"kind":"event","at_us":self.start.elapsed().as_micros(), "event":packet["event"]}),
                );
            }
            Some("stats" | "log") => {} // stdout is the simulator protocol, not a terminal
            _ => return Ok(false),
        }
        Ok(true)
    }

    pub(super) async fn commands(&self, session: &Session<'_>, event: &Value) -> Result<bool> {
        if session.opts.sim_loopback {
            emit(
                json!({"kind":"received","type":event["type"],"at_us":self.start.elapsed().as_micros()}),
            );
        }
        let Some(ack) = self.backend.handle(event, emit).await? else {
            return Ok(false);
        };
        let stop = event["updates"].as_array().is_some_and(|updates| {
            updates.iter().any(|u| {
                u["op"] == "ready"
                    && matches!(
                        u["command"]["type"].as_str(),
                        Some("computer.stop" | "computer.hangup")
                    )
                    && ack["results"].as_array().is_some_and(|rs| {
                        rs.iter().any(|r| {
                            r["command_id"] == u["command_id"] && r["status"] == "succeeded"
                        })
                    })
            })
        });
        session.event(ack).await?;
        Ok(stop)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn event_limit_is_inclusive_and_rejects_oversize_before_reading_payload() {
        let latest = Latest {
            frame: Arc::new(Mutex::new(None)),
            changed: mpsc::channel(1).0,
        };
        let (tx, mut rx) = mpsc::channel(1);
        let mut packet = b"EVNT".to_vec();
        packet.extend_from_slice(&8192_u32.to_be_bytes());
        packet.extend_from_slice(br#"{"type":"sim.result"}"#);
        packet.resize(8 + 8192, b' ');
        read_records(packet.as_slice(), &latest, &tx).unwrap();
        assert_eq!(rx.try_recv().unwrap().unwrap()["type"], "sim.result");
        packet[4..8].copy_from_slice(&8193_u32.to_be_bytes());
        let error = read_records(&packet[..8], &latest, &tx).unwrap_err();
        assert_eq!(error.to_string(), "invalid sim-pipe event size");
    }
}
