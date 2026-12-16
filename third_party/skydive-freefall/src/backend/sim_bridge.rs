//! Ordered JSON relay. Only the simulator interprets commands and decides success.
use std::{
    collections::HashSet,
    sync::{
        Mutex,
        atomic::{AtomicU64, Ordering},
    },
    time::Instant,
};

use anyhow::{Context, Result};
use serde_json::{Value, json};
use tokio::sync::oneshot;
use uuid::Uuid;

use crate::protocol::{self, Screen};

pub const SCREEN: Screen = Screen {
    width: 1280,
    height: 720,
    ink: true,
};

pub struct SimBridgeBackend {
    start: Instant,
    latest: AtomicU64,
    executed: tokio::sync::Mutex<HashSet<String>>,
    pending: Mutex<Option<(String, oneshot::Sender<bool>)>>,
}

impl SimBridgeBackend {
    pub fn new(start: Instant) -> Self {
        Self {
            start,
            latest: AtomicU64::new(0),
            executed: Default::default(),
            pending: Mutex::default(),
        }
    }

    pub fn frame(&self, index: u64) {
        self.latest.store(index, Ordering::Relaxed);
    }

    pub fn confirm(&self, result: Value) -> bool {
        let Some(success) = result["succeeded"].as_bool() else {
            return false;
        };
        self.pending
            .lock()
            .unwrap()
            .take_if(|(id, _)| result["command_id"] == id.as_str())
            .is_some_and(|(_, tx)| tx.send(success).is_ok())
    }

    pub async fn handle(&self, event: &Value, emit: impl Fn(Value)) -> Result<Option<Value>> {
        // Both the native session and the standalone RTC lab use this ordering.
        let mut executed = self.executed.lock().await;
        let batch = event["type"] == "computer.commands";
        let updates = if batch {
            event["updates"]
                .as_array()
                .context("missing command updates")?
                .as_slice()
        } else {
            std::slice::from_ref(event)
        };
        let mut results = Vec::new();
        for update in updates {
            if (batch || update.get("op").is_some()) && update["op"] != "ready" {
                continue;
            }
            let peer_id = update["command_id"].as_str();
            // A standalone annotation can be unnumbered. Correlate it locally without
            // inventing a command ID on the SCTP wire or changing the input object.
            let local_id;
            let id = match peer_id {
                Some(id) => id,
                None if !batch => {
                    local_id = Uuid::new_v4().to_string();
                    &local_id
                }
                None => continue,
            };
            if peer_id.is_some() && !executed.insert(id.to_owned()) {
                continue;
            }
            let command = if batch { &update["command"] } else { update };
            let (tx, rx) = oneshot::channel();
            *self.pending.lock().unwrap() = Some((id.to_owned(), tx));
            emit(
                json!({"kind":"action", "command_id":id, "frame":self.latest.load(Ordering::Relaxed), "command":command}),
            );
            // No action timer or age check. Session close/EOF cancels this future.
            let ok = rx.await.context("simulator disconnected")?;
            if peer_id.is_some() {
                results.push(protocol::result(id, self.start, ok));
            }
        }
        Ok((!results.is_empty()).then(|| protocol::acknowledgment(results, &[])))
    }
}

/// Complete the two-field text shorthand only. Full events belong to the producer.
pub fn upstream_event(event: Value) -> Value {
    if event["type"] == "input.text.append"
        && event.as_object().is_some_and(|object| object.len() == 2)
        && let Some(text) = event["text"].as_str()
    {
        return protocol::text_event(text);
    }
    event
}
