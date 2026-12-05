//! Where a session's image bytes live. A collaboration server keeps them as files beside the
//! document and a joined client fetches them on demand ([`Remote`]), so neither holds every
//! image in memory nor sends them all in a welcome: an image entry travels as a manifest (its
//! size and byte length) and the bytes follow when someone shows the image.

use std::collections::{BTreeSet, HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use figcraft_doc::{ImageData, ImageLoader, ImageStore};

/// The store a replica's images are kept in (none: they stay in memory, inline on the wire).
/// Replicas compare equal whatever store they use.
#[derive(Clone, Default)]
pub struct Home(pub Option<Arc<dyn ImageStore>>);

impl std::fmt::Debug for Home {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(if self.0.is_some() { "Home(store)" } else { "Home(memory)" })
    }
}

impl PartialEq for Home {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl Home {
    pub fn of(store: Arc<dyn ImageStore>) -> Home {
        Home(Some(store))
    }

    /// A lazy handle on `key` in this store.
    pub(crate) fn handle(&self, key: &str, len: u64, width: u32, height: u32) -> Option<ImageData> {
        let store = self.0.as_ref()?;
        let loader: Arc<dyn ImageLoader> = store.clone();
        Some(ImageData::lazy(key.to_string(), len, width, height, loader))
    }

    /// Whether images put with their bytes move into the store.
    pub(crate) fn spills(&self) -> bool {
        self.0.as_ref().is_some_and(|s| s.spills())
    }
}

/// The most image bytes a joined client keeps in memory.
const KEPT_BYTES: usize = 256 << 20;
/// Image requests out at once on one connection.
pub const IN_FLIGHT: usize = 4;
/// How long a save waits for an image while nothing at all arrives from the server.
const STALL: std::time::Duration = std::time::Duration::from_secs(60);

/// A joined client's copy of the server's image store: what was fetched lately, and the keys
/// something asked for that aren't here yet. The transport sends the wanted keys to the server
/// ([`take_wanted`](Self::take_wanted)) and hands the bytes back ([`fulfill`](Self::fulfill)).
pub struct Remote {
    id: u64,
    state: Mutex<RemoteState>,
    /// Bumped whenever bytes arrive, so a drawing that came up empty knows to draw again.
    arrivals: AtomicU64,
    wake: Mutex<Option<Box<dyn Fn() + Send + Sync>>>,
    /// Called when a key starts waiting to be asked for (the transport sends the request).
    pump: Mutex<Option<Box<dyn Fn() + Send + Sync>>>,
}

#[derive(Default)]
struct RemoteState {
    bytes: HashMap<String, Arc<Vec<u8>>>,
    /// Oldest first.
    order: VecDeque<String>,
    kept: usize,
    wanted: BTreeSet<String>,
    asked: BTreeSet<String>,
    /// Keys the server answered it has no bytes for.
    missing: BTreeSet<String>,
}

impl std::fmt::Debug for Remote {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Remote")
    }
}

impl Remote {
    pub fn new() -> Arc<Remote> {
        static NEXT: AtomicU64 = AtomicU64::new(1 << 40);
        Arc::new(Remote { id: NEXT.fetch_add(1, Ordering::Relaxed), state: Mutex::default(), arrivals: AtomicU64::new(0), wake: Mutex::new(None), pump: Mutex::new(None) })
    }

    fn lock(&self) -> MutexGuard<'_, RemoteState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Call `f` whenever bytes arrive (to draw again).
    pub fn on_arrival(&self, f: impl Fn() + Send + Sync + 'static) {
        *self.wake.lock().unwrap_or_else(|e| e.into_inner()) = Some(Box::new(f));
    }

    /// Call `f` whenever a key starts waiting for the server (to send [`take_wanted`](Self::take_wanted)).
    pub fn on_wanted(&self, f: impl Fn() + Send + Sync + 'static) {
        *self.pump.lock().unwrap_or_else(|e| e.into_inner()) = Some(Box::new(f));
    }

    /// A new connection: what was asked on the old one will not be answered, so ask again.
    pub fn reset_asked(&self) {
        let mut s = self.lock();
        let asked = std::mem::take(&mut s.asked);
        s.wanted.extend(asked);
        let any = !s.wanted.is_empty();
        drop(s);
        if any {
            self.notify_wanted();
        }
    }

    fn notify_wanted(&self) {
        if let Some(f) = self.pump.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
            f();
        }
    }

    /// How many times bytes arrived.
    pub fn arrivals(&self) -> u64 {
        self.arrivals.load(Ordering::Relaxed)
    }

    /// The keys to ask the server for now (each once until it answers or [`forget`](Self::forget)s).
    /// At most [`IN_FLIGHT`] are out at once; the rest wait for answers.
    pub fn take_wanted(&self) -> Vec<String> {
        let mut s = self.lock();
        let room = IN_FLIGHT.saturating_sub(s.asked.len());
        let keys: Vec<String> = s.wanted.iter().take(room).cloned().collect();
        for k in &keys {
            s.wanted.remove(k);
        }
        s.asked.extend(keys.iter().cloned());
        keys
    }

    /// The server's answer for `key`: its bytes, or `None` when it has none.
    pub fn fulfill(&self, key: &str, bytes: Option<Vec<u8>>) {
        let more = {
            let mut s = self.lock();
            s.asked.remove(key);
            match bytes {
                Some(b) => Self::insert(&mut s, key, Arc::new(b)),
                None => {
                    s.missing.insert(key.to_string());
                }
            }
            !s.wanted.is_empty()
        };
        self.arrivals.fetch_add(1, Ordering::Relaxed);
        figcraft_doc::note_image_arrival();
        if let Some(f) = self.wake.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
            f();
        }
        if more {
            self.notify_wanted();
        }
    }

    fn insert(s: &mut RemoteState, key: &str, bytes: Arc<Vec<u8>>) {
        if s.bytes.contains_key(key) {
            return;
        }
        s.kept += bytes.len();
        s.bytes.insert(key.to_string(), bytes);
        s.order.push_back(key.to_string());
        while s.kept > KEPT_BYTES && s.order.len() > 1 {
            if let Some(old) = s.order.pop_front()
                && let Some(b) = s.bytes.remove(&old)
            {
                s.kept = s.kept.saturating_sub(b.len());
            }
        }
    }
}

impl ImageLoader for Remote {
    fn store_id(&self) -> u64 {
        self.id
    }

    fn load(&self, key: &str) -> Option<Arc<Vec<u8>>> {
        let fresh = {
            let mut s = self.lock();
            if let Some(b) = s.bytes.get(key) {
                return Some(Arc::clone(b));
            }
            !s.missing.contains(key) && !s.asked.contains(key) && s.wanted.insert(key.to_string())
        };
        if fresh {
            self.notify_wanted();
        }
        None
    }

    fn stream_to(&self, key: &str, out: &mut dyn std::io::Write) -> std::io::Result<bool> {
        match self.load(key) {
            Some(b) => out.write_all(&b).map(|()| true),
            None => Ok(false),
        }
    }

    fn stream_complete(&self, key: &str, out: &mut dyn std::io::Write) -> std::io::Result<bool> {
        // The browser's one thread also reads the server's answers: it can't wait here. The image
        // is asked for, and the save says to try again once it has arrived.
        #[cfg(target_arch = "wasm32")]
        {
            return match self.load(key) {
                Some(b) => out.write_all(&b).map(|()| true),
                None if self.lock().missing.contains(key) => Ok(false),
                None => Err(std::io::Error::new(std::io::ErrorKind::WouldBlock, "the file's images are still loading from the server: try again in a moment")),
            };
        }
        // Waits while the server keeps answering; a connection that stops answering for
        // STALL ends the wait with an error rather than hanging the save.
        #[cfg(not(target_arch = "wasm32"))]
        let (mut seen, mut since) = (self.arrivals(), std::time::Instant::now());
        #[cfg(not(target_arch = "wasm32"))]
        loop {
            if let Some(b) = self.load(key) {
                return out.write_all(&b).map(|()| true);
            }
            if self.lock().missing.contains(key) {
                return Ok(false);
            }
            if self.arrivals() != seen {
                seen = self.arrivals();
                since = std::time::Instant::now();
            } else if since.elapsed() > STALL {
                return Err(std::io::Error::new(std::io::ErrorKind::TimedOut, format!("the server stopped sending images (waiting for {key})")));
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
    }

    fn remote(&self) -> bool {
        true
    }
}

impl ImageStore for Remote {
    fn spills(&self) -> bool {
        false
    }

    fn keep(&self, key: &str, bytes: &Arc<Vec<u8>>) -> std::io::Result<()> {
        Self::insert(&mut self.lock(), key, Arc::clone(bytes));
        Ok(())
    }

    fn has(&self, _key: &str, _len: u64) -> bool {
        true
    }
}

/// Image bytes on the wire: raw, not a sequence of integers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Blob(pub Vec<u8>);

impl serde::Serialize for Blob {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_bytes(&self.0)
    }
}

impl<'de> serde::Deserialize<'de> for Blob {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> serde::de::Visitor<'de> for V {
            type Value = Blob;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("image bytes")
            }
            fn visit_bytes<E: serde::de::Error>(self, v: &[u8]) -> Result<Blob, E> {
                Ok(Blob(v.to_vec()))
            }
            fn visit_byte_buf<E: serde::de::Error>(self, v: Vec<u8>) -> Result<Blob, E> {
                Ok(Blob(v))
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(self, mut seq: A) -> Result<Blob, A::Error> {
                let mut out = Vec::new();
                while let Some(b) = seq.next_element::<u8>()? {
                    out.push(b);
                }
                Ok(Blob(out))
            }
        }
        d.deserialize_byte_buf(V)
    }
}
