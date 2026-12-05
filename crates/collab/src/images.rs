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

/// A joined client's copy of the server's image store: what was fetched lately, and the keys
/// something asked for that aren't here yet. The transport sends the wanted keys to the server
/// ([`take_wanted`](Self::take_wanted)) and hands the bytes back ([`fulfill`](Self::fulfill)).
pub struct Remote {
    id: u64,
    state: Mutex<RemoteState>,
    /// Bumped whenever bytes arrive, so a drawing that came up empty knows to draw again.
    arrivals: AtomicU64,
    wake: Mutex<Option<Box<dyn Fn() + Send + Sync>>>,
}

#[derive(Default)]
struct RemoteState {
    bytes: HashMap<String, Arc<Vec<u8>>>,
    /// Oldest first.
    order: VecDeque<String>,
    kept: usize,
    wanted: BTreeSet<String>,
    asked: BTreeSet<String>,
    /// A native save or export is waiting on bytes: loads block until they arrive.
    blocking: bool,
}

impl std::fmt::Debug for Remote {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Remote")
    }
}

impl Remote {
    pub fn new() -> Arc<Remote> {
        static NEXT: AtomicU64 = AtomicU64::new(1 << 40);
        Arc::new(Remote { id: NEXT.fetch_add(1, Ordering::Relaxed), state: Mutex::default(), arrivals: AtomicU64::new(0), wake: Mutex::new(None) })
    }

    fn lock(&self) -> MutexGuard<'_, RemoteState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Call `f` whenever bytes arrive (to draw again).
    pub fn on_arrival(&self, f: impl Fn() + Send + Sync + 'static) {
        *self.wake.lock().unwrap_or_else(|e| e.into_inner()) = Some(Box::new(f));
    }

    /// How many times bytes arrived.
    pub fn arrivals(&self) -> u64 {
        self.arrivals.load(Ordering::Relaxed)
    }

    /// The keys to ask the server for now (each once until it answers or [`forget`](Self::forget)s).
    pub fn take_wanted(&self) -> Vec<String> {
        let mut s = self.lock();
        let keys: Vec<String> = std::mem::take(&mut s.wanted).into_iter().collect();
        s.asked.extend(keys.iter().cloned());
        keys
    }

    /// The server's answer for `key`: its bytes, or `None` when it has none.
    pub fn fulfill(&self, key: &str, bytes: Option<Vec<u8>>) {
        {
            let mut s = self.lock();
            s.asked.remove(key);
            if let Some(b) = bytes {
                Self::insert(&mut s, key, Arc::new(b));
            }
        }
        self.arrivals.fetch_add(1, Ordering::Relaxed);
        if let Some(f) = self.wake.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
            f();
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

    /// While `on`, loading an image that isn't here waits for it (a save or export that needs
    /// every image). Never on a thread that also delivers the answers.
    pub fn block_on_missing(&self, on: bool) {
        self.lock().blocking = on;
    }
}

impl ImageLoader for Remote {
    fn store_id(&self) -> u64 {
        self.id
    }

    fn load(&self, key: &str) -> Option<Arc<Vec<u8>>> {
        loop {
            let blocking = {
                let mut s = self.lock();
                if let Some(b) = s.bytes.get(key) {
                    return Some(Arc::clone(b));
                }
                if !s.asked.contains(key) {
                    s.wanted.insert(key.to_string());
                }
                s.blocking
            };
            if !blocking {
                return None;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }

    fn stream_to(&self, key: &str, out: &mut dyn std::io::Write) -> std::io::Result<bool> {
        match self.load(key) {
            Some(b) => out.write_all(&b).map(|()| true),
            None => Ok(false),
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
