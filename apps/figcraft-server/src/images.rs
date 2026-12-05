//! A file's images on disk: one member per image under `<file folder>/images/<key>`, beside the
//! snapshot. The session's document holds handles on them ([`figcraft_doc::ImageData::lazy`]), so
//! a file's size in memory is its layers, never its pictures, and a joining client is sent each
//! picture when it shows it.
//!
//! An upload in progress keeps its images in `<data>/uploads/<upload>/` until the publish that
//! names them; that folder then becomes the file's `images` folder.

use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use figcraft_doc::{ImageData, ImageLoader, ImageStore};
use sha2::{Digest, Sha256};

use crate::disk;

/// The folder a file's images are in.
pub const IMAGES: &str = "images";
/// Where uploads in progress keep their images, in the data directory.
pub const UPLOADS: &str = "uploads";

/// The images in one folder.
#[derive(Debug)]
pub struct DirImages {
    dir: PathBuf,
    id: u64,
    /// Bytes of the images held.
    bytes: AtomicU64,
    /// Images written since this was made or last asked (a file saved with its images inline moves
    /// them here when it opens: that rewrites its snapshot).
    kept: AtomicU64,
}

impl DirImages {
    /// The images in `dir` (made on the first image), counting what is there.
    pub fn open(dir: &Path) -> Arc<DirImages> {
        static NEXT: AtomicU64 = AtomicU64::new(1 << 41);
        let held = fs::read_dir(dir).map_or(0, |entries| {
            entries.flatten().filter(|e| !e.file_name().to_string_lossy().ends_with(".tmp")).filter_map(|e| e.metadata().ok()).map(|m| m.len()).sum()
        });
        Arc::new(DirImages { dir: dir.to_path_buf(), id: NEXT.fetch_add(1, Ordering::Relaxed), bytes: AtomicU64::new(held), kept: AtomicU64::new(0) })
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Bytes of the images held.
    pub fn bytes(&self) -> u64 {
        self.bytes.load(Ordering::Relaxed)
    }

    /// How many images were written since last asked.
    pub fn take_kept(&self) -> u64 {
        self.kept.swap(0, Ordering::Relaxed)
    }

    fn path(&self, key: &str) -> io::Result<PathBuf> {
        if !ImageData::is_valid_key(key) {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, format!("{key:?} can't name an image")));
        }
        Ok(self.dir.join(key))
    }

    /// Write `bytes` under `key` (a key already there holds the same bytes: nothing is written).
    pub fn put(&self, key: &str, bytes: &[u8]) -> io::Result<()> {
        let path = self.path(key)?;
        if fs::metadata(&path).is_ok_and(|m| m.len() == bytes.len() as u64) {
            return Ok(());
        }
        fs::create_dir_all(&self.dir)?;
        disk::write_atomic(&path, bytes)?;
        self.bytes.fetch_add(bytes.len() as u64, Ordering::Relaxed);
        self.kept.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Check that `bytes` may be kept under `key`: a key that claims a content hash is the sha256 of
    /// them, and they are within what an image may be.
    pub fn check(key: &str, bytes: &[u8]) -> Result<(), String> {
        if !ImageData::is_valid_key(key) {
            return Err(format!("image {key:?} can't be named (1 to 128 letters, digits, - or _)"));
        }
        if bytes.len() as u64 > ImageData::MAX_BYTES {
            return Err(format!("image {key} is {} MiB, more than an image may be", bytes.len() >> 20));
        }
        if ImageData::claims_content_hash(key) {
            let hex: String = Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect();
            if !hex.eq_ignore_ascii_case(key) {
                return Err(format!("image {key} isn't the sha256 of its bytes"));
            }
        }
        Ok(())
    }
}

impl ImageLoader for DirImages {
    fn store_id(&self) -> u64 {
        self.id
    }

    fn load(&self, key: &str) -> Option<Arc<Vec<u8>>> {
        let bytes = fs::read(self.path(key).ok()?).ok()?;
        Some(Arc::new(bytes))
    }

    fn stream_to(&self, key: &str, out: &mut dyn Write) -> io::Result<bool> {
        match File::open(self.path(key)?) {
            Ok(mut f) => io::copy(&mut f, out).map(|_| true),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(false),
            Err(e) => Err(e),
        }
    }

    fn remote(&self) -> bool {
        true
    }
}

impl ImageStore for DirImages {
    fn spills(&self) -> bool {
        true
    }

    fn keep(&self, key: &str, bytes: &Arc<Vec<u8>>) -> io::Result<()> {
        self.put(key, bytes)
    }

    fn has(&self, key: &str, len: u64) -> bool {
        self.path(key).ok().and_then(|p| fs::metadata(p).ok()).is_some_and(|m| m.len() == len)
    }
}
