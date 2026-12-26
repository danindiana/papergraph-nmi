//! Hardened multi-space float16 slab reader, atomic writer, and parallel Top-K cosine search.
//!
//! Direct Rust migration of `scripts/pgis_nmi/nmi_store.py` preserving all security invariants:
//! - Non-symlink regular-file checks (`symlink_metadata`)
//! - 4 GiB hard slab size cap (`MAX_MMAP_BYTES`)
//! - Exact NaN/Inf row sanitization before Top-K heap insertion
//! - Multi-threaded work-partitioned SIMD scans using `std::thread::scope`

use crate::f16_simd::{dot_f16_f32, f32_to_f16, l2_normalize};
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

#[cfg(unix)]
use std::os::unix::fs::MetadataExt;
#[cfg(unix)]
use std::os::unix::io::AsRawFd;

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

#[cfg(unix)]
mod posix_mmap {
    use std::ffi::c_void;
    pub const PROT_READ: i32 = 1;
    pub const MAP_PRIVATE: i32 = 2;
    pub const MAP_FAILED: *mut c_void = !0usize as *mut c_void;

    extern "C" {
        pub fn mmap(
            addr: *mut c_void,
            length: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: isize,
        ) -> *mut c_void;
        pub fn munmap(addr: *mut c_void, length: usize) -> i32;
    }
}

pub const MAX_MMAP_BYTES: u64 = 4 * 1024 * 1024 * 1024;
pub const MAX_DIM: usize = 16_384;

pub const ALL_NMI_SPACES: [&str; 7] = [
    "abstracts",
    "passages",
    "mechanisms",
    "equations",
    "graph_relations",
    "counterevidence",
    "nmi_analogies",
];

pub const AUX_NMI_SPACES: [&str; 2] = ["mech_inputs", "mech_outputs"];

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SearchHit {
    pub row_idx: u32,
    pub score: f32,
}

#[derive(Debug, Clone, Copy)]
struct HeapEntry(SearchHit);

impl PartialEq for HeapEntry {
    fn eq(&self, other: &Self) -> bool {
        self.0.row_idx == other.0.row_idx && self.0.score.to_bits() == other.0.score.to_bits()
    }
}
impl Eq for HeapEntry {}

impl PartialOrd for HeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

// Min-heap ordering so the lowest-score hit sits at top and gets evicted first
impl Ord for HeapEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .0
            .score
            .total_cmp(&self.0.score)
            .then_with(|| self.0.row_idx.cmp(&other.0.row_idx))
    }
}

/// Validate `path` is a readable regular file (NOT a symlink) within `MAX_MMAP_BYTES`.
pub fn validate_regular_slab(path: &Path) -> io::Result<u64> {
    let meta = fs::symlink_metadata(path)?;
    if meta.file_type().is_symlink() || !meta.file_type().is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("Refusing non-regular or symlink slab: {}", path.display()),
        ));
    }
    let len = meta.len();
    if len > MAX_MMAP_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Slab exceeds 4 GiB safety cap ({len} bytes)"),
        ));
    }
    Ok(len)
}

/// In-memory float16 vector slab (row-major `[count, dim]`).
#[derive(Debug, Clone)]
pub struct F16Slab {
    pub count: usize,
    pub dim: usize,
    pub data: Vec<u16>,
}

impl F16Slab {
    pub fn from_f32_rows(rows: &[f32], dim: usize) -> io::Result<Self> {
        if dim == 0 || dim > MAX_DIM || !rows.len().is_multiple_of(dim) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Invalid row/dim geometry for F16Slab",
            ));
        }
        let count = rows.len() / dim;
        let data = rows.iter().map(|&v| f32_to_f16(v)).collect();
        Ok(Self { count, dim, data })
    }

    pub fn load_file(path: &Path, dim: usize) -> io::Result<Self> {
        if dim == 0 || dim > MAX_DIM {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "Invalid dim"));
        }
        let bytes_len = validate_regular_slab(path)? as usize;
        let row_bytes = dim
            .checked_mul(2)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "dim overflow"))?;
        let count = bytes_len / row_bytes;
        let used_bytes = count
            .checked_mul(row_bytes)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "slab byte overflow"))?;
        let mut raw = vec![0u8; used_bytes];
        let mut f = File::open(path)?;
        f.read_exact(&mut raw)?;
        let mut data = Vec::with_capacity(count.saturating_mul(dim));
        for &chunk in raw.as_chunks::<2>().0 {
            data.push(u16::from_le_bytes(chunk));
        }
        Ok(Self { count, dim, data })
    }

    /// Atomically persist slab via exclusive temp file (`O_EXCL`) + fsync + rename.
    pub fn write_atomic(&self, target: &Path) -> io::Result<()> {
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent)?;
        }
        let seq = TMP_COUNTER.fetch_add(1, AtomicOrdering::Relaxed);
        let tmp = PathBuf::from(format!(
            "{}.{}.{}.tmp",
            target.display(),
            std::process::id(),
            seq
        ));
        let res = (|| -> io::Result<()> {
            let mut f = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&tmp)?;
            let mut buf = Vec::with_capacity(self.data.len() * 2);
            for &h in &self.data {
                buf.extend_from_slice(&h.to_le_bytes());
            }
            f.write_all(&buf)?;
            f.sync_all()?;
            fs::rename(&tmp, target)?;
            Ok(())
        })();
        if res.is_err() {
            let _ = fs::remove_file(&tmp);
        }
        res
    }

    /// Exact single- or multi-threaded SIMD Top-K cosine search over the float16 slab.
    pub fn search_topk(
        &self,
        query_raw: &[f32],
        top_k: usize,
        min_score: f32,
        num_threads: usize,
    ) -> Vec<SearchHit> {
        search_f16_slice_topk(&self.data, self.count, self.dim, query_raw, top_k, min_score, num_threads)
    }
}

/// Zero-copy read-only POSIX `mmap` float16 vector slab (falls back to heap buffer on non-Unix).
/// Eliminates full-slab heap allocation when serving 622+ MB multi-space NMI indexes.
pub struct MmapF16Slab {
    pub count: usize,
    pub dim: usize,
    #[cfg(unix)]
    ptr: *mut std::ffi::c_void,
    #[cfg(unix)]
    map_len: usize,
    #[cfg(not(unix))]
    fallback: Vec<u16>,
}

// SAFETY: Mapping is read-only (`PROT_READ | MAP_PRIVATE`) and immutable for the lifetime of `self`.
#[cfg(unix)]
unsafe impl Send for MmapF16Slab {}
#[cfg(unix)]
unsafe impl Sync for MmapF16Slab {}

impl MmapF16Slab {
    pub fn open(path: &Path, dim: usize) -> io::Result<Self> {
        if dim == 0 || dim > MAX_DIM {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "Invalid dim"));
        }
        let bytes_len = validate_regular_slab(path)? as usize;
        let row_bytes = dim
            .checked_mul(2)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "dim overflow"))?;
        let count = bytes_len / row_bytes;
        let used_bytes = count
            .checked_mul(row_bytes)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "slab byte overflow"))?;

        #[cfg(unix)]
        {
            if used_bytes == 0 {
                return Ok(Self {
                    count: 0,
                    dim,
                    ptr: std::ptr::null_mut(),
                    map_len: 0,
                });
            }
            let lstat_meta = fs::symlink_metadata(path)?;
            let file = File::open(path)?;
            let fstat_meta = file.metadata()?;
            // Close TOCTOU symlink-swap window: verify opened fd matches lstat inode & device
            if !fstat_meta.is_file()
                || fstat_meta.dev() != lstat_meta.dev()
                || fstat_meta.ino() != lstat_meta.ino()
                || fstat_meta.len() > MAX_MMAP_BYTES
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "TOCTOU mismatch or invalid slab inode on open",
                ));
            }
            // SAFETY: File is validated as a regular file <= 4 GiB, mapped read-only MAP_PRIVATE,
            // and page-aligned (always >= 2-byte aligned for u16 on little-endian targets).
            let ptr = unsafe {
                posix_mmap::mmap(
                    std::ptr::null_mut(),
                    used_bytes,
                    posix_mmap::PROT_READ,
                    posix_mmap::MAP_PRIVATE,
                    file.as_raw_fd(),
                    0,
                )
            };
            if ptr == posix_mmap::MAP_FAILED || ptr.is_null() {
                return Err(io::Error::last_os_error());
            }
            if !(ptr as usize).is_multiple_of(std::mem::align_of::<u16>()) {
                unsafe {
                    posix_mmap::munmap(ptr, used_bytes);
                }
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Unaligned mmap address for u16 slab",
                ));
            }
            Ok(Self {
                count,
                dim,
                ptr,
                map_len: used_bytes,
            })
        }

        #[cfg(not(unix))]
        {
            let slab = F16Slab::load_file(path, dim)?;
            Ok(Self {
                count: slab.count,
                dim: slab.dim,
                fallback: slab.data,
            })
        }
    }

    /// Borrow the underlying zero-copy `&[u16]` slice directly from the page cache.
    #[cfg(all(unix, target_endian = "little"))]
    pub fn as_u16_slice(&self) -> &[u16] {
        if self.count == 0 || self.ptr.is_null() {
            return &[];
        }
        // SAFETY: `ptr` is valid for `map_len >= count * dim * 2` read-only bytes and 2-byte aligned.
        unsafe { std::slice::from_raw_parts(self.ptr as *const u16, self.count * self.dim) }
    }

    #[cfg(not(all(unix, target_endian = "little")))]
    pub fn as_u16_slice(&self) -> &[u16] {
        #[cfg(not(unix))]
        {
            &self.fallback
        }
        #[cfg(unix)]
        {
            &[]
        }
    }

    /// Execute parallel AVX2/F16C Top-K exact cosine search directly over zero-copy mmap pages.
    pub fn search_topk(
        &self,
        query_raw: &[f32],
        top_k: usize,
        min_score: f32,
        num_threads: usize,
    ) -> Vec<SearchHit> {
        search_f16_slice_topk(
            self.as_u16_slice(),
            self.count,
            self.dim,
            query_raw,
            top_k,
            min_score,
            num_threads,
        )
    }
}

#[cfg(unix)]
impl Drop for MmapF16Slab {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.map_len > 0 {
            // SAFETY: `ptr` and `map_len` came directly from a successful `mmap` call.
            unsafe {
                posix_mmap::munmap(self.ptr, self.map_len);
            }
            self.ptr = std::ptr::null_mut();
            self.map_len = 0;
        }
    }
}

/// Exact parallel SIMD Top-K cosine search directly over a `&[u16]` float16 buffer.
pub fn search_f16_slice_topk(
    slab: &[u16],
    count: usize,
    dim: usize,
    query_raw: &[f32],
    top_k: usize,
    min_score: f32,
    num_threads: usize,
) -> Vec<SearchHit> {
    if count == 0 || dim == 0 || top_k == 0 || query_raw.len() != dim || min_score.is_nan() {
        return Vec::new();
    }
    let needed = match count.checked_mul(dim) {
        Some(n) => n,
        None => return Vec::new(),
    };
    if slab.len() < needed {
        return Vec::new();
    }
    let mut q = query_raw.to_vec();
    if !l2_normalize(&mut q) {
        return Vec::new();
    }
    let k = top_k.min(count);
    let threads = num_threads.max(1).min(count.div_ceil(4096).max(1));

    let scan_range = |start_row: usize, end_row: usize| -> Vec<SearchHit> {
        let mut heap: BinaryHeap<HeapEntry> = BinaryHeap::with_capacity(k + 1);
        for r in start_row..end_row {
            let row = &slab[r * dim..(r + 1) * dim];
            let s = dot_f16_f32(row, &q);
            if !s.is_finite() || s < min_score {
                continue;
            }
            let hit = SearchHit {
                row_idx: r as u32,
                score: s,
            };
            if heap.len() < k {
                heap.push(HeapEntry(hit));
            } else if let Some(top) = heap.peek() {
                if s > top.0.score {
                    heap.pop();
                    heap.push(HeapEntry(hit));
                }
            }
        }
        heap.into_iter().map(|e| e.0).collect()
    };

    let mut merged: Vec<SearchHit> = if threads == 1 {
        scan_range(0, count)
    } else {
        let chunk = count.div_ceil(threads);
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(threads);
            for t in 0..threads {
                let start = t * chunk;
                if start >= count {
                    break;
                }
                let end = (start + chunk).min(count);
                handles.push(scope.spawn(move || scan_range(start, end)));
            }
            let mut all = Vec::with_capacity(k * handles.len());
            for h in handles {
                if let Ok(part) = h.join() {
                    all.extend(part);
                }
            }
            all
        })
    };

    merged.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.row_idx.cmp(&b.row_idx))
    });
    merged.truncate(k);
    merged
}

#[derive(Debug, Clone)]
pub struct SpaceDiskSummary {
    pub space: String,
    pub vec_bytes: u64,
    pub meta_bytes: u64,
    pub est_rows_384d: u64,
}

/// Inspect a PaperGraph NMI index directory without modifying any files.
pub fn inspect_index_dir(index_dir: &Path) -> Vec<SpaceDiskSummary> {
    let mut out = Vec::new();
    for space in ALL_NMI_SPACES.iter().chain(AUX_NMI_SPACES.iter()) {
        let vp = index_dir.join(format!("vectors_{space}.f16"));
        let mp = index_dir.join(format!("meta_{space}.sqlite"));
        if let Ok(vb) = validate_regular_slab(&vp) {
            let mb = fs::symlink_metadata(&mp).map(|m| m.len()).unwrap_or(0);
            out.push(SpaceDiskSummary {
                space: (*space).to_string(),
                vec_bytes: vb,
                meta_bytes: mb,
                est_rows_384d: vb / (384 * 2),
            });
        }
    }
    out
}
