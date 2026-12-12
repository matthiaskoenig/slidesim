//! The CUDA device: a context and a stream on one GPU, its kernels compiled from CUDA C at run
//! time by NVRTC and cached, and the launches of the engine's kernels.
//!
//! The driver (`libcuda`) and NVRTC (`libnvrtc`) are loaded when a device is opened, so the
//! engine builds without a CUDA toolkit and runs where there is none: [`CudaDevice::open`] then
//! returns [`VoxelError::Cuda`]. The kernels are the sources in `crates/voxel/kernels`, each
//! compiled once per precision with `-DREAL=float` or `-DREAL=double` for the device's compute
//! capability; the PTX is kept on disk under `$XDG_CACHE_HOME/voxstrata/nvrtc` (else
//! `~/.cache/voxstrata/nvrtc`) by the SHA-256 of the source, the options and NVRTC's version, and
//! in memory per device. Every NVRTC call runs on one engine thread that lives until the process
//! ends (`cuda::nvrtc`). NVRTC frees its per-thread state when a thread ends, and a thread that
//! ended while the process was exiting corrupted the heap.

pub(crate) mod download;
pub mod memory;
pub(crate) mod nvrtc;
pub(crate) mod scan;
pub(crate) mod wells;

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use contracts::Precision;
use cudarc::driver::{CudaContext, CudaFunction, CudaModule, CudaStream, LaunchConfig};
use cudarc::nvrtc::{CompileOptions, Ptx};
use sha2::{Digest, Sha256};

use crate::VoxelError;
use crate::multigrid::COARSEST;
use download::Downloads;

/// The source of the definitions every kernel source starts with.
pub(crate) const COMMON: &str = include_str!("../../kernels/common.cuh");

/// The source of the sums per fixed brick of the grid ([`crate::reduce`]), which a kernel source
/// that sums over the voxels is put after.
pub(crate) const REDUCE: &str = include_str!("../../kernels/reduce.cuh");

/// The source of the geometric multigrid's coarse levels and of its kernels' templates over a
/// level's operator (`kernels/multigrid.cu`): the perfusion's and the implicit diffusion's, each
/// with its finest level's operator after it.
pub(crate) const MULTIGRID: &str = include_str!("../../kernels/multigrid.cu");

/// The blocks of a fixed-order extremum's first pass (the transport's bounds, the build's
/// depth), and the threads of its second.
pub(crate) const EXTREMUM_BLOCKS: u32 = 1024;

/// The threads of the block of the multigrid's coarsest level, a thread per cell.
pub(crate) const COARSEST_THREADS: u32 = 512;

// The coarsest level has at most COARSEST cells along each axis, a thread each.
const _: () = assert!(COARSEST.pow(3) <= COARSEST_THREADS as usize);

/// The threads of a block of the implicit diffusion's kernels over the bricks, the voxels and the
/// boundary faces (`sweep.cu`'s `SWEEP_THREADS`).
pub(crate) const DIFFUSION_THREADS: u32 = 256;

/// The blocks of the diffusion's `dif_fluxes` and `dif_apply` on a grid of `bricks` bricks, a warp
/// per brick: the cells floored and the amounts the floor added `dif_apply` leaves per block
/// ([`memory::diffusion_buffers`], `transport::diffusion_gpu`).
pub(crate) fn apply_blocks(bricks: usize) -> usize {
    bricks
        .div_ceil(DIFFUSION_THREADS as usize / crate::reduce::LANES)
        .max(1)
}

/// The NVRTC options of every module ([`CudaDevice::module`]): no product and sum fused into one
/// rounding (`--fmad=false`), so each operation of a kernel rounds as on the CPU and the device's
/// double precision has the CPU's bits. A property of the engine, not of a call: no module is
/// compiled without it.
pub const FIXED_OPTIONS: [&str; 1] = ["--fmad=false"];

/// The constants every kernel source is compiled with (`-D<name>=<value>`), so the kernels and
/// the launches agree and the constants enter the PTX cache's key.
fn defines() -> [String; 6] {
    [
        format!("-DEXTREMUM_BLOCKS={EXTREMUM_BLOCKS}"),
        format!("-DCOARSEST={COARSEST}"),
        format!("-DCOARSEST_THREADS={COARSEST_THREADS}"),
        format!("-DBRICK={}", crate::reduce::BRICK),
        format!("-DLANES={}", crate::reduce::LANES),
        format!("-DPARTITION_ALIGN={}", crate::partition::ALIGN),
    ]
}

/// The floating point type `REAL` of a precision's fields on the device.
pub(crate) trait Real:
    cudarc::driver::DeviceRepr
    + cudarc::driver::ValidAsZeroBits
    + Copy
    + Default
    + Send
    + Sync
    + std::fmt::Debug
    + 'static
{
    /// The precision.
    const PRECISION: Precision;

    /// `x` rounded to the type.
    fn from_f64(x: f64) -> Self;

    /// The value in double, exact.
    fn to_f64(self) -> f64;
}

impl Real for f32 {
    const PRECISION: Precision = Precision::Single;

    fn from_f64(x: f64) -> f32 {
        x as f32
    }

    fn to_f64(self) -> f64 {
        f64::from(self)
    }
}

impl Real for f64 {
    const PRECISION: Precision = Precision::Double;

    fn from_f64(x: f64) -> f64 {
        x
    }

    fn to_f64(self) -> f64 {
        self
    }
}

/// The most free memory a device reports in this process ([`CudaDevice::free_memory`]),
/// [`u64::MAX`] for no cap: a test's ([`crate::testing::cap_free_memory`]).
pub(crate) static FREE_MEMORY_CAP: AtomicU64 = AtomicU64::new(u64::MAX);

/// A GPU the engine runs on: the primary context of a CUDA device and a stream of it, the
/// kernels compiled for it, and the bytes the engine's buffers hold on it. Clones share them.
#[derive(Clone)]
pub struct CudaDevice {
    /// What the clones share.
    inner: Arc<Inner>,
}

/// The key of a module kept by a device: its name, its precision and its further NVRTC flags.
type ModuleKey = (String, Precision, Vec<String>);

/// The state of a [`CudaDevice`].
struct Inner {
    /// The device's name, as the driver gives it.
    name: String,
    /// The compute capability, major and minor.
    capability: (i32, i32),
    /// The device's memory in bytes.
    total: u64,
    /// The context.
    ctx: Arc<CudaContext>,
    /// The stream every copy and launch of the engine runs on, in order.
    stream: Arc<CudaStream>,
    /// The modules compiled and loaded, by name, precision and NVRTC flags.
    modules: Mutex<HashMap<ModuleKey, Arc<Module>>>,
    /// The bytes of the engine's buffers on the device now.
    live: AtomicU64,
    /// The most bytes they held at once since the device was opened or
    /// [`CudaDevice::reset_peak_bytes`].
    peak: AtomicU64,
    /// The least free memory the driver reported when a solve had allocated its buffers, since
    /// the device was opened or [`CudaDevice::reset_peak_bytes`]; `u64::MAX` for none.
    lowest_free: AtomicU64,
    /// The copies of the output to the host, made on their first use.
    downloads: Mutex<Option<Arc<Downloads>>>,
}

impl std::fmt::Debug for CudaDevice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CudaDevice")
            .field("ordinal", &self.ordinal())
            .field("name", &self.inner.name)
            .field("capability", &self.inner.capability)
            .field("total", &self.inner.total)
            .finish()
    }
}

/// A CUDA error of `what` as a [`VoxelError::Cuda`].
pub(crate) fn cuda_error(what: &str, e: impl std::fmt::Display) -> VoxelError {
    VoxelError::Cuda(format!("{what}: {e}"))
}

impl CudaDevice {
    /// Opens the CUDA device `ordinal` (among those `CUDA_VISIBLE_DEVICES` shows): its primary
    /// context and a stream.
    ///
    /// Errors: [`VoxelError::Cuda`] where the driver or NVRTC cannot be loaded (no NVIDIA driver
    /// or CUDA installed), where the driver finds no device `ordinal`, or where a call fails.
    pub fn open(ordinal: usize) -> Result<CudaDevice, VoxelError> {
        // SAFETY: each only tries to load the library, and drops it.
        if !unsafe { cudarc::driver::sys::is_culib_present() } {
            return Err(VoxelError::Cuda(
                "no CUDA driver: the library libcuda cannot be loaded".into(),
            ));
        }
        if !unsafe { cudarc::nvrtc::sys::is_culib_present() } {
            return Err(VoxelError::Cuda(
                "no NVRTC: the library libnvrtc cannot be loaded".into(),
            ));
        }
        let ctx = CudaContext::new(ordinal)
            .map_err(|e| cuda_error(&format!("cannot open CUDA device {ordinal}"), e))?;
        // One stream runs everything in order but the copies of the output: the engine orders
        // those by events of its own.
        // SAFETY: cudarc's contract is the synchronization between streams. Every slice of the
        // engine is allocated, used and freed on one stream, the context's default stream
        // (`stream` below, shared by every `CudaDevice` of the context), in the order of its
        // work, so no slice is used on another stream, before its allocation has finished there
        // or after its free, but the output's. A capture stream ([`CudaDevice::capture_stream`])
        // runs nothing: the launches recorded on it, after the default stream has been
        // synchronized with every slice allocated, become a graph that runs on the default
        // stream, in its order, while its slices are alive. The stream of the copies of the
        // output ([`Downloads`]) reads a slice of the default stream only after an event the
        // default stream recorded once the kernels writing it were queued, and the default
        // stream waits for the copy's event before any later kernel writes the slice or the
        // slice is freed (`Pyramid`'s drop).
        unsafe { ctx.disable_event_tracking() };
        let name = ctx.name().map_err(|e| cuda_error("the device's name", e))?;
        let capability = (ctx.compute_capability())
            .map_err(|e| cuda_error("the device's compute capability", e))?;
        let total = ctx
            .total_mem()
            .map_err(|e| cuda_error("the device's memory", e))? as u64;
        let stream = ctx.default_stream();
        Ok(CudaDevice {
            inner: Arc::new(Inner {
                name,
                capability,
                total,
                ctx,
                stream,
                modules: Mutex::new(HashMap::new()),
                live: AtomicU64::new(0),
                peak: AtomicU64::new(0),
                lowest_free: AtomicU64::new(u64::MAX),
                downloads: Mutex::new(None),
            }),
        })
    }

    /// The device's ordinal.
    pub fn ordinal(&self) -> usize {
        self.inner.ctx.ordinal()
    }

    /// The device's name, as the driver gives it.
    pub fn name(&self) -> &str {
        &self.inner.name
    }

    /// The compute capability, major and minor (8.9 for an RTX 4090).
    pub fn compute_capability(&self) -> (i32, i32) {
        self.inner.capability
    }

    /// The device's memory in bytes.
    pub fn total_memory(&self) -> u64 {
        self.inner.total
    }

    /// The versions of the CUDA driver, of the CUDA runtime and of the NVRTC the engine compiles
    /// its kernels with, each `major.minor` (`"13.0"`). The driver's is `"unknown"` where it
    /// cannot tell it. The runtime's is that of the `libcudart` the system offers, which the
    /// engine does not use for its kernels (it runs on the driver API, its kernels compiled by
    /// NVRTC), `None` where none loads; NVRTC's is `None` where NVRTC fails.
    pub fn versions(&self) -> (String, Option<String>, Option<String>) {
        let mut driver = 0;
        // SAFETY: the driver writes the integer; it is loaded, since the device opened.
        let driver = unsafe { cudarc::driver::sys::cuDriverGetVersion(&mut driver) }
            .result()
            .map_or_else(|_| "unknown".to_string(), |()| cuda_version(driver));
        let nvrtc = nvrtc_facts()
            .ok()
            .map(|facts| format!("{}.{}", facts.version.0, facts.version.1));
        (driver, runtime_version(), nvrtc)
    }

    /// The device's UUID as NVML and `nvidia-smi` name it, `GPU-` and its 16 bytes in hex,
    /// grouped 4-2-2-2-6: the physical card, whatever its ordinal ([`CudaDevice::ordinal`]).
    ///
    /// Errors: [`VoxelError::Cuda`] where the driver cannot tell it.
    pub fn uuid(&self) -> Result<String, VoxelError> {
        let uuid = (self.inner.ctx.uuid()).map_err(|e| cuda_error("the device's UUID", e))?;
        let hex: Vec<String> = (uuid.bytes.iter())
            .map(|&b| format!("{:02x}", b as u8))
            .collect();
        Ok(format!(
            "GPU-{}-{}-{}-{}-{}",
            hex[0..4].concat(),
            hex[4..6].concat(),
            hex[6..8].concat(),
            hex[8..10].concat(),
            hex[10..16].concat()
        ))
    }

    /// The device's PCI bus id, `domain:bus:device.function` in hex as the driver gives it
    /// (`0000:41:00.0`): the physical card, whatever ordinal `CUDA_VISIBLE_DEVICES` gives it
    /// ([`CudaDevice::ordinal`]).
    ///
    /// Errors: [`VoxelError::Cuda`] where the driver cannot tell it.
    pub fn pci_bus_id(&self) -> Result<String, VoxelError> {
        // an error the context holds from earlier work first, as cudarc's own queries do
        (self.inner.ctx.check_err()).map_err(|e| cuda_error("the device's PCI bus id", e))?;
        // `domain:bus:device.function`, 13 bytes with its NUL; room for a longer domain
        let mut id = [0 as std::ffi::c_char; 64];
        // SAFETY: the driver writes at most `len` bytes into `id`, a NUL-terminated string; it is
        // loaded, since the device opened, and the device is one of its.
        unsafe {
            cudarc::driver::sys::cuDeviceGetPCIBusId(
                id.as_mut_ptr(),
                id.len() as std::ffi::c_int,
                self.inner.ctx.cu_device(),
            )
        }
        .result()
        .map_err(|e| cuda_error("the device's PCI bus id", e))?;
        // the last byte stays NUL whatever the driver wrote
        id[id.len() - 1] = 0;
        // SAFETY: `id` is NUL-terminated within its length.
        let id = unsafe { std::ffi::CStr::from_ptr(id.as_ptr()) };
        Ok(id.to_string_lossy().into_owned())
    }

    /// The bytes free on the device now, for every process using it (at most what a test caps
    /// them to, [`crate::testing::cap_free_memory`]).
    ///
    /// Errors: [`VoxelError::Cuda`] where the driver cannot tell.
    pub fn free_memory(&self) -> Result<u64, VoxelError> {
        let (free, _) = (self.inner.ctx.mem_get_info())
            .map_err(|e| cuda_error("the device's free memory", e))?;
        Ok((free as u64).min(FREE_MEMORY_CAP.load(Ordering::Relaxed)))
    }

    /// Checks that the `needed` bytes of `part` (`the perfusion solve`, say) fit in the device's
    /// free memory.
    ///
    /// Errors: [`VoxelError::Memory`] with `part`, `needed` and the free bytes where they do
    /// not; [`VoxelError::Cuda`] where the driver cannot tell the free bytes.
    pub fn ensure_fits(&self, part: &str, needed: u64) -> Result<(), VoxelError> {
        // What the buffers freed before held counts as free.
        self.release_memory()?;
        fits(part, needed, self.free_memory()?)
    }

    /// Gives the driver back the device memory of the buffers freed: waits until the stream's
    /// work (the frees of the buffers dropped among it) is done, then trims the device's memory
    /// pool, from which the buffers are allocated and which keeps the memory of those freed for
    /// the next, to nothing. The free memory ([`CudaDevice::free_memory`]) then counts it, for
    /// this process and every other.
    ///
    /// Errors: [`VoxelError::Cuda`] where a copy or kernel of the stream failed or the driver
    /// fails.
    pub(crate) fn release_memory(&self) -> Result<(), VoxelError> {
        self.synchronize()?;
        let device = self.inner.ctx.cu_device();
        // SAFETY: the device is the context's, and its memory pool the driver's: trimming it
        // releases only memory no allocation holds.
        unsafe {
            let pool = cudarc::driver::result::device::get_mem_pool(device)
                .map_err(|e| cuda_error("the device's memory pool", e))?;
            cudarc::driver::result::mem_pool::trim_to(pool, 0)
                .map_err(|e| cuda_error("the trim of the device's memory pool", e))
        }
    }

    /// Whether `other` is a clone of this device, sharing its context and stream.
    pub(crate) fn same(&self, other: &CudaDevice) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    /// The bytes the engine's buffers hold on the device now.
    pub fn live_bytes(&self) -> u64 {
        self.inner.live.load(Ordering::SeqCst)
    }

    /// The most bytes the engine's buffers held on the device at once, since it was opened or
    /// since [`CudaDevice::reset_peak_bytes`].
    pub fn peak_bytes(&self) -> u64 {
        self.inner.peak.load(Ordering::SeqCst)
    }

    /// Starts [`CudaDevice::peak_bytes`] again from the bytes held now, and
    /// [`CudaDevice::lowest_free_memory`] from none.
    pub fn reset_peak_bytes(&self) {
        (self.inner.peak).store(self.live_bytes(), Ordering::SeqCst);
        (self.inner.lowest_free).store(u64::MAX, Ordering::SeqCst);
    }

    /// The least free memory the driver reported once a solve had allocated all its buffers
    /// (its peak), since the device was opened or [`CudaDevice::reset_peak_bytes`]; `None` where
    /// no solve has run since. The free memory before the solve less this is what the solve
    /// took from the device, the driver's rounding and its own allocations included.
    pub fn lowest_free_memory(&self) -> Option<u64> {
        let lowest = self.inner.lowest_free.load(Ordering::SeqCst);
        (lowest != u64::MAX).then_some(lowest)
    }

    /// Records the free memory now in [`CudaDevice::lowest_free_memory`].
    ///
    /// Errors: [`VoxelError::Cuda`] where the driver cannot tell it.
    pub(crate) fn note_free_memory(&self) -> Result<(), VoxelError> {
        let free = self.free_memory()?;
        self.inner.lowest_free.fetch_min(free, Ordering::SeqCst);
        Ok(())
    }

    /// The stream of the engine's copies and launches.
    pub(crate) fn stream(&self) -> &Arc<CudaStream> {
        &self.inner.stream
    }

    /// A new stream of the device's context, on which work is captured into a CUDA graph (the
    /// engine's stream, the context's default stream, cannot be captured); the graph is then
    /// launched on the engine's stream.
    ///
    /// Errors: [`VoxelError::Cuda`] where the driver fails.
    pub(crate) fn capture_stream(&self) -> Result<Arc<CudaStream>, VoxelError> {
        (self.inner.ctx.new_stream()).map_err(|e| cuda_error("a stream to capture a graph on", e))
    }

    /// The copies of the output to the host ([`Downloads`]), made on the first call.
    ///
    /// Errors: [`VoxelError::Cuda`] where the driver fails.
    pub(crate) fn downloads(&self) -> Result<Arc<Downloads>, VoxelError> {
        let mut downloads = (self.inner.downloads.lock()).unwrap_or_else(|e| e.into_inner());
        if let Some(d) = &*downloads {
            return Ok(d.clone());
        }
        let d = Arc::new(Downloads::new(&self.inner.ctx)?);
        *downloads = Some(d.clone());
        Ok(d)
    }

    /// Counts `bytes` more held by the engine's buffers.
    fn hold(&self, bytes: u64) {
        let live = self.inner.live.fetch_add(bytes, Ordering::SeqCst) + bytes;
        self.inner.peak.fetch_max(live, Ordering::SeqCst);
    }

    /// Counts `bytes` fewer held by the engine's buffers.
    fn release(&self, bytes: u64) {
        self.inner.live.fetch_sub(bytes, Ordering::SeqCst);
    }

    /// Waits until the stream's work is done.
    ///
    /// Errors: [`VoxelError::Cuda`] where a copy or kernel of it failed.
    pub(crate) fn synchronize(&self) -> Result<(), VoxelError> {
        (self.inner.stream.synchronize()).map_err(|e| cuda_error("the stream's work", e))
    }

    /// The module `name` of the kernel source `source` (without the common definitions, which
    /// are put before it) compiled for `precision` (`-DREAL=float` or `-DREAL=double`) and the
    /// device's compute capability, without fused multiply-adds ([`FIXED_OPTIONS`]), with the
    /// further NVRTC options `flags`, and loaded: compiled with NVRTC on its first use on any
    /// device of the same capability, then read from the PTX cache, and kept per device by its
    /// name, precision and flags (a module of other flags is another module).
    ///
    /// Errors: [`VoxelError::Cuda`] where NVRTC fails (with its log) or the driver cannot load
    /// the PTX.
    pub fn module(
        &self,
        name: &str,
        source: &str,
        precision: Precision,
        flags: &[&str],
    ) -> Result<Arc<Module>, VoxelError> {
        let key = (
            name.to_string(),
            precision,
            flags.iter().map(|flag| flag.to_string()).collect(),
        );
        let mut modules = (self.inner.modules.lock()).unwrap_or_else(|e| e.into_inner());
        if let Some(module) = modules.get(&key) {
            return Ok(module.clone());
        }
        let ptx = self.ptx(name, source, precision, flags)?;
        let module = (self.inner.ctx.load_module(Ptx::from_src(ptx)))
            .map_err(|e| cuda_error(&format!("cannot load the kernels {name}"), e))?;
        let module = Arc::new(Module {
            name: name.to_string(),
            module,
        });
        modules.insert(key, module.clone());
        Ok(module)
    }

    /// The PTX of `source` for `precision` with the [`FIXED_OPTIONS`] and the options `flags`,
    /// from the cache or compiled (and then cached).
    pub(crate) fn ptx(
        &self,
        name: &str,
        source: &str,
        precision: Precision,
        flags: &[&str],
    ) -> Result<String, VoxelError> {
        let real = match precision {
            Precision::Single => "float",
            Precision::Double => "double",
        };
        let NvrtcFacts {
            version: (major, minor),
            archs,
        } = nvrtc_facts()?;
        let arch = nvrtc_arch(archs, self.inner.capability)?;
        let mut options = vec![format!("-DREAL={real}")];
        options.extend(FIXED_OPTIONS.iter().map(|option| option.to_string()));
        options.extend(defines());
        options.push(format!("--gpu-architecture={arch}"));
        options.extend(flags.iter().map(|flag| flag.to_string()));
        let full = format!("{COMMON}\n{source}");
        let mut hash = Sha256::new();
        hash.update(format!("nvrtc {major}.{minor}\n{}\n", options.join("\n")));
        hash.update(full.as_bytes());
        let digest: String = (hash.finalize().iter())
            .map(|b| format!("{b:02x}"))
            .collect();
        let cached = cache_dir().map(|dir| dir.join(format!("{digest}.ptx")));
        if let Some(text) = (cached.as_ref()).and_then(|p| std::fs::read_to_string(p).ok()) {
            return Ok(text);
        }
        let file = format!("{name}.cu");
        let text = nvrtc::call(move || {
            let options = CompileOptions {
                options,
                name: Some(file),
                ..Default::default()
            };
            (cudarc::nvrtc::compile_ptx_with_opts(&full, options))
                .map(|compiled| compiled.to_src())
                .map_err(|e| e.to_string())
        })?
        .map_err(|e| cuda_error(&format!("NVRTC cannot compile the kernels {name}"), e))?;
        // The cache is a convenience: a directory that cannot be written leaves it out.
        if let Some(path) = cached {
            write_atomically(&path, &text);
        }
        Ok(text)
    }
}

/// The literal of `x` in a CUDA C source: the hexadecimal floating literal of its bits, which
/// every compiler reads as `x` exactly.
///
/// Errors: for a value which is not finite the message naming it as `what`, which its caller
/// makes the error of its part.
pub(crate) fn literal(x: f64, what: &str) -> Result<String, String> {
    if !x.is_finite() {
        return Err(format!("{what} is {x}, which the device takes finite only"));
    }
    let bits = x.to_bits();
    let sign = if bits >> 63 == 1 { "-" } else { "" };
    let exponent = ((bits >> 52) & 0x7ff) as i64;
    let mantissa = bits & ((1 << 52) - 1);
    Ok(match exponent {
        0 if mantissa == 0 => format!("{sign}0.0"),
        0 => format!("{sign}0x0.{mantissa:013x}p-1022"),
        e => format!("{sign}0x1.{mantissa:013x}p{}", e - 1023),
    })
}

/// A constant array `name` of the type `ty` holding `values` (one 0 where there are none, which
/// no kernel reads).
pub(crate) fn array(ty: &str, name: &str, values: &[String]) -> String {
    let values = if values.is_empty() {
        "0".to_string()
    } else {
        values.join(", ")
    };
    format!("__constant__ {ty} {name}[] = {{{values}}};\n")
}

/// Kernels compiled and loaded on a device.
#[derive(Debug)]
pub struct Module {
    /// The name of the source.
    name: String,
    /// The loaded module.
    module: Arc<CudaModule>,
}

impl Module {
    /// The kernel `name` of the module.
    ///
    /// Errors: [`VoxelError::Cuda`] where the module has no such kernel.
    pub fn function(&self, name: &str) -> Result<CudaFunction, VoxelError> {
        (self.module.load_function(name))
            .map_err(|e| cuda_error(&format!("no kernel {name} in {}", self.name), e))
    }
}

/// What a compile needs of NVRTC, read once per process ([`nvrtc_facts`]).
struct NvrtcFacts {
    /// Its version, major and minor.
    version: (i32, i32),
    /// The virtual architectures it compiles for, as `52` for `compute_52`.
    archs: Vec<i32>,
}

/// NVRTC's version and architectures, read on NVRTC's thread ([`nvrtc::call`]) on the first call
/// that succeeds and kept for the process.
///
/// Errors: [`VoxelError::Cuda`] where NVRTC fails or its thread cannot be started.
fn nvrtc_facts() -> Result<&'static NvrtcFacts, VoxelError> {
    static FACTS: OnceLock<NvrtcFacts> = OnceLock::new();
    if let Some(facts) = FACTS.get() {
        return Ok(facts);
    }
    let facts = nvrtc::call(|| -> Result<NvrtcFacts, VoxelError> {
        let (mut major, mut minor) = (0, 0);
        // SAFETY: NVRTC writes the two integers.
        unsafe { cudarc::nvrtc::sys::nvrtcVersion(&mut major, &mut minor) }
            .result()
            .map_err(|e| cuda_error("NVRTC's version", e))?;
        let mut count = 0;
        // SAFETY: NVRTC writes the count, then as many architectures into a buffer that long.
        unsafe { cudarc::nvrtc::sys::nvrtcGetNumSupportedArchs(&mut count) }
            .result()
            .map_err(|e| cuda_error("NVRTC's architectures", e))?;
        let mut archs = vec![0; count.max(0) as usize];
        // SAFETY: NVRTC writes `count` architectures, the length of `archs`, as it reported them
        // above.
        unsafe { cudarc::nvrtc::sys::nvrtcGetSupportedArchs(archs.as_mut_ptr()) }
            .result()
            .map_err(|e| cuda_error("NVRTC's architectures", e))?;
        Ok(NvrtcFacts {
            version: (major, minor),
            archs,
        })
    })??;
    Ok(FACTS.get_or_init(|| facts))
}

/// A CUDA version as the driver and the runtime give it, `1000 * major + 10 * minor`, as
/// `major.minor`.
fn cuda_version(version: i32) -> String {
    format!("{}.{}", version / 1000, version % 1000 / 10)
}

/// The version of the CUDA runtime `libcudart` loads as, read once for the process; `None` where
/// none loads or it fails.
fn runtime_version() -> Option<String> {
    static VERSION: OnceLock<Option<String>> = OnceLock::new();
    VERSION
        .get_or_init(|| {
            // SAFETY: it only tries to load the library, and drops it.
            if !unsafe { cudarc::runtime::sys::is_culib_present() } {
                return None;
            }
            cudarc::runtime::result::version::get_runtime_version()
                .ok()
                .map(cuda_version)
        })
        .clone()
}

/// The virtual architecture to compile for on a device of compute capability `capability`: the
/// newest of NVRTC's `archs` that is not newer than the device (PTX runs on later devices).
///
/// Errors: [`VoxelError::Cuda`] where NVRTC supports none.
fn nvrtc_arch(archs: &[i32], capability: (i32, i32)) -> Result<String, VoxelError> {
    let device = capability.0 * 10 + capability.1;
    let arch = (archs.iter().copied().filter(|&a| a <= device).max()).ok_or_else(|| {
        VoxelError::Cuda(format!(
            "NVRTC supports no architecture for compute capability {}.{}",
            capability.0, capability.1
        ))
    })?;
    Ok(format!("compute_{arch}"))
}

/// The directory of the PTX cache, made if missing; `None` where there is no home or it cannot
/// be made.
fn cache_dir() -> Option<PathBuf> {
    let base = (std::env::var_os("XDG_CACHE_HOME").filter(|v| !v.is_empty()))
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".cache")))?;
    let dir = base.join("voxstrata").join("nvrtc");
    std::fs::create_dir_all(&dir).ok()?;
    Some(dir)
}

/// Writes `text` to `path` through a file of its own beside it, renamed into place, so that a
/// reader never sees a part of it; any failure (a write that fails part of the way, a rename that
/// fails) leaves `path` as it was and removes the file of its own.
fn write_atomically(path: &std::path::Path, text: &str) {
    let tmp = path.with_extension(format!("ptx.{}.tmp", std::process::id()));
    if std::fs::write(&tmp, text)
        .and_then(|()| std::fs::rename(&tmp, path))
        .is_err()
    {
        let _ = std::fs::remove_file(&tmp);
    }
}

/// The launch of `threads` threads in blocks of `block`, along x.
pub(crate) fn linear(threads: usize, block: u32) -> LaunchConfig {
    LaunchConfig {
        grid_dim: ((threads.div_ceil(block as usize)).max(1) as u32, 1, 1),
        block_dim: (block, 1, 1),
        shared_mem_bytes: 0,
    }
}

/// The launch of a 3D kernel over a grid of `dims` cells: a thread per cell along x (per second
/// cell with `halve`), a row of blocks per (y, z). The grid's rows and layers must be at most
/// 65535 ([`check_launch_dims`]).
pub(crate) fn grid3(dims: [usize; 3], halve: bool) -> LaunchConfig {
    let along_x = if halve { dims[0].div_ceil(2) } else { dims[0] };
    let block = along_x.next_multiple_of(32).clamp(32, 128) as u32;
    LaunchConfig {
        grid_dim: (
            along_x.div_ceil(block as usize).max(1) as u32,
            dims[1] as u32,
            dims[2] as u32,
        ),
        block_dim: (block, 1, 1),
        shared_mem_bytes: 0,
    }
}

/// The most cells along y and z of a grid the 3D kernels run on (the launch's grid of blocks).
const MOST_ALONG_YZ: usize = 65535;

/// Checks that the 3D kernels can run on a grid of `dims` cells ([`grid3`]).
///
/// Errors: [`VoxelError::Cuda`] naming x, y and z where y or z is past 65535 cells or x past
/// `u32::MAX`.
pub(crate) fn check_launch_dims(dims: [usize; 3]) -> Result<(), VoxelError> {
    let [x, y, z] = dims;
    if y > MOST_ALONG_YZ || z > MOST_ALONG_YZ || x > u32::MAX as usize {
        return Err(VoxelError::Cuda(format!(
            "a grid of x {x}, y {y} and z {z} cells: the kernels take at most {} along x and \
             {MOST_ALONG_YZ} along y and z",
            u32::MAX
        )));
    }
    Ok(())
}

/// Checks that the `needed` bytes of `part` fit in `free` bytes.
///
/// Errors: [`VoxelError::Memory`] with `part`, `needed` and `free` where they do not.
pub(crate) fn fits(part: &str, needed: u64, free: u64) -> Result<(), VoxelError> {
    if needed > free {
        return Err(VoxelError::Memory {
            part: part.to_string(),
            needed,
            free,
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use contracts::Precision;

    use super::write_atomically;
    use crate::testing::cuda_or_skip;

    /// A product and a sum NVRTC fuses into one `fma` where it may.
    const FUSABLE: &str =
        r#"extern "C" __global__ void scale(REAL* x) { x[0] = x[0] * x[1] + (REAL)SCALE; }"#;

    #[test]
    fn a_module_of_other_flags_is_compiled_apart() {
        // The same name and precision with other NVRTC flags is another module; the same flags
        // find the module kept.
        let Some(dev) = cuda_or_skip() else { return };
        let two = dev
            .module("flags", FUSABLE, Precision::Single, &["-DSCALE=2"])
            .unwrap();
        let three = dev
            .module("flags", FUSABLE, Precision::Single, &["-DSCALE=3"])
            .unwrap();
        assert!(!Arc::ptr_eq(&two, &three));
        let again = dev
            .module("flags", FUSABLE, Precision::Single, &["-DSCALE=3"])
            .unwrap();
        assert!(Arc::ptr_eq(&three, &again));
        assert!(Arc::ptr_eq(
            &two,
            &dev.module("flags", FUSABLE, Precision::Single, &["-DSCALE=2"])
                .unwrap()
        ));
    }

    #[test]
    fn every_module_is_compiled_without_fused_multiply_adds() {
        // The fixed options leave a product and a sum two roundings in either precision, with
        // no flag of the call's: the PTX holds a `mul` and an `add`, no `fma`. The same source
        // compiled by NVRTC without them holds an `fma`, so the check sees the option.
        let Some(dev) = cuda_or_skip() else { return };
        let body = |ptx: &str| ptx[ptx.find(".entry scale").unwrap()..].to_string();
        for (precision, real) in [(Precision::Single, "float"), (Precision::Double, "double")] {
            let fixed = body(
                &dev.ptx("fused", FUSABLE, precision, &["-DSCALE=2"])
                    .unwrap(),
            );
            assert!(!fixed.contains("fma."), "{precision:?}: {fixed}");
            assert!(fixed.contains("mul.") && fixed.contains("add."), "{fixed}");
            let options = vec![format!("-DREAL={real}"), "-DSCALE=2".into()];
            let plain = super::nvrtc::call(move || {
                let options = cudarc::nvrtc::CompileOptions {
                    options,
                    ..Default::default()
                };
                cudarc::nvrtc::compile_ptx_with_opts(FUSABLE, options)
                    .unwrap()
                    .to_src()
            })
            .unwrap();
            assert!(body(&plain).contains("fma."), "{precision:?}: {plain}");
        }
    }

    #[test]
    fn a_failed_cache_write_leaves_no_file_behind() {
        let dir = std::env::temp_dir().join(format!("voxel-ptx-cache-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("kernels.ptx");
        write_atomically(&path, "ptx");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "ptx");
        // A directory in its place: the rename fails, and the file of its own goes.
        let blocked = dir.join("blocked.ptx");
        std::fs::create_dir_all(blocked.join("inside")).unwrap();
        write_atomically(&blocked, "ptx");
        assert!(blocked.is_dir());
        let mut names: Vec<String> = (std::fs::read_dir(&dir).unwrap())
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .collect();
        names.sort();
        assert_eq!(names, ["blocked.ptx", "kernels.ptx"]);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
