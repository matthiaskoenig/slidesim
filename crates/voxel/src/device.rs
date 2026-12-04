//! Where a solve of the engine runs, and in which precision.

use contracts::ContractError;
use rayon::ThreadPoolBuilder;

use crate::VoxelError;
use crate::cuda::CudaDevice;

/// The device a solve runs on.
#[derive(Debug, Clone)]
pub enum Device {
    /// The CPU, on a rayon pool of `threads` threads built for each call: the reference of the
    /// engine, in double precision throughout, whose result is the same bit for bit on any
    /// number of threads (every sum runs in a fixed order).
    Cpu {
        /// The number of threads, at least 1.
        threads: usize,
    },
    /// A CUDA GPU: the fields on the device in the precision asked, the vessel graph's nodes and
    /// the reductions' last steps on the host, on the threads of the rayon pool the solve is
    /// called in.
    Cuda(CudaDevice),
}

/// The floating point precision of a device's fields and kernels.
///
/// Sums of amounts and balances are always in double. The CPU ([`Device::Cpu`]) runs in double
/// whatever is asked: it is the reference the GPU's single and double precision are checked
/// against.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Precision {
    /// 32-bit floats, the GPU's default.
    #[default]
    Single,
    /// 64-bit floats.
    Double,
}

impl Device {
    /// The precision a solve on the device runs in when `asked` for: double on the CPU, the
    /// reference, whatever is asked; `asked` on a GPU.
    pub fn precision_used(&self, asked: Precision) -> Precision {
        match self {
            Device::Cpu { .. } => Precision::Double,
            Device::Cuda(_) => asked,
        }
    }

    /// `f` on the device's threads: for [`Device::Cpu`], inside a rayon pool of its threads; for
    /// [`Device::Cuda`], on the threads of the pool it is called in.
    ///
    /// Errors: [`VoxelError::Contract`] for a CPU of 0 threads; [`VoxelError::Solver`] where the
    /// pool cannot be built.
    pub(crate) fn run<T: Send>(&self, f: impl FnOnce() -> T + Send) -> Result<T, VoxelError> {
        match *self {
            Device::Cuda(_) => Ok(f()),
            Device::Cpu { threads } => {
                if threads == 0 {
                    return Err(VoxelError::Contract(ContractError::Invalid(
                        "a CPU device needs at least 1 thread, got 0 threads".into(),
                    )));
                }
                let pool = (ThreadPoolBuilder::new().num_threads(threads).build())
                    .map_err(|e| VoxelError::Solver(format!("a pool of {threads} threads: {e}")))?;
                Ok(pool.install(f))
            }
        }
    }
}
