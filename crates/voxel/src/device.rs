//! Where a solve of the engine runs, and in which precision.

use contracts::ContractError;
use rayon::ThreadPoolBuilder;

use crate::VoxelError;

/// The device a solve runs on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Device {
    /// The CPU, on a rayon pool of `threads` threads built for each call: the reference of the
    /// engine, in double precision throughout, whose result is the same bit for bit on any
    /// number of threads (every sum runs in a fixed order).
    Cpu {
        /// The number of threads, at least 1.
        threads: usize,
    },
}

/// The floating point precision of a device's fields and kernels.
///
/// Sums of amounts and balances are always in double. The CPU ([`Device::Cpu`]) runs in double
/// whatever is asked: it is the reference the GPU's single and double precision are checked
/// against.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Precision {
    /// 32-bit floats, the GPU's default.
    #[default]
    Single,
    /// 64-bit floats.
    Double,
}

impl Device {
    /// `f` on the device's threads: for [`Device::Cpu`], inside a rayon pool of its threads.
    ///
    /// Errors: [`VoxelError::Contract`] for a CPU of 0 threads; [`VoxelError::Solver`] where the
    /// pool cannot be built.
    pub(crate) fn run<T: Send>(&self, f: impl FnOnce() -> T + Send) -> Result<T, VoxelError> {
        match *self {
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
