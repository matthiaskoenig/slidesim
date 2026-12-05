//! Helpers of the engine's tests that need a CUDA device.

use crate::CudaDevice;

/// The environment variable which, set to `1`, makes a test that needs a CUDA device fail where
/// none opens instead of skipping: set on the machines with a GPU (hu-gpu).
pub const REQUIRE_CUDA_ENV: &str = "SLIDESIM_REQUIRE_CUDA";

/// The CUDA device 0 for a test, or `None` after printing `SKIP: no CUDA device` (and why) where
/// none opens: a test starts with `let Some(dev) = cuda_or_skip() else { return };`.
///
/// Panics where no device opens and [`REQUIRE_CUDA_ENV`] is `1`.
pub fn cuda_or_skip() -> Option<CudaDevice> {
    match CudaDevice::open(0) {
        Ok(device) => Some(device),
        Err(e) => {
            if std::env::var(REQUIRE_CUDA_ENV).is_ok_and(|v| v == "1") {
                panic!("{REQUIRE_CUDA_ENV}=1 and no CUDA device opens: {e}");
            }
            eprintln!("SKIP: no CUDA device ({e})");
            None
        }
    }
}
