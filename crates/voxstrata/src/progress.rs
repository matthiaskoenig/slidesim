//! The progress of a voxel run on stderr ([`install`]): the lines the voxel engine logs at
//! [`log::Level::Info`] and above (where it is, how long it has left), each prefixed `voxstrata: `
//! as the command's other notes; its debug lines stay silent.

use log::{Level, LevelFilter, Log, Metadata, Record};

/// The logger of a voxel run's progress.
struct Progress;

impl Log for Progress {
    fn enabled(&self, metadata: &Metadata<'_>) -> bool {
        metadata.level() <= Level::Info && metadata.target().starts_with("voxel")
    }

    fn log(&self, record: &Record<'_>) {
        if self.enabled(record.metadata()) {
            eprintln!("voxstrata: {}", record.args());
        }
    }

    fn flush(&self) {}
}

/// The logger.
static PROGRESS: Progress = Progress;

/// Prints the voxel engine's lines of [`log::Level::Info`] and above on stderr from now on; a
/// second call (or another logger set first) changes nothing.
pub(crate) fn install() {
    if log::set_logger(&PROGRESS).is_ok() {
        log::set_max_level(LevelFilter::Info);
    }
}
