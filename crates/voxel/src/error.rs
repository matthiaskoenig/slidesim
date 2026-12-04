use vessels::TreeId;

/// Errors of the voxel engine.
#[derive(Debug, thiserror::Error)]
pub enum VoxelError {
    /// The grid cannot be built: a voxel size that is not positive, bounds that are no box or not
    /// a whole number of voxels. The message names the values.
    #[error("voxel grid: {0}")]
    Grid(String),
    /// The vessel set cannot be read.
    #[error("vessel set: {0}")]
    Vessels(#[from] vessels::VesselError),
    /// A count past what the engine's 32-bit indices hold: the voxels of a grid that carries a
    /// vessel graph, or the vessel pieces of the graph.
    #[error("at least {count} {what}, more than the {limit} a 32-bit index holds")]
    Capacity {
        /// What is counted.
        what: &'static str,
        /// The count reached.
        count: u64,
        /// The most there may be.
        limit: u64,
    },
    /// A tree's graph is not a tree the engine can simulate; the message names the nodes or
    /// segments.
    #[error("tree {}: {message}", tree.letter())]
    Topology {
        /// The tree.
        tree: TreeId,
        /// What is wrong, naming the nodes or segments.
        message: String,
    },
    /// A terminal cannot be coupled to the tissue: outside the grid's box, or with no tissue
    /// voxel in its reach.
    #[error(
        "terminal of tree {} at [{}, {}, {}] um: {message}",
        tree.letter(),
        at_um[0],
        at_um[1],
        at_um[2]
    )]
    Terminal {
        /// The tree of the terminal.
        tree: TreeId,
        /// The terminal point in um.
        at_um: [f64; 3],
        /// What is wrong.
        message: String,
    },
    /// The multirate transport needs more time step levels than the study allows
    /// (`voxel.levels_max`).
    #[error("{cells} cells need {needed} time step levels, more than voxel.levels_max {cap}")]
    Levels {
        /// The number of cells beyond the cap.
        cells: usize,
        /// The levels the fastest of them needs.
        needed: u32,
        /// The cap, `voxel.levels_max`.
        cap: u32,
    },
    /// The run does not fit the device's memory; computed before anything is allocated.
    #[error("the run needs {needed} bytes of device memory, and {free} are free")]
    Memory {
        /// The bytes the run needs.
        needed: u64,
        /// The bytes free on the device.
        free: u64,
    },
    /// The CUDA driver, NVRTC or a kernel failed.
    #[error("CUDA: {0}")]
    Cuda(String),
    /// The result store cannot be written.
    #[error("result store: {0}")]
    Store(String),
    /// A solve did not converge.
    #[error("solver: {0}")]
    Solver(String),
    /// A perfusion solve reached its residual's tolerance but not its imbalance's within
    /// `more` further iterations; the numbers are those of the best iterate since, the one of
    /// the lowest imbalance (never of the last).
    #[error(
        "solver: {solver} reached its residual's tolerance at iteration {first} but not the \
         imbalance's within {more} further iterations; its best iterate, iteration {best}: \
         relative residual {residual:e}, imbalance {imbalance:e}, imbalance tolerance \
         {tolerance:e}"
    )]
    Imbalance {
        /// The solver, e.g. the perfusion's conjugate gradient on the GPU.
        solver: &'static str,
        /// The first iteration whose residual was within its tolerance.
        first: u32,
        /// The iterations after `first` the imbalance was given.
        more: u32,
        /// The iteration of the best iterate.
        best: u32,
        /// The best iterate's relative residual `|b - A x| / |b|`.
        residual: f64,
        /// The best iterate's imbalance.
        imbalance: f64,
        /// The best iterate's imbalance tolerance.
        tolerance: f64,
    },
    /// The study or the scene is invalid.
    #[error(transparent)]
    Contract(#[from] contracts::ContractError),
}
