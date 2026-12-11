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
    /// The lobules of a lobules scene cannot be built ([`lobules::Lobules::new`],
    /// [`lobules::Lobules3d::new`]): the message names what of the spec is wrong.
    #[error(transparent)]
    Lobules(#[from] lobules::LobuleError),
    /// A count past what the engine holds: past its 32-bit indices (the voxels of a card's slab
    /// with its halo, the vessel pieces of the graph, the cells and faces of the transport).
    #[error("at least {count} {what}, more than the {limit} {within}")]
    Capacity {
        /// What is counted, naming the card whose slab holds it where the limit is a card's:
        /// "voxels of card 0's slab with its halo".
        what: String,
        /// The count reached.
        count: u64,
        /// The most there may be.
        limit: u64,
        /// What sets the limit, after the limit: "a 32-bit index holds".
        within: &'static str,
    },
    /// The grid cannot be cut into the parts asked for along an axis: every part is a run of
    /// whole groups of [`crate::partition::ALIGN`] layers, and the axis has fewer groups than
    /// parts ([`crate::partition::Partition::new`]).
    #[error(
        "cannot cut the {voxels} voxels along {axis} into {parts} parts at multiples of {align} \
         voxels: each part needs at least {align}",
        align = crate::partition::ALIGN
    )]
    Partition {
        /// The axis, `x`, `y` or `z`.
        axis: char,
        /// The voxels along the axis that are cut.
        voxels: usize,
        /// The parts asked for.
        parts: usize,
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
    /// A flow of the transport runs from a cell to one of a pressure at least as high: the
    /// upwind graph of the flows, acyclic where every flow follows the pressure drop of one
    /// pressure field, would have a cycle ([`crate::transport::SweepOrder`]). A cell is named
    /// `voxel [i, j, k]` or `node n`.
    #[error(
        "the flow from {up} ({up_pa} Pa) to {down} ({down_pa} Pa) runs against their pressures: \
         the upwind graph would have a cycle"
    )]
    Cycle {
        /// The cell the flow comes from.
        up: String,
        /// The cell the flow goes to.
        down: String,
        /// The pressure of `up` in Pa.
        up_pa: f64,
        /// The pressure of `down` in Pa.
        down_pa: f64,
    },
    /// The implicit diffusion of a field's step did not reach its tolerance: the conjugate
    /// gradient stopped after its most iterations
    /// ([`crate::transport::DIFFUSION_MAX_ITERATIONS`]) or broke down, its residual relative to
    /// its right-hand side still above the tolerance of the precision
    /// ([`contracts::DIFFUSION_RTOL_DOUBLE`], [`contracts::DIFFUSION_RTOL_SINGLE`]).
    /// The message names the step's diffusion number and a shorter `time.dt` as the remedy (the
    /// number scales with the step).
    #[error(
        "the implicit diffusion of field '{field}' did not converge in the step to {time} s: \
         residual {residual:e} of the right-hand side after {iterations} iterations at the \
         diffusion number {kappa:.3e}; a shorter `time.dt` lowers it"
    )]
    Diffusion {
        /// The id of the field.
        field: String,
        /// The time in s at the step's end; NaN for a diffusion stepped on its own, outside a
        /// transport ([`crate::transport::Diffusion::step`]).
        time: f64,
        /// The diffusion number of the step, `dt max D / S`.
        kappa: f64,
        /// The iterations taken.
        iterations: u32,
        /// The residual `||b - A x|| / ||b||` it stopped at.
        residual: f64,
    },
    /// A part of the run does not fit the device's memory; computed before anything of it is
    /// allocated.
    #[error(
        "{part} needs {needed} bytes ({:.1} GB) of device memory, and {free} bytes ({:.1} GB) \
         are free",
        gigabytes(*needed),
        gigabytes(*free)
    )]
    Memory {
        /// The part: `the perfusion solve of the bile`, `the transport of field 'ged'`.
        part: String,
        /// The bytes the part needs.
        needed: u64,
        /// The bytes free on the device.
        free: u64,
    },
    /// The run does not fit the host's memory: the least it takes ([`crate::host::host_bytes`])
    /// exceeds what the host has available for it; computed before anything large is allocated.
    #[error(
        "the run needs at least {needed} bytes of host memory for its {voxels} voxels, and \
         {available} are available"
    )]
    HostMemory {
        /// The least bytes the run takes.
        needed: u64,
        /// The voxels of the grid.
        voxels: u64,
        /// The bytes available ([`crate::host::available_host_memory`]).
        available: u64,
    },
    /// The cell model of the study cannot be coupled to the voxels: sbmlsim-core's CUDA target
    /// refuses it (events, delays, algebraic rules), or its coupled species, its conservation
    /// laws or the compartments of its species are not what the voxel engine takes
    /// ([`crate::cells::CellModel::load`]); or its host build fails. The message names the cause.
    #[error("the cell model: {0}")]
    Cells(String),
    /// The cell model of a voxel failed in a split step ([`crate::cells::Cells::step`]): its
    /// step fell below `1e-10` of the interval, or it made the most step attempts
    /// ([`crate::cells::CELL_MAX_STEPS`]). On the CPU the lowest failing voxel.
    #[error("the cell model of voxel {voxel:?} failed between {t0} s and {t1} s: {reason}")]
    CellStep {
        /// The voxel along x, y and z.
        voxel: [usize; 3],
        /// The start of the split step in s.
        t0: f64,
        /// The end of the split step in s.
        t1: f64,
        /// Why: `its step fell below 1e-10 of the interval` or `it made 10000 step attempts`.
        reason: String,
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
    /// A perfusion solve reached its residual's tolerance but not its imbalance's: the
    /// imbalance stopped falling, the `more` iterations after iteration `fell` lowered it below
    /// `factor` times its lowest at none; the numbers are those of the best iterate since the
    /// residual's convergence, the one of the lowest imbalance (never of the last).
    #[error(
        "solver: {solver} reached its residual's tolerance at iteration {first} but not the \
         imbalance's: none of the {more} iterations after iteration {fell} lowered the \
         imbalance below {factor} times its lowest; its best iterate, iteration {best}: \
         relative residual {residual:e}, imbalance {imbalance:e}, imbalance tolerance \
         {tolerance:e}"
    )]
    Imbalance {
        /// The solver, e.g. the perfusion's conjugate gradient on the GPU.
        solver: &'static str,
        /// The first iteration whose residual was within its tolerance.
        first: u32,
        /// The last iteration whose imbalance fell below `factor` times the lowest before it.
        fell: u32,
        /// The factor by which the imbalance must fall below its lowest within `more`
        /// iterations.
        factor: f64,
        /// The iterations after `fell` that did not lower the imbalance by `factor`.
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
    /// The imbalance of a perfusion solve cannot be resolved: its rounding floor
    /// `eps * S / inflow` exceeds `ceiling`, the inflow tiny relative to the pressures'
    /// magnitudes `S = sum_i (|A| |x| + |b|)_i` (e.g. a large common pressure offset).
    #[error(
        "solver: the perfusion's imbalance cannot be resolved: its rounding floor eps * S / \
         inflow is {floor:e}, above {ceiling:e}; the inflow {inflow:e} um^3/s is tiny relative \
         to the pressure magnitudes S = sum_i (|A| |x| + |b|)_i = {magnitude:e} um^3/s (e.g. a \
         large common pressure offset)"
    )]
    ImbalanceFloor {
        /// The rounding floor `eps * S / inflow`.
        floor: f64,
        /// The most the floor may be, [`crate::perfusion::IMBALANCE_CEILING`].
        ceiling: f64,
        /// The inflow in um^3/s.
        inflow: f64,
        /// The magnitudes `S` in um^3/s.
        magnitude: f64,
    },
    /// The sweep cut into the parts of a partition still changed a value across a cut after the
    /// most passes a step may take.
    #[error("the sweep of field '{field}' did not settle after {passes} passes across the cuts")]
    Passes {
        /// The id of the field.
        field: String,
        /// The passes taken.
        passes: u32,
    },
    /// The fixed-point amounts of a field in single precision on a CUDA device left their range
    /// between two checks of a run ([`crate::transport::Transport::check_fixed_point`]): its
    /// concentrations rose far past the largest its scale was set for, so its values cannot be
    /// trusted. Double precision has no fixed point.
    #[error(
        "the amounts of field '{field}' in single precision left the range of their fixed point \
         between {from} s and {to} s: its concentrations rose far past {c_max} mM, the largest \
         its scale holds; run the study in double precision (voxel.precision \"double\")"
    )]
    FixedPoint {
        /// The id of the field.
        field: String,
        /// The time of the last check that found the amounts within their range, in s.
        from: f64,
        /// The time of the check that found them out of it, in s.
        to: f64,
        /// The largest concentration the scale holds, in mM.
        c_max: f64,
    },
    /// The exchange between cards failed or was aborted by a rank that failed
    /// ([`crate::partition::Exchange`]).
    #[error("the exchange between cards: {0}")]
    Exchange(String),
    /// The study or the scene is invalid.
    #[error(transparent)]
    Contract(#[from] contracts::ContractError),
}

impl VoxelError {
    /// The error of a transport's step that ends at `time` s: a [`VoxelError::Diffusion`] of its
    /// diffusion, stepped on its own, at that time; any other error as it is.
    pub(crate) fn at(self, time: f64) -> VoxelError {
        match self {
            VoxelError::Diffusion {
                field,
                kappa,
                iterations,
                residual,
                ..
            } => VoxelError::Diffusion {
                field,
                time,
                kappa,
                iterations,
                residual,
            },
            other => other,
        }
    }
}

/// `bytes` in GB (1e9 bytes).
fn gigabytes(bytes: u64) -> f64 {
    bytes as f64 / 1e9
}
