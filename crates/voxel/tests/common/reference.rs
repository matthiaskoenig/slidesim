//! The frozen reference extracts of the explicit transport the implicit sweep replaced (MUSCL
//! faces, Heun's method, multirate steps): the amounts of set 10 per region of the box every
//! second of 300 s, in the trees and the beads mode, at 1000 and 400 um, with a bolus and with a
//! constant infusion. They were written once, while the explicit scheme still ran, and are kept
//! under `testdata/voxels/explicit` as the reference of the agreement gates of its successor, the
//! implicit sweep: its runs ([`run_case`]), their measures against a reference ([`compare`]), the
//! gates ([`Gates`]) and the default step they choose ([`DEFAULT_DT`]).

use std::path::{Path, PathBuf};

use contracts::{FieldSpec, Inflow, Precision, VoxelOptions};
use serde_json::{Value, json};
use voxel::perfusion::PerfusionSolution;
use voxel::transport::{Transport, TransportPlan};
use voxel::{Grid, PerfusionProblem};

use super::transport::{balance, set_10_flow_at, set_10_recorded_flow_at};

/// The columns of the box along x and along y.
pub const COLUMNS: usize = 4;

/// The end of a case's run in s.
pub const END_S: f64 = 300.0;

/// The step of the times of an extract in s.
pub const CURVE_DT_S: f64 = 1.0;

/// The significant digits of an extract's amounts.
pub const DIGITS: usize = 10;

/// The regions of a box: `COLUMNS x COLUMNS` columns in x and y over all z, each voxel in the
/// column of its centre, and in the trees mode the lumen, every node of the vessel graph.
#[derive(Debug, Clone, PartialEq)]
pub struct Regions {
    /// The names of the regions in their order: `cij` of the column `i` along x and `j` along y,
    /// `c00`, `c01`, .. `c33`, then `lumen` where the regions have it.
    pub names: Vec<String>,
    /// The column of each voxel of the grid, `COLUMNS i + j`.
    pub column: Vec<u8>,
    /// Whether the last region is the lumen.
    pub lumen: bool,
}

impl Regions {
    /// The columns of `grid`, and the lumen where `lumen` is true (the trees mode).
    pub fn columns(grid: &Grid, lumen: bool) -> Regions {
        let extent: [f64; 2] = std::array::from_fn(|a| grid.dims[a] as f64 * grid.voxel_um);
        let column = (0..grid.len())
            .map(|v| {
                let centre = grid.centre_um(grid.ijk(v));
                let [i, j] = std::array::from_fn(|a| {
                    let x = (centre[a] - grid.min_um[a]) / extent[a];
                    ((x * COLUMNS as f64) as usize).min(COLUMNS - 1)
                });
                (COLUMNS * i + j) as u8
            })
            .collect();
        Regions {
            names: region_names(lumen),
            column,
            lumen,
        }
    }
}

/// The names of the regions of [`Regions::columns`]: the columns, then `lumen` where `lumen` is
/// true.
pub fn region_names(lumen: bool) -> Vec<String> {
    let mut names: Vec<String> = (0..COLUMNS * COLUMNS)
        .map(|r| format!("c{}{}", r / COLUMNS, r % COLUMNS))
        .collect();
    if lumen {
        names.push("lumen".into());
    }
    names
}

/// The cells of a transport as the amounts of the regions read them: the storage of each cell
/// (the tissue cells in the order of their voxels, then the nodes) and the cell of each voxel.
pub struct Cells {
    /// The storage of each cell in um^3.
    pub storage: Vec<f64>,
    /// The cell of each voxel, `None` where it is no cell.
    pub voxel_cell: Vec<Option<usize>>,
    /// The tissue cells, the first cells.
    pub tissue_cells: usize,
}

impl Cells {
    /// The cells of `plan` of a grid of `voxels` voxels.
    pub fn of_plan(plan: &TransportPlan, voxels: usize) -> Cells {
        Cells {
            storage: plan.storage().to_vec(),
            voxel_cell: (0..voxels).map(|v| plan.cell_of_voxel(v)).collect(),
            tissue_cells: plan.tissue_cells(),
        }
    }

    /// The cells of the transport of a field of the porosity `porosity` through `problem`, as
    /// its plan has them: the free voxels (some tissue and no bead) of the storage `porosity *
    /// tissue * volume`, then the nodes of their lumen's volume.
    pub fn of_problem(problem: &PerfusionProblem, porosity: f64) -> Cells {
        let volume = problem.grid.voxel_volume_um3();
        let tissue = problem.fractions.tissue_values();
        let bead = |v: usize| problem.bead_tag.get(v).copied().unwrap_or(0);
        let (mut storage, mut voxel_cell) = (Vec::new(), Vec::with_capacity(tissue.len()));
        for (v, &t) in tissue.iter().enumerate() {
            if t > 0.0 && bead(v) == 0 {
                voxel_cell.push(Some(storage.len()));
                storage.push(porosity * f64::from(t) * volume);
            } else {
                voxel_cell.push(None);
            }
        }
        let tissue_cells = storage.len();
        storage.extend(problem.graph.nodes.iter().map(|n| n.volume_um3));
        Cells {
            storage,
            voxel_cell,
            tissue_cells,
        }
    }
}

/// The amount of each region in mM um^3, `sum S_c u_c` over its cells in the order of the cells,
/// of the concentrations `state` of a transport of `cells` (its tissue cells by their voxels'
/// columns, its nodes in the lumen).
pub fn region_amounts(regions: &Regions, cells: &Cells, state: &[f64]) -> Vec<f64> {
    let storage = &cells.storage;
    assert_eq!(state.len(), storage.len(), "a concentration per cell");
    let mut amounts = vec![0.0; regions.names.len()];
    // The tissue cells follow their voxels' order: the voxels in order are the cells in order.
    for (v, &column) in regions.column.iter().enumerate() {
        if let Some(c) = cells.voxel_cell[v] {
            amounts[usize::from(column)] += storage[c] * state[c];
        }
    }
    let nodes = cells.tissue_cells..storage.len();
    if regions.lumen {
        amounts[COLUMNS * COLUMNS] = nodes.map(|c| storage[c] * state[c]).sum();
    } else {
        assert!(nodes.is_empty(), "nodes without a lumen region");
    }
    amounts
}

/// A case of the extracts: set 10 in a mode at a voxel size with a bolus or a constant infusion.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Case {
    /// The mode of set 10, `trees` or `beads`.
    pub mode: &'static str,
    /// The edge of a voxel in um.
    pub voxel_um: f64,
    /// A bolus where true, the study's constant infusion where false.
    pub bolus: bool,
}

impl Case {
    /// The eight cases: each mode at 1000 and 400 um, each with a bolus and an infusion.
    pub const ALL: [Case; 8] = [
        Case::new("trees", 1000.0, true),
        Case::new("trees", 1000.0, false),
        Case::new("trees", 400.0, true),
        Case::new("trees", 400.0, false),
        Case::new("beads", 1000.0, true),
        Case::new("beads", 1000.0, false),
        Case::new("beads", 400.0, true),
        Case::new("beads", 400.0, false),
    ];

    /// The cases at the production resolution: set 10 beads at 100 um, with a bolus and an
    /// infusion. Apart from [`Case::ALL`]: their extracts are written on CUDA in single precision
    /// ([`Case::precision`]), and the sweep reaches them on CUDA alone.
    pub const PRODUCTION: [Case; 2] = [
        Case::new("beads", 100.0, true),
        Case::new("beads", 100.0, false),
    ];

    /// The case of `mode` at `voxel_um` with a bolus or an infusion.
    const fn new(mode: &'static str, voxel_um: f64, bolus: bool) -> Case {
        Case {
            mode,
            voxel_um,
            bolus,
        }
    }

    /// The case of [`Case::ALL`] or [`Case::PRODUCTION`] named `name` ([`Case::name`]).
    ///
    /// # Panics
    ///
    /// Where no case has the name.
    pub fn named(name: &str) -> Case {
        (Case::ALL.into_iter().chain(Case::PRODUCTION))
            .find(|case| case.name() == name)
            .unwrap_or_else(|| panic!("no case {name}"))
    }

    /// The name of the case, `set10_{mode}_{voxel_um}um_{bolus|infusion}`.
    pub fn name(&self) -> String {
        let input = if self.bolus { "bolus" } else { "infusion" };
        format!("set10_{}_{}um_{input}", self.mode, self.voxel_um)
    }

    /// The inflow tags of the mode: the arterial and portal roots of the trees, the arterial and
    /// portal terminals of the beads.
    pub fn inflow_tags(&self) -> [&'static str; 2] {
        match self.mode {
            "trees" => ["A_root", "P_root"],
            "beads" => ["A_terminal", "P_terminal"],
            mode => panic!("no mode {mode}"),
        }
    }

    /// The options of the case: the bolus, 0.5 mM for 20 s at both inflow tags falling to 0 over
    /// the next second (`voxel.inflow`); the infusion, the shipped study as it is (the field at 0
    /// at time 0 and held at 0.5 mM at both inflow tags). Otherwise the defaults: curve times
    /// every second.
    pub fn options(&self) -> VoxelOptions {
        let inflow = if self.bolus {
            (self.inflow_tags().iter())
                .map(|tag| Inflow {
                    tag: (*tag).into(),
                    field: "ged".into(),
                    points: vec![[0.0, 0.5], [20.0, 0.5], [21.0, 0.0]],
                })
                .collect()
        } else {
            Vec::new()
        };
        let options = VoxelOptions {
            inflow,
            ..VoxelOptions::default()
        };
        assert_eq!(
            options.curve_dt, None,
            "curve times every second, the default"
        );
        assert_eq!(contracts::DEFAULT_CURVE_DT, CURVE_DT_S);
        options
    }

    /// The precision of the case's frozen extract: single at 100 um, where the explicit
    /// transport in double does not fit the 24 GB of a CUDA device, else double.
    pub fn precision(&self) -> Precision {
        if self.voxel_um < 400.0 {
            Precision::Single
        } else {
            Precision::Double
        }
    }

    /// Whether the case has the lumen region: the trees mode.
    pub fn lumen(&self) -> bool {
        self.mode == "trees"
    }
}

/// The amounts of a case per region and time, with their provenance.
#[derive(Debug, Clone, PartialEq)]
pub struct Extract {
    /// The transport scheme that computed them.
    pub scheme: String,
    /// The commit of the code that computed them. A commit of a squash-merged PR is not on main;
    /// it stays reachable through the PR's ref (`refs/pull/<n>/head`): d30b805 (the explicit
    /// extracts) through PR #42, 4c0d4de (the 100 um bolus extract and the sweep pins) through
    /// PR #43.
    pub commit: String,
    /// The case ([`Case::name`]).
    pub case: String,
    /// The device that computed them.
    pub device: String,
    /// The precision of the device's concentrations.
    pub precision: String,
    /// The step in s: the explicit scheme's base step (that of its level 0, `base_dt_s` in the
    /// file), the sweep's step (`dt_s`).
    pub dt_s: f64,
    /// The explicit scheme's levels above level 0 (a level halves the step); `None` for the
    /// sweep, whose files have no such key.
    pub levels: Option<u32>,
    /// The times in s.
    pub times: Vec<f64>,
    /// The names of the regions ([`Regions`]).
    pub regions: Vec<String>,
    /// The amount of each region at each time in mM um^3, `amounts[region][time]`, to [`DIGITS`]
    /// significant digits.
    pub amounts: Vec<Vec<f64>>,
}

impl Extract {
    /// The file of `case`'s extract, `testdata/voxels/explicit/{name}.json`.
    pub fn path(case: &Case) -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../testdata/voxels/explicit")
            .join(format!("{}.json", case.name()))
    }

    /// The file of the implicit sweep's extract of `case` at [`DEFAULT_DT`], the regression pin
    /// of its amounts, `testdata/voxels/sweep/{name}.json`.
    pub fn sweep_path(case: &Case) -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../testdata/voxels/sweep")
            .join(format!("{}.json", case.name()))
    }

    /// The extract in the file `path`.
    pub fn load(path: impl AsRef<Path>) -> Extract {
        let path = path.as_ref();
        let text =
            std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let value: Value =
            serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let text = |key: &str| {
            value[key]
                .as_str()
                .unwrap_or_else(|| panic!("{key}"))
                .to_string()
        };
        let numbers = |v: &Value| -> Vec<f64> {
            (v.as_array().unwrap().iter())
                .map(|x| x.as_f64().unwrap())
                .collect()
        };
        Extract {
            scheme: text("scheme"),
            commit: text("commit"),
            case: text("case"),
            device: text("device"),
            precision: text("precision"),
            dt_s: (value.get("dt_s").or(value.get("base_dt_s")))
                .and_then(Value::as_f64)
                .unwrap_or_else(|| panic!("dt_s or base_dt_s")),
            levels: (value.get("levels")).map(|n| u32::try_from(n.as_u64().unwrap()).unwrap()),
            times: numbers(&value["times"]),
            regions: (value["regions"].as_array().unwrap().iter())
                .map(|r| r.as_str().unwrap().to_string())
                .collect(),
            amounts: (value["amounts"].as_array().unwrap().iter())
                .map(numbers)
                .collect(),
        }
    }

    /// The extract up to the time `end` s.
    pub fn until(&self, end: f64) -> Extract {
        let n = self.times.iter().take_while(|&&t| t <= end).count();
        Extract {
            times: self.times[..n].to_vec(),
            amounts: self.amounts.iter().map(|row| row[..n].to_vec()).collect(),
            ..self.clone()
        }
    }

    /// Writes the extract to the file `path`, its amounts rounded to [`DIGITS`] significant
    /// digits: JSON, each region's amounts on a line of their own.
    pub fn write(&self, path: impl AsRef<Path>) {
        self.write_to_digits(path, DIGITS);
    }

    /// [`Extract::write`] with the amounts rounded to `digits` significant digits, 17 to keep
    /// their bits.
    pub fn write_to_digits(&self, path: impl AsRef<Path>, digits: usize) {
        let line = |values: &[f64]| serde_json::to_string(values).unwrap();
        let rows: Vec<String> = (self.amounts.iter())
            .map(|row| {
                let rounded: Vec<f64> = row.iter().map(|&x| significant(x, digits)).collect();
                format!("    {}", line(&rounded))
            })
            .collect();
        let mut head = vec![
            ("scheme", json!(self.scheme)),
            ("commit", json!(self.commit)),
            ("case", json!(self.case)),
            ("device", json!(self.device)),
            ("precision", json!(self.precision)),
        ];
        match self.levels {
            Some(levels) => {
                head.push(("base_dt_s", json!(self.dt_s)));
                head.push(("levels", json!(levels)));
            }
            None => head.push(("dt_s", json!(self.dt_s))),
        }
        let mut text = String::from("{\n");
        for (key, value) in head {
            text += &format!("  \"{key}\": {value},\n");
        }
        text += &format!("  \"times\": {},\n", line(&self.times));
        text += &format!(
            "  \"regions\": {},\n",
            serde_json::to_string(&self.regions).unwrap()
        );
        text += &format!("  \"amounts\": [\n{}\n  ]\n}}\n", rows.join(",\n"));
        let path = path.as_ref();
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    }
}

/// `x` rounded to `digits` significant digits.
pub fn significant(x: f64, digits: usize) -> f64 {
    format!("{x:.*e}", digits - 1).parse().unwrap()
}

/// The commit of the checkout, after asserting that the code of the transport (the voxel engine's
/// sources and kernels, and the contracts) has no change against it: the extracts are those of
/// the commit.
pub fn clean_commit() -> String {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let git = |args: &[&str]| {
        let out = std::process::Command::new("git")
            .arg("-C")
            .arg(&root)
            .args(args)
            .output()
            .unwrap();
        assert!(out.status.success(), "git {args:?}");
        String::from_utf8(out.stdout).unwrap().trim().to_string()
    };
    let changes = git(&[
        "status",
        "--porcelain",
        "--",
        "crates/voxel/src",
        "crates/voxel/kernels",
        "crates/contracts",
        "testdata/studies/voxels",
        "testdata/vessels",
    ]);
    assert!(
        changes.is_empty(),
        "the transport differs from its commit:\n{changes}"
    );
    git(&["rev-parse", "HEAD"])
}

/// The scheme of the implicit sweep's extracts.
pub const SWEEP_SCHEME: &str = "implicit upwind sweep, backward Euler";

/// The default step of the implicit sweep in s: the largest of [`CANDIDATES`] that meets every
/// gate ([`Gates::LIMITS`]) on the four cases at 400 um
/// (`the_default_step_meets_the_accuracy_gates_at_400_um`, `tests/accuracy.rs`), the design's
/// Amendment 1 (first-order upwind backward Euler at 0.25 s, gates of 3 %). Measured at 400 um
/// (the worst case of each gate: time error against dt/16 to 60 s, amounts, arrival, bolus peak
/// against the frozen explicit extracts to 300 s):
///
/// | step  | time    | amounts | arrival | peak    |
/// |-------|---------|---------|---------|---------|
/// | 0.1 s | 0.90 %  | 2.31 %  | 0.69 s  | 1.90 %  |
/// | 0.25 s| 2.26 %  | 2.54 %  | 0.71 s  | 3.04 %  |
/// | 0.5 s | 4.03 %  | 4.49 %  | 0.75 s  | 4.85 %  |
/// | 1 s   | 6.53 %  | 7.55 %  | 0.78 s  | 8.23 %  |
///
/// The time error is first order, about 9 % per s of step on either grid; 0.5 s misses the time
/// error and the amounts.
pub const DEFAULT_DT: f64 = 0.25;

/// The candidate steps of the sweep in s, ascending: each divides the cell model's half split
/// step of 2.5 s.
pub const CANDIDATES: [f64; 4] = [0.1, 0.25, 0.5, 1.0];

/// The output times of the gates in s.
pub const OUTPUTS: [f64; 7] = [0.0, 5.0, 15.0, 30.0, 60.0, 120.0, 300.0];

/// The output times ([`OUTPUTS`]) up to `end` s.
pub fn outputs_to(end: f64) -> Vec<f64> {
    OUTPUTS.into_iter().filter(|&t| t <= end).collect()
}

/// A case with its perfusion: the problem, its flow, the study's field and the regions, from
/// which the sweep runs at any step ([`Perfused::run`]).
pub struct Perfused {
    /// The case.
    pub case: Case,
    /// Set 10 in the case's mode at its voxel size.
    pub problem: PerfusionProblem,
    /// The perfusion of the problem, on the CPU in double to 1e-10.
    pub flow: PerfusionSolution,
    /// The study's field.
    pub field: FieldSpec,
    /// The regions of the box.
    pub regions: Regions,
}

impl Perfused {
    /// The perfusion of `case` with the shipped study ([`set_10_flow_at`]), the one the sweep's
    /// extracts (`testdata/voxels/sweep`) were recorded with, and its regions.
    pub fn new(case: &Case) -> Perfused {
        Perfused::of(case, set_10_flow_at(case.mode, case.voxel_um))
    }

    /// The perfusion of `case` that the frozen explicit extracts (`testdata/voxels/explicit`)
    /// were recorded with, before the calibration of the trees study
    /// ([`set_10_recorded_flow_at`]), and its regions: the comparisons with them run on it.
    pub fn recorded(case: &Case) -> Perfused {
        Perfused::of(case, set_10_recorded_flow_at(case.mode, case.voxel_um))
    }

    /// `case` with its problem, perfusion and field, and its regions.
    fn of(
        case: &Case,
        (problem, flow, field): (PerfusionProblem, PerfusionSolution, FieldSpec),
    ) -> Perfused {
        assert_eq!(
            field.initial,
            0.0,
            "{}: the field at 0 at time 0",
            case.name()
        );
        let regions = Regions::columns(&problem.grid, case.lumen());
        Perfused {
            case: *case,
            problem,
            flow,
            field,
            regions,
        }
    }

    /// The implicit sweep at the step `dt` s on the CPU in double, on the threads of the rayon
    /// pool it is called in, from time 0 to `end` s: the amounts per region at every second
    /// ([`CURVE_DT_S`]). Asserts the balance within 1e-12.
    pub fn run(&self, dt: f64, end: f64) -> Extract {
        let name = self.case.name();
        let plan = TransportPlan::new(&self.problem, &self.flow, &self.field, &self.case.options())
            .unwrap()
            .with_step(dt)
            .unwrap();
        let threads = rayon::current_num_threads();
        let cells = Cells::of_plan(&plan, self.problem.grid.len());
        let mut transport = Transport::new(plan, threads).unwrap();
        let seconds = (end / CURVE_DT_S).round() as u32;
        assert_eq!(
            f64::from(seconds) * CURVE_DT_S,
            end,
            "{name}: whole seconds"
        );
        let mut amounts = vec![Vec::new(); self.regions.names.len()];
        let mut times = Vec::new();
        for k in 0..=seconds {
            let t = f64::from(k) * CURVE_DT_S;
            transport.advance(t).unwrap();
            let state = transport.state().unwrap();
            let row = region_amounts(&self.regions, &cells, &state);
            for (r, a) in amounts.iter_mut().zip(row) {
                r.push(a);
            }
            times.push(t);
        }
        let balance = balance(&transport, 0.0);
        assert!(
            balance.abs() <= 1e-12,
            "{name} at {dt} s: balance {balance:e}"
        );
        Extract {
            scheme: SWEEP_SCHEME.into(),
            commit: String::new(),
            case: name,
            device: format!("CPU, {threads} threads"),
            precision: "double".into(),
            dt_s: dt,
            levels: None,
            times,
            regions: self.regions.names.clone(),
            amounts,
        }
    }
}

/// The implicit sweep of `case` at the step `dt` s from time 0 to `end` s ([`Perfused::run`]).
pub fn run_case(case: &Case, dt: f64, end: f64) -> Extract {
    Perfused::new(case).run(dt, end)
}

/// The measures of a run against a reference of the same case and times ([`compare`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Measures {
    /// The largest error of a region's amount at an output time over the region's peak.
    pub amounts: f64,
    /// The largest difference of a region's front arrival in s, with the infusion (0 with the
    /// bolus).
    pub arrival_s: f64,
    /// The largest difference of a region's peak over its reference peak, with the bolus (0 with
    /// the infusion).
    pub peak: f64,
}

/// The measures of `run` against `reference`, of the same case at the same times, over the
/// regions whose reference peak `P_r = max_t a_ref_r(t)` is at least 1e-3 of the largest:
///
/// - amounts: `max_r max_t |a_r(t) - a_ref_r(t)| / P_r` over the times `outputs`;
/// - arrival (the infusion): `max_r |t_r - t_ref_r|` of the first time a region reaches half its
///   amount at the last time, on each run its own, linear between the seconds;
/// - peak (the bolus): `max_r |max_t a_r - max_t a_ref_r| / P_r`.
///
/// # Panics
///
/// Where the cases, the regions or the times differ, or an output time is not among the times.
pub fn compare(run: &Extract, reference: &Extract, outputs: &[f64]) -> Measures {
    assert_eq!(run.case, reference.case, "the cases");
    assert_eq!(run.regions, reference.regions, "{}: the regions", run.case);
    assert_eq!(run.times, reference.times, "{}: the times", run.case);
    let case = Case::named(&reference.case);
    let at: Vec<usize> = (outputs.iter())
        .map(|t| {
            (run.times.iter())
                .position(|s| s == t)
                .unwrap_or_else(|| panic!("{}: no time {t} s", run.case))
        })
        .collect();
    let peaks = peaks(reference);
    let mut measures = Measures {
        amounts: 0.0,
        arrival_s: 0.0,
        peak: 0.0,
    };
    for r in significant_regions(&peaks) {
        let (a, a_ref, p) = (&run.amounts[r], &reference.amounts[r], peaks[r]);
        for &k in &at {
            measures.amounts = measures.amounts.max((a[k] - a_ref[k]).abs() / p);
        }
        if case.bolus {
            let peak = a.iter().copied().fold(0.0, f64::max);
            measures.peak = measures.peak.max((peak - p).abs() / p);
        } else {
            let arrival = (arrival(&run.times, a) - arrival(&reference.times, a_ref)).abs();
            measures.arrival_s = measures.arrival_s.max(arrival);
        }
    }
    measures
}

/// The peak of each region of `extract`, `max_t a_r(t)`.
pub fn peaks(extract: &Extract) -> Vec<f64> {
    (extract.amounts.iter())
        .map(|row| row.iter().copied().fold(0.0, f64::max))
        .collect()
}

/// The regions whose peak of `peaks` is at least 1e-3 of the largest.
pub fn significant_regions(peaks: &[f64]) -> Vec<usize> {
    let largest = peaks.iter().copied().fold(0.0, f64::max);
    assert!(largest > 0.0, "no region has an amount");
    (0..peaks.len())
        .filter(|&r| peaks[r] >= 1e-3 * largest)
        .collect()
}

/// The first time `amounts` at `times` reaches half its last value, linear between the times.
fn arrival(times: &[f64], amounts: &[f64]) -> f64 {
    let half = 0.5 * amounts[amounts.len() - 1];
    assert!(half > 0.0, "an amount at the last time");
    let k = (amounts.iter())
        .position(|&a| a >= half)
        .expect("the last time reaches half");
    if k == 0 {
        return times[0];
    }
    let (a0, a1) = (amounts[k - 1], amounts[k]);
    times[k - 1] + (half - a0) / (a1 - a0) * (times[k] - times[k - 1])
}

/// The errors of a step: its time error against a run at a 16th of the step and its measures
/// against the frozen explicit extract.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Gates {
    /// The amounts' error against the run at a 16th of the step ([`Measures::amounts`]).
    pub time: f64,
    /// The amounts' error against the frozen extract.
    pub amounts: f64,
    /// The front arrival's difference to the frozen extract in s.
    pub arrival_s: f64,
    /// The bolus peak's error against the frozen extract.
    pub peak: f64,
}

impl Gates {
    /// The limits of the design (Amendment 1): time error 3 %, amounts 3 %, front arrival 2 s,
    /// bolus peak 5 %.
    pub const LIMITS: Gates = Gates {
        time: 0.03,
        amounts: 0.03,
        arrival_s: 2.0,
        peak: 0.05,
    };

    /// The gates of the measures `time` against the run at a 16th of the step and `agreement`
    /// against the frozen extract.
    pub fn of(time: &Measures, agreement: &Measures) -> Gates {
        Gates {
            time: time.amounts,
            amounts: agreement.amounts,
            arrival_s: agreement.arrival_s,
            peak: agreement.peak,
        }
    }

    /// The names of the gates above their [`Gates::LIMITS`], empty where every gate is met.
    pub fn misses(&self) -> Vec<&'static str> {
        let limits = Gates::LIMITS;
        let checks = [
            ("time", self.time, limits.time),
            ("amounts", self.amounts, limits.amounts),
            ("arrival", self.arrival_s, limits.arrival_s),
            ("peak", self.peak, limits.peak),
        ];
        (checks.into_iter())
            .filter(|(_, value, limit)| value.is_nan() || value > limit)
            .map(|(name, _, _)| name)
            .collect()
    }
}
