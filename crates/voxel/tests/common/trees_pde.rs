//! Today's trees mode, the pieces of the vessel trees swept as cells of the implicit upwind sweep
//! (the PDE), on three cases, frozen before the delay trees replace it
//! (docs/superpowers/specs/2026-12-12-voxel-delay-trees-design.md): the shipped 0.5 mM infusion
//! on set 10 and on set 1000 at 1000 um to 300 s, against which the delays' accuracy is
//! measured, and a 1 mM bolus on the draining perfusion of set 10 (the frozen references', whose
//! arterial terminals drain their balls) to 60 s, which the delays' lagged routes must follow
//! within one step. Each extract holds, every second, the tissue amount, the lumen amount and the
//! amount that left through the venous root, under `testdata/voxels/trees_pde`.

use std::path::{Path, PathBuf};

use contracts::{FieldSpec, Inflow, VoxelOptions};
use serde_json::{Value, json};
use voxel::PerfusionProblem;
use voxel::perfusion::PerfusionSolution;
use voxel::transport::{Transport, TransportPlan};

use super::reference::{CURVE_DT_S, DEFAULT_DT, SWEEP_SCHEME, significant};
use super::transport::{balance, set_10_flow_on, set_10_flow_on_vessels, set_10_recorded_flow_at};

/// The vessels and the perfusion of a case of the PDE's extracts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PdeVessels {
    /// Set 10 with the shipped, calibrated trees study.
    Set10,
    /// Set 1000 (`VOXSTRATA_VESSELS_1000`, outside the repository) with the shipped trees study.
    Set1000,
    /// Set 10 with the perfusion of the frozen explicit references
    /// ([`super::transport::recorded_perfusion`]), whose arterial terminals drain their balls.
    Set10Draining,
}

/// A case of the PDE's extracts: the trees study at 1000 um on its vessels, with the shipped
/// infusion or a bolus, to its end.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PdeCase {
    /// The name of the case and of its file.
    pub name: &'static str,
    /// The vessels and the perfusion.
    pub vessels: PdeVessels,
    /// A bolus of 1 mM for 20 s ([`bolus_options`]) where true, the shipped 0.5 mM infusion where
    /// false.
    pub bolus: bool,
    /// The end of the run in s.
    pub end_s: f64,
}

/// The CPU threads of the runs.
pub const PDE_THREADS: usize = 4;

/// The edge of a voxel of the cases in um.
pub const PDE_VOXEL_UM: f64 = 1000.0;

/// The three cases.
pub const PDE_CASES: [PdeCase; 3] = [
    PdeCase {
        name: "set10_1000um_infusion",
        vessels: PdeVessels::Set10,
        bolus: false,
        end_s: 300.0,
    },
    PdeCase {
        name: "set1000_1000um_infusion",
        vessels: PdeVessels::Set1000,
        bolus: false,
        end_s: 300.0,
    },
    PdeCase {
        name: "set10_draining_1000um_bolus",
        vessels: PdeVessels::Set10Draining,
        bolus: true,
        end_s: 60.0,
    },
];

/// The options of a bolus: 1 mM for 20 s at the arterial and the portal root, falling to 0 over
/// the next second (`voxel.inflow`, as the reference cases' bolus of 0.5 mM); curve times every
/// second, the default.
pub fn bolus_options() -> VoxelOptions {
    let inflow = (["A_root", "P_root"].into_iter())
        .map(|tag| Inflow {
            tag: tag.into(),
            field: "ged".into(),
            points: vec![[0.0, 1.0], [20.0, 1.0], [21.0, 0.0]],
        })
        .collect();
    VoxelOptions {
        inflow,
        ..VoxelOptions::default()
    }
}

impl PdeCase {
    /// The case named `name`.
    ///
    /// # Panics
    ///
    /// Where no case has the name.
    pub fn named(name: &str) -> PdeCase {
        (PDE_CASES.into_iter())
            .find(|case| case.name == name)
            .unwrap_or_else(|| panic!("no case {name}"))
    }

    /// The file of the case's extract, `testdata/voxels/trees_pde/{name}.json`.
    pub fn path(&self) -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../testdata/voxels/trees_pde")
            .join(format!("{}.json", self.name))
    }

    /// The options of the case: the bolus's ([`bolus_options`]), or the shipped study's as they
    /// are.
    pub fn options(&self) -> VoxelOptions {
        if self.bolus {
            bolus_options()
        } else {
            VoxelOptions::default()
        }
    }

    /// The problem, its perfusion on [`PDE_THREADS`] CPU threads and the study's field.
    ///
    /// # Panics
    ///
    /// For set 1000 where `VOXSTRATA_VESSELS_1000` names no vessel set.
    pub fn perfused(&self) -> (PerfusionProblem, PerfusionSolution, FieldSpec) {
        match self.vessels {
            PdeVessels::Set10 => set_10_flow_on("trees", PDE_VOXEL_UM, PDE_THREADS),
            PdeVessels::Set1000 => {
                let dir = std::env::var_os("VOXSTRATA_VESSELS_1000")
                    .expect("VOXSTRATA_VESSELS_1000: the directory of the vessel set 1000");
                set_10_flow_on_vessels("trees", PDE_VOXEL_UM, Path::new(&dir), PDE_THREADS)
            }
            PdeVessels::Set10Draining => set_10_recorded_flow_at("trees", PDE_VOXEL_UM),
        }
    }

    /// Today's trees mode on the case at [`DEFAULT_DT`] on the CPU in double, on the threads of
    /// the rayon pool it is called in, from time 0 to its end: the amounts every second
    /// ([`CURVE_DT_S`]). Asserts the balance within 1e-12. The commit is left empty.
    pub fn run(&self) -> PdeExtract {
        let (problem, flow, field) = self.perfused();
        let plan = TransportPlan::new(&problem, &flow, &field, &self.options())
            .unwrap()
            .with_step(DEFAULT_DT)
            .unwrap();
        let threads = rayon::current_num_threads();
        let mut transport = Transport::new(plan, threads).unwrap();
        let venous: Vec<usize> = (transport.boundaries().iter().enumerate())
            .filter(|(_, b)| b.tag == "V_root")
            .map(|(k, _)| k)
            .collect();
        assert!(!venous.is_empty(), "{}: no V_root", self.name);
        let seconds = (self.end_s / CURVE_DT_S).round() as u32;
        let mut extract = PdeExtract {
            case: self.name.into(),
            commit: String::new(),
            scheme: SWEEP_SCHEME.into(),
            device: format!("CPU, {threads} threads"),
            precision: "double".into(),
            dt_s: DEFAULT_DT,
            t: Vec::new(),
            tissue: Vec::new(),
            lumen: Vec::new(),
            v_out: Vec::new(),
        };
        for k in 0..=seconds {
            let t = f64::from(k) * CURVE_DT_S;
            transport.advance(t).unwrap();
            let amounts = transport.amounts().unwrap();
            let totals = transport.boundary().unwrap();
            extract.t.push(t);
            extract.tissue.push(amounts.tissue);
            extract.lumen.push(amounts.lumen);
            extract
                .v_out
                .push(venous.iter().map(|&b| totals.outflow[b]).sum());
        }
        let balance = balance(&transport, 0.0);
        assert!(balance.abs() <= 1e-12, "{}: balance {balance:e}", self.name);
        extract
    }
}

/// The amounts of a case of today's trees mode every second, with their provenance.
#[derive(Debug, Clone, PartialEq)]
pub struct PdeExtract {
    /// The case ([`PdeCase::name`]).
    pub case: String,
    /// The commit of the code that computed them: the transport as main has it, before the
    /// delay trees.
    pub commit: String,
    /// The transport scheme that computed them.
    pub scheme: String,
    /// The device that computed them.
    pub device: String,
    /// The precision of the device's concentrations.
    pub precision: String,
    /// The step in s.
    pub dt_s: f64,
    /// The times in s.
    pub t: Vec<f64>,
    /// The amount in the tissue at each time in mM um^3.
    pub tissue: Vec<f64>,
    /// The amount in the lumen of the trees at each time in mM um^3.
    pub lumen: Vec<f64>,
    /// The amount that left through the venous root since time 0, at each time, in mM um^3.
    pub v_out: Vec<f64>,
}

impl PdeExtract {
    /// The extract in the file `path`.
    pub fn load(path: impl AsRef<Path>) -> PdeExtract {
        let path = path.as_ref();
        let text =
            std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let value: Value =
            serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let text = |key: &str| {
            (value[key].as_str())
                .unwrap_or_else(|| panic!("{}: {key}", path.display()))
                .to_string()
        };
        let numbers = |key: &str| -> Vec<f64> {
            (value[key].as_array())
                .unwrap_or_else(|| panic!("{}: {key}", path.display()))
                .iter()
                .map(|x| x.as_f64().unwrap_or(f64::NAN))
                .collect()
        };
        PdeExtract {
            case: text("case"),
            commit: text("commit"),
            scheme: text("scheme"),
            device: text("device"),
            precision: text("precision"),
            dt_s: (value["dt_s"].as_f64()).unwrap_or_else(|| panic!("{}: dt_s", path.display())),
            t: numbers("t"),
            tissue: numbers("tissue"),
            lumen: numbers("lumen"),
            v_out: numbers("v_out"),
        }
    }

    /// Writes the extract to the file `path`, its amounts to 17 significant digits (their bits):
    /// JSON, each series on a line of its own.
    pub fn write(&self, path: impl AsRef<Path>) {
        let line = |values: &[f64]| {
            let exact: Vec<f64> = values.iter().map(|&x| significant(x, 17)).collect();
            serde_json::to_string(&exact).unwrap()
        };
        let head = [
            ("case", json!(self.case)),
            ("commit", json!(self.commit)),
            ("scheme", json!(self.scheme)),
            ("device", json!(self.device)),
            ("precision", json!(self.precision)),
            ("dt_s", json!(self.dt_s)),
        ];
        let mut text = String::from("{\n");
        for (key, value) in head {
            text += &format!("  \"{key}\": {value},\n");
        }
        text += &format!("  \"t\": {},\n", line(&self.t));
        text += &format!("  \"tissue\": {},\n", line(&self.tissue));
        text += &format!("  \"lumen\": {},\n", line(&self.lumen));
        text += &format!("  \"v_out\": {}\n}}\n", line(&self.v_out));
        let path = path.as_ref();
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    }
}
