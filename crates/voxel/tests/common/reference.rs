//! The frozen reference extracts of the explicit multirate transport (MUSCL faces, Heun's
//! method): the amounts of set 10 per region of the box every second of 300 s, in the trees and
//! the beads mode, at 1000 and 400 um, with a bolus and with a constant infusion. They are written
//! once, while the explicit scheme still runs (`tests/reference.rs`), and kept under
//! `testdata/voxels/explicit` as the reference of the agreement gates of its successor.

use std::path::{Path, PathBuf};

use contracts::{Inflow, VoxelOptions};
use serde_json::{Value, json};
use voxel::Grid;
use voxel::transport::TransportPlan;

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

/// The amount of each region in mM um^3, `sum S_c u_c` over its cells in the order of the cells,
/// of the concentrations `state` of the transport of `plan` (its tissue cells by their voxels'
/// columns, its nodes in the lumen).
pub fn region_amounts(regions: &Regions, plan: &TransportPlan, state: &[f64]) -> Vec<f64> {
    assert_eq!(state.len(), plan.cells(), "a concentration per cell");
    let storage = plan.storage();
    let mut amounts = vec![0.0; regions.names.len()];
    // The tissue cells follow their voxels' order: the voxels in order are the cells in order.
    for (v, &column) in regions.column.iter().enumerate() {
        if let Some(c) = plan.cell_of_voxel(v) {
            amounts[usize::from(column)] += storage[c] * state[c];
        }
    }
    let nodes = plan.tissue_cells()..plan.cells();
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

    /// The case of `mode` at `voxel_um` with a bolus or an infusion.
    const fn new(mode: &'static str, voxel_um: f64, bolus: bool) -> Case {
        Case {
            mode,
            voxel_um,
            bolus,
        }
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
    /// at time 0 and held at 0.5 mM at both inflow tags). Otherwise the defaults: the Courant
    /// number 0.45, at most 24 levels, curve times every second.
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
        assert_eq!(options.curve_dt, CURVE_DT_S, "curve times every second");
        options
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
    /// The commit of the code that computed them.
    pub commit: String,
    /// The case ([`Case::name`]).
    pub case: String,
    /// The device that computed them.
    pub device: String,
    /// The precision of the device's concentrations.
    pub precision: String,
    /// The base step of the multirate scheme in s.
    pub base_dt_s: f64,
    /// The levels of the multirate scheme above level 0 (a level halves the step).
    pub levels: u32,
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
            base_dt_s: value["base_dt_s"].as_f64().unwrap(),
            levels: u32::try_from(value["levels"].as_u64().unwrap()).unwrap(),
            times: numbers(&value["times"]),
            regions: (value["regions"].as_array().unwrap().iter())
                .map(|r| r.as_str().unwrap().to_string())
                .collect(),
            amounts: (value["amounts"].as_array().unwrap().iter())
                .map(numbers)
                .collect(),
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
        let head = [
            ("scheme", json!(self.scheme)),
            ("commit", json!(self.commit)),
            ("case", json!(self.case)),
            ("device", json!(self.device)),
            ("precision", json!(self.precision)),
            ("base_dt_s", json!(self.base_dt_s)),
            ("levels", json!(self.levels)),
        ];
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
