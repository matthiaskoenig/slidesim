//! The observation of a voxel run on the CPU ([`voxel::observe`]): the MRI signal and the CT
//! attenuation of every voxel from its blood, its lumen and its cells, the lumen of a voxel from
//! the vessel pieces nearest it, the region curves and the images of the store.

mod common;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use contracts::{
    CtAgent, CtProtocol, FieldSpec, MriAgent, MriProtocol, Precision, RESULT_3_CONTRACT,
    Result3Meta, Shares, VoxelOptions, VoxelRegion, VoxelSummary,
};
use rayon::ThreadPoolBuilder;
use serde_json::{Value, json};
use vessels::Capsule;
use voxel::cells::{CellCompartment, CellModel, Cells};
use voxel::observe::signal::{MriConstants, spgr};
use voxel::observe::{Image, ImageWeight, LumenMap, Observation};
use voxel::perfusion::{self, PerfusionSolution};
use voxel::run::{DeviceChoice, SUMMARY_FILE, run};
use voxel::store::{FieldLevels, RESULT_STORE, Store};
use voxel::transport::Transport;
use voxel::{Fractions, PerfusionProblem, VoxelError};
use zarrs::array::Array;
use zarrs::filesystem::FilesystemStore;

use common::cells::{bolus, cells_section, gadoxetate};
use common::studies::{scratch, shipped_study};
use common::sweep::random_state;
use common::transport::{ONE, plan_at, set_10_flow_at, tube, tube_in};

/// The threads of the run of the tests of a run.
const THREADS: usize = 4;

/// The global rayon pool of one thread, where the observation runs outside a pool of its own:
/// every test but the runs and that of the threads runs on one (a process each under nextest).
fn one_thread() {
    let _ = ThreadPoolBuilder::new().num_threads(1).build_global();
}

/// The step of the transports in s.
const DT: f64 = 0.25;

/// The field strength of the protocols in T: gadoxetate's r1 in blood 6.4 1/(mM s) there.
const FIELD_T: f64 = 3.0;

/// The attenuation of the tissue without agent in HU.
const HU0: f64 = 40.0;

/// The CT's HU per mM in the blood, the lumen and the cells.
const K: [f64; 3] = [25.0, 27.0, 31.0];

/// The r2* of the MRI's agent in 1/(mM s) in the blood, the lumen and the cells.
const R2S: [f64; 3] = [5.0, 6.0, 20.0];

/// An empty directory for the test `name`.
fn dir(name: &str) -> PathBuf {
    scratch("observe", name)
}

/// The MRI protocol at [`FIELD_T`] and `level` with the agent `ged`, its cell species
/// `cell_species`, the default r1 and the r2* of [`R2S`].
fn mri(level: u32, cell_species: Option<&str>) -> MriProtocol {
    MriProtocol {
        level,
        field_t: Some(FIELD_T),
        agents: vec![MriAgent {
            field: "ged".into(),
            cell_species: cell_species.map(String::from),
            r1: Shares::default(),
            r2s: Shares {
                blood: Some(R2S[0]),
                lumen: Some(R2S[1]),
                cells: Some(R2S[2]),
            },
        }],
        ..MriProtocol::default()
    }
}

/// The CT protocol of [`HU0`] with the agent `ged`, its cell species `cell_species`, of [`K`].
fn ct(cell_species: Option<&str>) -> CtProtocol {
    CtProtocol {
        hu0: HU0,
        agents: vec![CtAgent {
            field: "ged".into(),
            cell_species: cell_species.map(String::from),
            k: K,
        }],
    }
}

/// The options of an observation with MRI at `level`, CT and the regions `regions`, the agent's
/// cell species `ged` where `cells`.
fn options(level: u32, cells: bool, regions: Vec<VoxelRegion>) -> VoxelOptions {
    let species = cells.then_some("ged");
    VoxelOptions {
        precision: Precision::Double,
        regions,
        mri: Some(mri(level, species)),
        ct: Some(ct(species)),
        ..VoxelOptions::default()
    }
}

/// A perfused problem with its transport of the study's field on one thread, the cells of the
/// gadoxetate model where `cells` on one thread, and the observation of `options`.
struct Observed {
    problem: PerfusionProblem,
    field: FieldSpec,
    transport: Transport,
    model: Option<Arc<CellModel>>,
    cells: Option<Cells>,
    observation: Observation,
}

impl Observed {
    /// Set 10 in `mode` at `voxel_um`, perfused on one thread.
    fn set_10(mode: &str, voxel_um: f64, cells: bool, options: VoxelOptions) -> Observed {
        let (problem, flow, field) = set_10_flow_at(mode, voxel_um);
        Observed::of(problem, flow, field, cells, options)
    }

    /// `problem` with its perfusion `flow` and `field`.
    fn of(
        problem: PerfusionProblem,
        flow: PerfusionSolution,
        field: FieldSpec,
        cells: bool,
        options: VoxelOptions,
    ) -> Observed {
        let plan = plan_at(&problem, &flow, &field, &options, DT);
        let mut transport = Transport::new(plan, 1).unwrap();
        let model = cells.then(|| Arc::new(gadoxetate().0));
        let cells = (model.as_ref()).map(|model| {
            Cells::new(Arc::clone(model), &mut transport, 1, Precision::Double).unwrap()
        });
        let observation = Observation::new(
            &problem,
            &options,
            std::slice::from_ref(&field),
            model.as_deref(),
        )
        .unwrap();
        Observed {
            problem,
            field,
            transport,
            model,
            cells,
            observation,
        }
    }

    /// The transports of the observation.
    fn transports(&self) -> [&Transport; 1] {
        [&self.transport]
    }

    /// The tissue cells of the transport.
    fn tissue_cells(&self) -> usize {
        self.transport.plan().unwrap().tissue_cells()
    }

    /// The field's porosity.
    fn porosity(&self) -> f64 {
        contracts::voxel_field(&self.field).unwrap().porosity
    }

    /// The place of the state `id` among the cells' stored states.
    fn stored(&self, id: &str) -> usize {
        let model = self.model.as_ref().unwrap();
        (model.stored.iter())
            .position(|&k| model.source.state_ids[k] == id)
            .unwrap()
    }

    /// Sets the blood of the tissue cells to `blood(cell)`, the lumen of the nodes to
    /// `lumen(node)`, and with cells the stored state `ged` of each voxel's cell to its
    /// concentration `cells(voxel)` in the hepatocytes, the other states to `other(voxel)`.
    fn set(
        &mut self,
        blood: impl Fn(usize) -> f64,
        lumen: impl Fn(usize) -> f64,
        cells: impl Fn(usize) -> f64,
        other: impl Fn(usize) -> f64,
    ) {
        let tissue_cells = self.tissue_cells();
        let state: Vec<f64> = (0..self.transport.cells())
            .map(|c| {
                if c < tissue_cells {
                    blood(c)
                } else {
                    lumen(c - tissue_cells)
                }
            })
            .collect();
        self.transport.set_state(&state).unwrap();
        if self.model.is_some() {
            let (p, ged) = (self.porosity(), self.stored("ged"));
            let tissue = &self.problem.fractions.tissue;
            let in_cells = self.cells.as_mut().expect("the cells of the model");
            let mut stored = in_cells.stored().unwrap();
            for (j, values) in stored.iter_mut().enumerate() {
                for (v, value) in values.iter_mut().enumerate() {
                    if value.is_nan() {
                        continue;
                    }
                    *value = if j == ged {
                        cells(v) * (1.0 - p) * f64::from(tissue[v])
                    } else {
                        other(v)
                    };
                }
            }
            in_cells.set_stored(&stored).unwrap();
        }
    }

    /// A random state of the seed `seed`: the blood, the lumen and every state of the cells.
    fn randomize(&mut self, seed: u64) {
        let voxels = self.problem.grid.len();
        let n = self.transport.cells();
        let tissue_cells = self.tissue_cells();
        let u = random_state(n, seed);
        let c = random_state(voxels, seed + 1);
        let o = random_state(voxels, seed + 2);
        self.set(
            |cell| u[cell],
            |node| u[tissue_cells + node],
            |v| 2.0 * c[v],
            |v| o[v],
        );
    }

    /// The MRI signal and the CT attenuation of each voxel.
    fn signals(&self) -> (Vec<f64>, Vec<f64>) {
        let transports = self.transports();
        let now = (self.observation)
            .at(&transports, self.cells.as_ref())
            .unwrap();
        let signals = now.signals();
        (signals.mri.unwrap(), signals.ct.unwrap())
    }

    /// The region curves now, by their names.
    fn curves(&self) -> Vec<(String, f64)> {
        let transports = self.transports();
        let now = (self.observation)
            .at(&transports, self.cells.as_ref())
            .unwrap();
        self.observation
            .names()
            .into_iter()
            .zip(now.curves())
            .collect()
    }

    /// The images now at an output time of `levels`.
    fn images(&self, levels: FieldLevels) -> Vec<Image> {
        let transports = self.transports();
        let now = (self.observation)
            .at(&transports, self.cells.as_ref())
            .unwrap();
        let mut images = Vec::new();
        now.images(levels, &mut |image| {
            images.push(image);
            Ok(())
        })
        .unwrap();
        images
    }

    /// The voxels holding a cell.
    fn with_cells(&self) -> Vec<bool> {
        let stored = self.cells.as_ref().unwrap().stored().unwrap();
        stored[0].iter().map(|y| !y.is_nan()).collect()
    }
}

/// The value of the curve `name` of `curves`.
fn curve(curves: &[(String, f64)], name: &str) -> f64 {
    (curves.iter())
        .find(|(n, _)| n == name)
        .unwrap_or_else(|| panic!("no curve {name}"))
        .1
}

/// Whether `a` and `b` agree to `rtol` relative to the larger.
fn close(a: f64, b: f64, rtol: f64) -> bool {
    (a - b).abs() <= rtol * a.abs().max(b.abs())
}

#[test]
fn a_uniform_field_gives_the_closed_form_signal() {
    one_thread();
    // Blood 0.3 mM, lumen 0.5 mM and hepatocytes 1.2 mM everywhere: each voxel's rates are the
    // protocol's base rates and the agent's terms of its blood, lumen and cell shares, the lumen
    // that of its group (none where no vessel piece is reached); its signal the spoiled
    // gradient echo of them. With no agent anywhere it is the tissue's own.
    let mut observed = Observed::set_10("trees", 1000.0, true, options(0, true, Vec::new()));
    let (cb, cl, cc) = (0.3, 0.5, 1.2);
    observed.set(|_| cb, |_| cl, |_| cc, |_| 0.0);
    let protocol = mri(0, Some("ged"));
    let constants = MriConstants::of(&protocol);
    let r1 = [6.4, 6.4, 14.6];
    let (p, tissue) = (
        observed.porosity(),
        observed.problem.fractions.tissue.clone(),
    );
    let lumen = observed.observation.lumen();
    let (signal, _) = observed.signals();
    let mut tissue_voxels = 0;
    for (v, &t) in tissue.iter().enumerate() {
        let t = f64::from(t);
        let reached = lumen.group_of(v as u32).is_some();
        let shares = [p * t, 1.0 - t, (1.0 - p) * t];
        let c = [cb, if reached { cl } else { 0.0 }, cc];
        let (mut rate1, mut rate2) = (1.0 / protocol.t1_s, 1.0 / protocol.t2s_s);
        for i in 0..3 {
            rate1 += r1[i] * shares[i] * c[i];
            rate2 += R2S[i] * shares[i] * c[i];
        }
        let expected = spgr(&constants, rate1, rate2);
        if t > 0.0 {
            tissue_voxels += 1;
            assert!(
                close(signal[v], expected, 1e-15),
                "{v}: {} {expected}",
                signal[v]
            );
        }
    }
    assert!(tissue_voxels > 100_000, "{tissue_voxels}");

    observed.set(|_| 0.0, |_| 0.0, |_| 0.0, |_| 0.0);
    let (signal, _) = observed.signals();
    let a = protocol.flip_deg.to_radians();
    let e1 = (-protocol.tr_s / protocol.t1_s).exp();
    let plain = protocol.m0 * a.sin() * (1.0 - e1) / (1.0 - a.cos() * e1)
        * (-protocol.te_s / protocol.t2s_s).exp();
    for (v, &t) in tissue.iter().enumerate() {
        if t > 0.0 {
            assert!(close(signal[v], plain, 1e-15), "{v}: {} {plain}", signal[v]);
        }
    }
}

/// The level `level` of the image `name` at the output time 0 of the store in `out`.
fn level(out: &Path, name: &str, level: usize) -> (Vec<f32>, [usize; 3]) {
    let storage = Arc::new(FilesystemStore::new(out.join(RESULT_STORE)).unwrap());
    let array = Array::open(storage, &format!("/fields/{name}/{level}")).unwrap();
    let shape = array.shape().to_vec();
    let values: Vec<f32> = array
        .retrieve_array_subset(&zarrs::array::ArraySubset::new_with_ranges(&[
            0..1,
            0..shape[1],
            0..shape[2],
            0..shape[3],
        ]))
        .unwrap();
    let dims = [shape[3] as usize, shape[2] as usize, shape[1] as usize];
    (values, dims)
}

#[test]
fn an_mri_voxel_is_the_mean_of_its_fine_voxels() {
    one_thread();
    // Set 10 trees at 400 um (250 x 250 x 50 voxels, levels 0 to 2), a random state: level 2 of
    // the written `mri`, the MRI volume, holds in each voxel the mean of the finite signals of
    // level 0 in its block of 4^3 voxels.
    let mut observed = Observed::set_10("trees", 400.0, false, options(2, false, Vec::new()));
    observed.randomize(11);
    // Every level of each, from level 0.
    let images = observed.images(FieldLevels::All);
    let names: Vec<&str> = images.iter().map(|image| image.name.as_str()).collect();
    assert_eq!(names, ["mri", "ct"]);
    let grid = observed.problem.grid;
    let out = dir("mri-mean");
    let meta = Result3Meta {
        contract: RESULT_3_CONTRACT.into(),
        grid: contracts::GridMeta {
            min_um: grid.min_um,
            voxel_um: grid.voxel_um,
            dims: grid.dims,
        },
        times: vec![0.0],
        fields: vec!["mri".into(), "ct".into()],
        properties: Vec::new(),
        mri_level: Some(2),
    };
    let mut store = Store::create(&out, &grid, &meta).unwrap();
    for image in images {
        let name = &image.name;
        assert_eq!(image.weight, ImageWeight::Plain, "{name}");
        assert_eq!(image.first, 0, "{name}");
        let first = observed.observation.first_level(name, FieldLevels::Coarse);
        // The MRI's level and the CT's, at the MRI's resolution, at every output time.
        assert_eq!(first, 2, "{name}");
        store.write_field_levels(name, 0, &image.levels, 0).unwrap();
    }
    store.finish().unwrap();
    let (fine, [nx, ny, nz]) = level(&out, "mri", 0);
    let (coarse, cdims) = level(&out, "mri", 2);
    assert_eq!(cdims, [nx.div_ceil(4), ny.div_ceil(4), nz.div_ceil(4)]);
    let mut finite = 0;
    for k in 0..cdims[2] {
        for j in 0..cdims[1] {
            for i in 0..cdims[0] {
                let (mut sum, mut n) = (0.0, 0);
                for kk in 4 * k..(4 * k + 4).min(nz) {
                    for jj in 4 * j..(4 * j + 4).min(ny) {
                        for ii in 4 * i..(4 * i + 4).min(nx) {
                            let s = fine[ii + nx * (jj + ny * kk)];
                            if s.is_finite() {
                                sum += f64::from(s);
                                n += 1;
                            }
                        }
                    }
                }
                let got = f64::from(coarse[i + cdims[0] * (j + cdims[1] * k)]);
                if n == 0 {
                    assert!(got.is_nan(), "[{i}, {j}, {k}]: {got}");
                } else {
                    finite += 1;
                    let mean = sum / n as f64;
                    assert!(close(got, mean, 1e-6), "[{i}, {j}, {k}]: {got} {mean}");
                }
            }
        }
    }
    assert!(finite > 1000, "{finite}");
}

#[test]
fn ct_is_linear_in_the_concentrations() {
    one_thread();
    // Two random states x and y of the blood, the lumen and the cells: the attenuation of a x + b
    // y less the tissue's is a times that of x plus b times that of y, per voxel.
    let mut observed = Observed::set_10("trees", 1000.0, true, options(0, true, Vec::new()));
    let (a, b) = (0.7, 1.9);
    let voxels = observed.problem.grid.len();
    let n = observed.transport.cells();
    let tissue_cells = observed.tissue_cells();
    let states = [11, 23].map(|seed| {
        (
            random_state(n, seed),
            random_state(voxels, seed + 1),
            random_state(voxels, seed + 2),
        )
    });
    let mut hu = Vec::new();
    for (u, c, o) in &states {
        observed.set(
            |cell| u[cell],
            |node| u[tissue_cells + node],
            |v| c[v],
            |v| o[v],
        );
        hu.push(observed.signals().1);
    }
    let [(ux, cx, ox), (uy, cy, oy)] = &states;
    let mix = |x: &[f64], y: &[f64], i: usize| a * x[i] + b * y[i];
    observed.set(
        |cell| mix(ux, uy, cell),
        |node| mix(ux, uy, tissue_cells + node),
        |v| mix(cx, cy, v),
        |v| mix(ox, oy, v),
    );
    let mixed = observed.signals().1;
    let mut finite = 0;
    for v in 0..voxels {
        if !mixed[v].is_finite() {
            assert!(hu[0][v].is_nan() && hu[1][v].is_nan(), "{v}");
            continue;
        }
        finite += 1;
        let (dx, dy) = (hu[0][v] - HU0, hu[1][v] - HU0);
        let lhs = mixed[v] - HU0;
        let scale = (a * dx).abs() + (b * dy).abs();
        assert!(
            (lhs - (a * dx + b * dy)).abs() <= 1e-12 * scale,
            "{v}: {lhs} {}",
            a * dx + b * dy
        );
    }
    assert_eq!(finite, voxels, "trees: no bead, every voxel has a signal");
}

#[test]
fn the_regions_sum_to_the_domain() {
    one_thread();
    // Regions tiling the box of set 10 in 2 x 2 x 1: the amounts in the blood and the cells of
    // the four sum to those of `all`, the lumen's to those of `all` less the pieces outside the
    // box; `all`'s blood is the transport's, its cells' the amount of `ged` (the law's species
    // in the hepatocytes), short of the cells' total of the field, which holds the bile's too.
    let half = [50_000.0, 50_000.0];
    let regions: Vec<VoxelRegion> = (0..4)
        .map(|q| {
            let (x, y) = (q % 2, q / 2);
            VoxelRegion {
                id: format!("q{x}{y}"),
                min_um: [x as f64 * half[0], y as f64 * half[1], 0.0],
                max_um: [(x + 1) as f64 * half[0], (y + 1) as f64 * half[1], 20_000.0],
            }
        })
        .collect();
    let ids: Vec<String> = regions.iter().map(|r| r.id.clone()).collect();
    let mut observed = Observed::set_10("trees", 1000.0, true, options(0, true, regions));
    observed.randomize(5);
    let curves = observed.curves();
    let names = observed.observation.names();
    assert_eq!(names[0], "region.all.ged.amount.blood");
    assert_eq!(
        &names[..8],
        [
            "region.all.ged.amount.blood",
            "region.all.ged.amount.lumen",
            "region.all.ged.amount.cells",
            "region.all.ged.mean.blood",
            "region.all.ged.mean.lumen",
            "region.all.ged.mean.cells",
            "region.all.mri",
            "region.all.ct"
        ]
    );
    assert_eq!(names.len(), 5 * 8);
    let sum = |what: &str| -> f64 {
        (ids.iter())
            .map(|id| curve(&curves, &format!("region.{id}.ged.amount.{what}")))
            .sum()
    };
    let all = |what: &str| curve(&curves, &format!("region.all.ged.amount.{what}"));
    for what in ["blood", "cells"] {
        assert!(close(sum(what), all(what), 1e-12), "{what}");
    }
    let state = observed.transport.state().unwrap();
    let storage = observed.transport.plan().unwrap().storage().to_vec();
    let tissue_cells = observed.tissue_cells();
    let outside: f64 = (observed.problem.graph.nodes.iter().enumerate())
        .filter(|(_, node)| node.voxel.is_none())
        .map(|(n, _)| storage[tissue_cells + n] * state[tissue_cells + n])
        .sum();
    assert!(outside > 0.0, "set 10's roots lie outside its box");
    assert!(close(sum("lumen") + outside, all("lumen"), 1e-12));
    let amounts = observed.transport.amounts().unwrap();
    assert!(close(all("blood"), amounts.blood, 1e-12));
    assert!(close(all("lumen"), amounts.lumen, 1e-12));
    let cells = observed.cells.as_ref().unwrap();
    let stored = cells.stored().unwrap();
    let volume = observed.problem.grid.voxel_volume_um3();
    let ged: f64 = (stored[observed.stored("ged")].iter())
        .filter(|y| !y.is_nan())
        .map(|y| volume * y)
        .sum();
    assert!(close(all("cells"), ged, 1e-12), "{} {ged}", all("cells"));
    assert!(all("cells") < cells.amounts().unwrap().coupled);
    let blood_volume: f64 = storage[..tissue_cells].iter().sum();
    let mean = curve(&curves, "region.all.ged.mean.blood");
    assert!(close(mean, amounts.blood / blood_volume, 1e-12), "{mean}");
    let (signal, hu) = observed.signals();
    for (name, values) in [("mri", signal), ("ct", hu)] {
        let finite: Vec<f64> = values.into_iter().filter(|s| s.is_finite()).collect();
        let mean = finite.iter().sum::<f64>() / finite.len() as f64;
        let got = curve(&curves, &format!("region.all.{name}"));
        assert!(close(got, mean, 1e-12), "{name}: {got} {mean}");
    }
}

#[test]
fn a_wide_vessel_lends_its_pieces_to_its_wall_voxels() {
    one_thread();
    // A vessel of a radius of 3 voxels at 100 um along the middle of a box 9 voxels across, its
    // lumen carved from the tissue: every voxel of its lumen is reached, and holds the lumen of
    // the piece of its cross-section's middle voxel (of the first or last piece beyond the
    // vessel's ends, its caps). Each piece's concentration differs.
    let problem = tube_in(300.0, 1000.0, 9);
    let (grid, graph) = (problem.grid, &problem.graph);
    let capsule = Capsule {
        a: [100.0, 450.0, 450.0],
        b: [4100.0, 450.0, 450.0],
        r: 300.0,
    };
    let fractions = Fractions::new(&grid, &[capsule], true);
    let storage: Vec<f64> = graph.nodes.iter().map(|n| n.volume_um3).collect();
    let map = LumenMap::new(graph, &grid, &fractions.tissue, &storage);
    let nodes: Vec<f64> = (0..graph.nodes.len()).map(|n| 1.0 + n as f64).collect();
    let middle: Vec<usize> = (0..grid.dims[0])
        .map(|i| {
            let piece = grid.index([i.clamp(1, 40), 4, 4]) as u32;
            (graph.nodes.iter())
                .position(|n| n.voxel == Some(piece))
                .unwrap()
        })
        .collect();
    let mut lumen_voxels = 0;
    for (v, &t) in fractions.tissue.iter().enumerate() {
        if t >= 1.0 {
            assert_eq!(map.group_of(v as u32), None, "{v}");
            continue;
        }
        lumen_voxels += 1;
        let [i, j, k] = grid.ijk(v);
        let group = map
            .group_of(v as u32)
            .unwrap_or_else(|| panic!("[{i}, {j}, {k}] is not reached"));
        let c = map.concentration(group, &nodes);
        // The storage-weighted mean of one piece: its concentration, to rounding.
        assert!(close(c, nodes[middle[i]], 1e-15), "[{i}, {j}, {k}]: {c}");
    }
    assert_eq!(map.lumen_voxels().len(), lumen_voxels);
    assert!(lumen_voxels > 40 * 25, "{lumen_voxels}");
    assert_eq!(map.unreached(), 0);
}

#[test]
fn bead_voxels_have_no_signal() {
    one_thread();
    // Set 10 with beads: a bead voxel holds no blood, no lumen and no cell, so neither a signal
    // nor an attenuation, nor a cell's image; every other voxel has both, and the region's means
    // leave the beads out.
    let mut observed = Observed::set_10("beads", 1000.0, true, options(0, true, Vec::new()));
    observed.randomize(3);
    let (signal, hu) = observed.signals();
    let beads = &observed.problem.bead_tag;
    assert!(beads.iter().any(|&b| b != 0));
    for (v, &bead) in beads.iter().enumerate() {
        let bead = bead != 0;
        assert_eq!(signal[v].is_nan(), bead, "{v}");
        assert_eq!(hu[v].is_nan(), bead, "{v}");
    }
    for image in observed.images(FieldLevels::All) {
        for (v, &b) in beads.iter().enumerate() {
            if b != 0 {
                assert!(image.levels[0][v].is_nan(), "{} {v}", image.name);
            }
        }
    }
    let curves = observed.curves();
    for name in [
        "region.all.mri",
        "region.all.ct",
        "region.all.ged.mean.blood",
    ] {
        assert!(curve(&curves, name).is_finite(), "{name}");
    }
    assert_eq!(curve(&curves, "region.all.ged.amount.lumen"), 0.0);
    assert!(curve(&curves, "region.all.ged.mean.lumen").is_nan());
}

#[test]
fn a_fully_lumen_voxel_shows_its_lumen() {
    one_thread();
    // The tube without tissue: every voxel is lumen alone, without blood or cells. Its signal and
    // attenuation are those of its lumen, the concentration of its group's pieces, each piece's
    // its own.
    let problem = tube(30.0, 1000.0);
    let flow = perfusion::solve(&problem, &ONE, Precision::Double, 1e-10).unwrap();
    let field = common::transport::field(0.0, true, &["A_root"], 1.0);
    let mut observed = Observed::of(problem, flow, field, false, options(0, false, Vec::new()));
    assert_eq!(observed.tissue_cells(), 0);
    observed.set(|_| 0.0, |node| 0.1 * (1 + node) as f64, |_| 0.0, |_| 0.0);
    let nodes = observed.transport.state().unwrap();
    let (signal, hu) = observed.signals();
    let protocol = mri(0, None);
    let constants = MriConstants::of(&protocol);
    let lumen = observed.observation.lumen();
    assert_eq!(lumen.unreached(), 0);
    for v in 0..observed.problem.grid.len() {
        let group = lumen.group_of(v as u32).expect("every voxel is lumen");
        let c = lumen.concentration(group, &nodes);
        assert!(c > 0.0);
        let expected = spgr(
            &constants,
            1.0 / protocol.t1_s + 6.4 * c,
            1.0 / protocol.t2s_s + R2S[1] * c,
        );
        assert!(close(signal[v], expected, 1e-15), "{v}");
        assert!(close(hu[v], HU0 + K[1] * c, 1e-15), "{v}");
    }
}

#[test]
fn observation_is_bitwise_alike_on_one_and_four_threads() {
    one_thread();
    // The curves, the signals and the images of a random state with cells and regions, the
    // observation made and taken on one thread and on four.
    let regions = vec![VoxelRegion {
        id: "left".into(),
        min_um: [0.0, 0.0, 0.0],
        max_um: [37_000.0, 100_000.0, 20_000.0],
    }];
    let mut observed = Observed::set_10("trees", 1000.0, true, options(1, true, regions.clone()));
    observed.randomize(17);
    let take = |threads: usize| {
        let pool = ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            let observation = Observation::new(
                &observed.problem,
                &options(1, true, regions.clone()),
                std::slice::from_ref(&observed.field),
                observed.model.as_deref(),
            )
            .unwrap();
            let transports = observed.transports();
            let now = observation
                .at(&transports, observed.cells.as_ref())
                .unwrap();
            let (curves, signals) = (now.curves(), now.signals());
            let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<u64>>();
            let mut images: Vec<(String, Vec<u32>)> = Vec::new();
            now.images(FieldLevels::All, &mut |image| {
                let bits = image.levels.iter().flatten().map(|x| x.to_bits()).collect();
                images.push((image.name, bits));
                Ok(())
            })
            .unwrap();
            (
                bits(&curves),
                bits(signals.mri.as_ref().unwrap()),
                bits(signals.ct.as_ref().unwrap()),
                images,
            )
        })
    };
    let one = take(1);
    let four = take(4);
    assert!(
        one == four,
        "the observation differs on one and four threads"
    );
    let names: Vec<&str> = one.3.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(
        names,
        ["cells.ged", "cells.ged_bi", "cells.ged_lumen", "mri", "ct"]
    );
}

/// The images' weights: a cell state in the hepatocytes by their volume, one in a compartment of
/// a fixed size (the bile, the intestinal lumen of the model) plainly.
#[test]
fn a_cell_state_is_weighted_by_its_compartment() {
    one_thread();
    let observed = Observed::set_10("beads", 1000.0, true, options(0, true, Vec::new()));
    let model = observed.model.as_ref().unwrap();
    let images = observed.images(FieldLevels::All);
    for Image { name, weight, .. } in &images {
        let expected = match name.strip_prefix("cells.") {
            Some(state) => {
                let k = (model.source.state_ids.iter())
                    .position(|id| id == state)
                    .unwrap();
                match model.compartment[k] {
                    CellCompartment::Cells => ImageWeight::Cells,
                    CellCompartment::Blood => ImageWeight::Blood,
                    CellCompartment::Fixed(_) => ImageWeight::Plain,
                    CellCompartment::None => panic!("{name} is no species"),
                }
            }
            None => ImageWeight::Plain,
        };
        assert_eq!(*weight, expected, "{name}");
    }
    assert_eq!(
        images[0].weight,
        ImageWeight::Cells,
        "cells.ged lies in Vli"
    );
}

/// Level 1 of `cells.ged` holds in each voxel the mean of its block of 2^3 voxels weighted by
/// their hepatocytes' volume `(1 - porosity) t`, the voxels without a cell left out; that of
/// `cells.ged_bi` (the bile, of a fixed size) the plain mean. The gadoxetate model stores no
/// species in the blood (its `ged_ext` is the field), so no cell image is weighted by the blood.
#[test]
fn a_coarse_cell_image_is_the_mean_weighted_by_the_hepatocytes() {
    one_thread();
    let mut observed = Observed::set_10("trees", 1000.0, true, options(0, true, Vec::new()));
    observed.randomize(29);
    let p = observed.porosity();
    let tissue = observed.problem.fractions.tissue.clone();
    let [nx, ny, nz] = observed.problem.grid.dims;
    let images = observed.images(FieldLevels::All);
    let mut checked = 0;
    for (name, hepatocytes) in [("cells.ged", true), ("cells.ged_bi", false)] {
        let image = images.iter().find(|image| image.name == name).unwrap();
        let (fine, coarse) = (&image.levels[0], &image.levels[1]);
        let [cx, cy, cz] = [nx.div_ceil(2), ny.div_ceil(2), nz.div_ceil(2)];
        assert_eq!(coarse.len(), cx * cy * cz);
        let mut differs = false;
        for k in 0..cz {
            for j in 0..cy {
                for i in 0..cx {
                    let (mut sum, mut weights, mut plain, mut n) = (0.0, 0.0, 0.0, 0);
                    for kk in 2 * k..(2 * k + 2).min(nz) {
                        for jj in 2 * j..(2 * j + 2).min(ny) {
                            for ii in 2 * i..(2 * i + 2).min(nx) {
                                let v = ii + nx * (jj + ny * kk);
                                if fine[v].is_nan() {
                                    continue;
                                }
                                let w = if hepatocytes {
                                    f64::from(((1.0 - p) * f64::from(tissue[v])) as f32)
                                } else {
                                    1.0
                                };
                                sum += w * f64::from(fine[v]);
                                weights += w;
                                plain += f64::from(fine[v]);
                                n += 1;
                            }
                        }
                    }
                    let got = f64::from(coarse[i + cx * (j + cy * k)]);
                    if weights == 0.0 {
                        assert!(got.is_nan(), "{name} [{i}, {j}, {k}]: {got}");
                        continue;
                    }
                    let mean = sum / weights;
                    assert!(
                        close(got, mean, 1e-6),
                        "{name} [{i}, {j}, {k}]: {got} {mean}"
                    );
                    differs |= !close(mean, plain / n as f64, 1e-4);
                    checked += 1;
                }
            }
        }
        // The hepatocytes' weights tell their mean from the plain one somewhere.
        assert_eq!(differs, hepatocytes, "{name}");
    }
    assert!(checked > 1000, "{checked}");
}

/// The cells' curves count the law's species in the hepatocytes alone (`ged`, not the bile's
/// `ged_bi` nor the intestinal lumen's `ged_lumen`): `mean.cells` of a region is the amount of
/// `ged` in its voxels with a cell over their hepatocytes' volume `(1 - porosity) t V`.
#[test]
fn the_mean_in_the_cells_is_the_hepatocytes_amount_over_their_volume() {
    one_thread();
    let regions = vec![VoxelRegion {
        id: "left".into(),
        min_um: [0.0, 0.0, 0.0],
        max_um: [37_000.0, 100_000.0, 20_000.0],
    }];
    let mut observed = Observed::set_10("trees", 1000.0, true, options(0, true, regions));
    let voxels = observed.problem.grid.len();
    let c = random_state(voxels, 31);
    observed.set(|_| 0.0, |_| 0.0, |v| 1.0 + c[v], |_| 5.0);
    let curves = observed.curves();
    let p = observed.porosity();
    let grid = observed.problem.grid;
    let volume = grid.voxel_volume_um3();
    let with_cells = observed.with_cells();
    let tissue = &observed.problem.fractions.tissue;
    for (r, inside) in [
        (
            "all",
            Box::new(|_: [usize; 3]| true) as Box<dyn Fn([usize; 3]) -> bool>,
        ),
        ("left", Box::new(|ijk: [usize; 3]| ijk[0] < 37)),
    ] {
        let (mut amount, mut held) = (0.0, 0.0);
        for v in 0..voxels {
            if with_cells[v] && inside(grid.ijk(v)) {
                let share = (1.0 - p) * f64::from(tissue[v]) * volume;
                amount += (1.0 + c[v]) * share;
                held += share;
            }
        }
        let got = curve(&curves, &format!("region.{r}.ged.amount.cells"));
        assert!(close(got, amount, 1e-12), "{r}: {got} {amount}");
        let mean = curve(&curves, &format!("region.{r}.ged.mean.cells"));
        assert!(
            close(mean, amount / held, 1e-12),
            "{r}: {mean} {}",
            amount / held
        );
        // The bile's and the intestinal lumen's 5 would lift it past every value of `ged`.
        assert!(mean < 2.0, "{r}: {mean}");
    }
}

/// The shipped study of set 10 in `mode` at 1000 um with the cells, the bolus, the regions
/// `regions`, MRI at `level` and CT, from 0 to 20 s with outputs at 0, 10 and 20 s, in double,
/// written into `dir`.
fn observed_study(dir: &Path, mode: &str, regions: Value, level: u32) -> PathBuf {
    shipped_study(dir, mode, 1000.0, |study| {
        study["cells"] = cells_section();
        study["time"]["end"] = Value::from(20.0);
        study["time"]["outputs"] = json!([0.0, 10.0, 20.0]);
        study["voxel"] = json!({
            "precision": "double",
            "inflow": bolus(mode),
            "curve_dt": 5.0,
            "regions": regions,
            "mri": serde_json::to_value(mri(level, Some("ged"))).unwrap(),
            "ct": serde_json::to_value(ct(Some("ged"))).unwrap(),
        });
    })
}

/// The total `name` of the store in `out`.
fn total(out: &Path, name: &str) -> Vec<f64> {
    let storage = Arc::new(FilesystemStore::new(out.join(RESULT_STORE)).unwrap());
    let array = Array::open(storage, &format!("/totals/{name}")).unwrap();
    array.retrieve_array_subset(&array.subset_all()).unwrap()
}

#[test]
fn a_run_writes_the_region_curves_and_the_images() {
    // Set 10 trees at 1000 um with the cells over 20 s: the store has the images of the cells'
    // species, of the MRI and of the CT at every output time, the attributes the MRI's level,
    // the totals each region's curves at every stop, `all`'s amounts those of the field's
    // totals, and the summary the observation.
    let dir = dir("run");
    let regions = json!([{"id": "left", "min_um": [0, 0, 0], "max_um": [50000, 100000, 20000]}]);
    let study = observed_study(&dir, "trees", regions, 1);
    let out = dir.join("out");
    let summary = run(&study, &out, DeviceChoice::Cpu, Some(THREADS)).unwrap();
    let storage = Arc::new(FilesystemStore::new(out.join(RESULT_STORE)).unwrap());
    let root = zarrs::group::Group::open(storage, "/").unwrap();
    let meta: Result3Meta = serde_json::from_value(root.attributes()["slidesim"].clone()).unwrap();
    assert_eq!(
        meta.fields,
        [
            "ged",
            "cells.ged",
            "cells.ged_bi",
            "cells.ged_lumen",
            "mri",
            "ct"
        ]
    );
    assert_eq!(meta.mri_level, Some(1));
    for name in ["cells.ged", "mri", "ct"] {
        for t in 0..3 {
            let (values, _) = level_at(&out, name, 1, t);
            assert!(values.iter().any(|v| v.is_finite()), "{name} at {t}");
        }
    }
    let times = total(&out, "time");
    assert_eq!(times, [0.0, 5.0, 10.0, 15.0, 20.0]);
    for what in ["blood", "lumen"] {
        let all = total(&out, &format!("region.all.ged.amount.{what}"));
        let field = total(&out, &format!("ged.amount.{what}"));
        for (a, f) in all.iter().zip(&field) {
            assert!(close(*a, *f, 1e-12), "{what}: {a} {f}");
        }
    }
    // The cells' is the hepatocytes' `ged`, the field's in the cells holds the bile's too.
    let all = total(&out, "region.all.ged.amount.cells");
    let ged = total(&out, "cells.ged.amount");
    for (a, g) in all.iter().zip(&ged) {
        assert!(close(*a, *g, 1e-12), "cells: {a} {g}");
    }
    let mri = total(&out, "region.left.mri");
    assert_eq!(mri.len(), times.len());
    assert!(mri.iter().all(|s| s.is_finite()));
    assert!(mri[4] > mri[0], "the agent brightens the liver: {mri:?}");
    let observation = summary.observation.as_ref().expect("an observation");
    assert_eq!(observation.regions, ["all", "left"]);
    assert_eq!(observation.mri_level, Some(1));
    assert!(observation.lumen_voxels > 0);
    assert!(summary.phases.observation > 0.0);
    let read: VoxelSummary =
        serde_json::from_str(&std::fs::read_to_string(out.join(SUMMARY_FILE)).unwrap()).unwrap();
    assert_eq!(read.observation, summary.observation);
}

/// The level `level` of the image `name` at the output time `t` of the store in `out`.
fn level_at(out: &Path, name: &str, level: usize, t: u64) -> (Vec<f32>, Vec<u64>) {
    let storage = Arc::new(FilesystemStore::new(out.join(RESULT_STORE)).unwrap());
    let array = Array::open(storage, &format!("/fields/{name}/{level}")).unwrap();
    let shape = array.shape().to_vec();
    let values: Vec<f32> = array
        .retrieve_array_subset(&zarrs::array::ArraySubset::new_with_ranges(&[
            t..t + 1,
            0..shape[1],
            0..shape[2],
            0..shape[3],
        ]))
        .unwrap();
    (values, shape)
}

#[test]
fn a_cell_species_outside_the_cells_is_refused_before_the_outputs() {
    // The MRI's agent names the model's bile species, which lies in no voxel's hepatocytes: the
    // run refuses the key as the model loads, and the outputs of an earlier run stay.
    let dir = dir("cell-species");
    let study = observed_study(&dir, "beads", json!([]), 0);
    let mut doc: Value = serde_json::from_str(&std::fs::read_to_string(&study).unwrap()).unwrap();
    doc["voxel"]["mri"]["agents"][0]["cell_species"] = Value::from("ged_bi");
    std::fs::write(&study, doc.to_string()).unwrap();
    let out = dir.join("out");
    std::fs::create_dir_all(&out).unwrap();
    std::fs::write(out.join(SUMMARY_FILE), "earlier").unwrap();
    let e = run(&study, &out, DeviceChoice::Cpu, Some(1)).unwrap_err();
    let message = e.to_string();
    assert!(
        message.contains("voxel.mri.agents[0].cell_species 'ged_bi'")
            && message.contains("cells.volumes.cells 'Vli'"),
        "{message}"
    );
    assert_eq!(
        std::fs::read_to_string(out.join(SUMMARY_FILE)).unwrap(),
        "earlier"
    );
}

#[test]
fn a_cuda_run_with_observation_is_refused_before_the_device() {
    // The observation runs on the CPU alone so far: a CUDA run of a study with regions, MRI or
    // CT is refused before a device is opened, saying so.
    let dir = dir("cuda");
    let study = observed_study(&dir, "beads", json!([]), 0);
    let e = run(&study, &dir.join("out"), DeviceChoice::Cuda, Some(1)).unwrap_err();
    assert!(
        matches!(&e, VoxelError::Cuda(m) if m.contains("voxel.regions, voxel.mri and voxel.ct")
            && m.contains("--device cpu")),
        "{e}"
    );
}
