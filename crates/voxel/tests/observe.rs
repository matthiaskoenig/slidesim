//! The observation of a voxel run on the CPU ([`voxel::observe`]): the MRI signal and the CT
//! attenuation of every voxel from its blood, its lumen and its cells, the lumen of a voxel from
//! the vessel pieces nearest it, the region curves and the images of the store.

mod common;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use contracts::{
    FieldSpec, GADOXETATE_R1_CELLS, MriAgent, MriProtocol, PERFUSION_RTOL, Phase, Precision,
    RESULT_VOXEL_CONTRACT, Shares, VoxelOptions, VoxelRegion, VoxelResultMeta, VoxelSummary,
};
use rayon::ThreadPoolBuilder;
use serde_json::{Value, json};
use vessels::Capsule;
use voxel::cells::{CellCompartment, CellModel, Cells};
use voxel::observe::signal::{MriConstants, spgr};
use voxel::observe::{ImageWeight, LumenMap, Observation};
use voxel::perfusion::{self, PerfusionSolution};
use voxel::provenance::images::StudyKeys;
use voxel::run::{DeviceChoice, RunOptions, SUMMARY_FILE, run};
use voxel::store::{OutputPlan, RESULT_STORE, Store};
use voxel::testing::field_infos;
use voxel::transport::Transport;
use voxel::{Fractions, Grid, PerfusionProblem};
use zarrs::array::Array;
use zarrs::filesystem::FilesystemStore;

use common::bile;
use common::cells::{
    BILE, POROSITY, bile_of, fields as link_fields, gadoxetate, still_bile, still_field,
    tissue_box, two_laws_model, two_links,
};
use common::observe::{HU0, K, R2S, four_regions, mri, observed_study, options};
use common::studies::scratch;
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

/// An empty directory for the test `name`.
fn dir(name: &str) -> PathBuf {
    scratch("observe", name)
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
            Cells::new(
                Arc::clone(model),
                &mut [&mut transport],
                0.0,
                1,
                Precision::Double,
                None,
            )
            .unwrap()
        });
        let observation = Observation::new(
            &problem,
            None,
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
        contracts::voxel_field(&self.field, None).unwrap().porosity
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
            let tissue = self.problem.fractions.tissue_values();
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
        let signals = now.signals().unwrap();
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
            .zip(now.curves().unwrap())
            .collect()
    }

    /// The images `plan` writes now at its output time 0, their levels read.
    fn images_of(&self, plan: &OutputPlan) -> Vec<Made> {
        let transports = self.transports();
        let now = (self.observation)
            .at(&transports, self.cells.as_ref())
            .unwrap();
        let mut images = Vec::new();
        now.images(plan, 0, &mut |image| {
            images.push(Made {
                name: image.name,
                weight: image.weight,
                first: image.first,
                levels: image.levels.wait()?,
            });
            Ok(())
        })
        .unwrap();
        images
    }

    /// Every image now, each from level 0, their levels read.
    fn images(&self) -> Vec<Made> {
        self.images_of(&every_image(&self.observation, &self.problem.grid))
    }

    /// The voxels holding a cell.
    fn with_cells(&self) -> Vec<bool> {
        let stored = self.cells.as_ref().unwrap().stored().unwrap();
        stored[0].iter().map(|y| !y.is_nan()).collect()
    }
}

/// The plan of `voxel.images` `images` for one output time, 0, over the images of
/// `observation` on `grid`.
fn image_plan(images: Value, observation: &Observation, grid: &Grid) -> OutputPlan {
    let options: VoxelOptions = serde_json::from_value(json!({ "images": images })).unwrap();
    let levels = contracts::level_dims(grid.dims).len();
    let (names, mri_level) = (observation.images(), observation.mri_level());
    OutputPlan::new(&options, &[0.0], &names, levels, mri_level).unwrap()
}

/// The plan of every image of `observation` on `grid` from level 0 at one output time, 0.
fn every_image(observation: &Observation, grid: &Grid) -> OutputPlan {
    image_plan(json!([]), observation, grid)
}

/// An image of the observation ([`voxel::observe::Image`]) with its levels read.
struct Made {
    /// Its name.
    name: String,
    /// How its coarse levels average a block.
    weight: ImageWeight,
    /// Its first level.
    first: usize,
    /// Its levels from its first on.
    levels: Vec<Vec<f32>>,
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
    // that of its group (none where no vessel piece is reached) and its share the blood's trees'
    // (B's lumen holds none of the blood); its signal the spoiled gradient echo of them. With no
    // agent anywhere it is the tissue's own.
    let mut observed = Observed::set_10("trees", 1000.0, true, options(0, true, Vec::new()));
    let (cb, cl, cc) = (0.3, 0.5, 1.2);
    observed.set(|_| cb, |_| cl, |_| cc, |_| 0.0);
    let protocol = mri(0, Some("ged"));
    let constants = MriConstants::of(&protocol);
    let r1 = [6.4, 6.4, 14.6];
    let (p, tissue) = (
        observed.porosity(),
        observed.problem.fractions.tissue_values(),
    );
    let lumen = observed.observation.lumen(Phase::Blood);
    let (signal, _) = observed.signals();
    let mut tissue_voxels = 0;
    let fractions = &observed.problem.fractions;
    assert!(!fractions.bile_lumen_samples().is_empty(), "set 10 has B");
    for (v, &t) in tissue.iter().enumerate() {
        let t = f64::from(t);
        let reached = lumen.group_of(v as u64).is_some();
        let share = lumen.share_of(v as u64);
        assert_eq!(
            share + f64::from(fractions.bile_lumen_of(v as u64)),
            1.0 - t
        );
        let shares = [p * t, share, (1.0 - p) * t];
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
    let images = observed.images();
    let names: Vec<&str> = images.iter().map(|image| image.name.as_str()).collect();
    assert_eq!(names, ["mri", "ct"]);
    let grid = observed.problem.grid;
    let out = dir("mri-mean");
    let meta = VoxelResultMeta {
        contract: RESULT_VOXEL_CONTRACT.into(),
        grid: contracts::GridMeta {
            min_um: grid.min_um,
            voxel_um: grid.voxel_um,
            dims: grid.dims,
        },
        times: vec![0.0],
        fields: vec!["mri".into(), "ct".into()],
        properties: Vec::new(),
        mri_level: Some(2),
        provenance: None,
    };
    // A plan of `ct` alone from level 1: the snapshot makes that image alone, its levels those
    // from level 1 of the whole pyramid.
    let plan = image_plan(
        json!([{"images": ["ct"], "level": 1}]),
        &observed.observation,
        &grid,
    );
    let chosen = observed.images_of(&plan);
    let [ct] = chosen.as_slice() else {
        panic!(
            "ct alone: {:?}",
            chosen.iter().map(|i| &i.name).collect::<Vec<_>>()
        );
    };
    assert_eq!((ct.name.as_str(), ct.first), ("ct", 1));
    let bits = |levels: &[Vec<f32>]| -> Vec<u32> {
        levels.iter().flatten().map(|x| x.to_bits()).collect()
    };
    assert_eq!(bits(&ct.levels), bits(&images[1].levels[1..]));
    let mut store = Store::create(&out, &grid, &meta, &[], &field_infos(&meta)).unwrap();
    for image in images {
        let name = &image.name;
        assert_eq!(image.weight, ImageWeight::Plain, "{name}");
        assert_eq!(image.first, 0, "{name}");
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
    assert!(close(all("blood"), amounts.tissue, 1e-12));
    assert!(close(all("lumen"), amounts.lumen, 1e-12));
    let cells = observed.cells.as_ref().unwrap();
    let stored = cells.stored().unwrap();
    let volume = observed.problem.grid.voxel_volume_um3();
    let ged: f64 = (stored[observed.stored("ged")].iter())
        .filter(|y| !y.is_nan())
        .map(|y| volume * y)
        .sum();
    assert!(close(all("cells"), ged, 1e-12), "{} {ged}", all("cells"));
    assert!(all("cells") < cells.amounts().unwrap().coupled[0]);
    let blood_volume: f64 = storage[..tissue_cells].iter().sum();
    let mean = curve(&curves, "region.all.ged.mean.blood");
    assert!(close(mean, amounts.tissue / blood_volume, 1e-12), "{mean}");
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
    let mut problem = tube_in(300.0, 1000.0, 9);
    let grid = problem.grid;
    let capsule = Capsule {
        a: [100.0, 450.0, 450.0],
        b: [4100.0, 450.0, 450.0],
        r: 300.0,
    };
    let fractions = Fractions::new(&grid, &[capsule], &[], true);
    problem.fractions = fractions.clone();
    let map = LumenMap::of(&problem);
    let graph = &problem.graph;
    let nodes: Vec<f64> = (0..graph.nodes.len()).map(|n| 1.0 + n as f64).collect();
    let middle: Vec<usize> = (0..grid.dims[0])
        .map(|i| {
            let piece = grid.index([i.clamp(1, 40), 4, 4]) as u64;
            (graph.nodes.iter())
                .position(|n| n.voxel == Some(piece))
                .unwrap()
        })
        .collect();
    let mut lumen_voxels = 0;
    for (v, &t) in fractions.tissue_values().iter().enumerate() {
        if t >= 1.0 {
            assert_eq!(map.group_of(v as u64), None, "{v}");
            continue;
        }
        lumen_voxels += 1;
        let [i, j, k] = grid.ijk(v);
        let group = map
            .group_of(v as u64)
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
    let beads = &observed.problem.held_tag;
    assert!(beads.iter().any(|&b| b != 0));
    for (v, &bead) in beads.iter().enumerate() {
        let bead = bead != 0;
        assert_eq!(signal[v].is_nan(), bead, "{v}");
        assert_eq!(hu[v].is_nan(), bead, "{v}");
    }
    for image in observed.images() {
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
    let flow = perfusion::solve(&problem, &ONE, Precision::Double, PERFUSION_RTOL).unwrap();
    let field = common::transport::field(0.0, true, &["A_root"], 1.0);
    let mut observed = Observed::of(problem, flow, field, false, options(0, false, Vec::new()));
    assert_eq!(observed.tissue_cells(), 0);
    observed.set(|_| 0.0, |node| 0.1 * (1 + node) as f64, |_| 0.0, |_| 0.0);
    let nodes = observed.transport.state().unwrap();
    let (signal, hu) = observed.signals();
    let protocol = mri(0, None);
    let constants = MriConstants::of(&protocol);
    let lumen = observed.observation.lumen(Phase::Blood);
    assert_eq!(lumen.unreached(), 0);
    for v in 0..observed.problem.grid.len() {
        let group = lumen.group_of(v as u64).expect("every voxel is lumen");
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
                None,
                &options(1, true, regions.clone()),
                std::slice::from_ref(&observed.field),
                observed.model.as_deref(),
            )
            .unwrap();
            let transports = observed.transports();
            let now = observation
                .at(&transports, observed.cells.as_ref())
                .unwrap();
            let (curves, signals) = (now.curves().unwrap(), now.signals().unwrap());
            let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<u64>>();
            let mut images: Vec<(String, Vec<u32>)> = Vec::new();
            let plan = every_image(&observation, &observed.problem.grid);
            now.images(&plan, 0, &mut |image| {
                let levels = image.levels.wait()?;
                let bits = levels.iter().flatten().map(|x| x.to_bits()).collect();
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
    let images = observed.images();
    for Made { name, weight, .. } in &images {
        let expected = match name.strip_prefix("cells.") {
            Some(state) => {
                let k = (model.source.state_ids.iter())
                    .position(|id| id == state)
                    .unwrap();
                match model.compartment[k] {
                    CellCompartment::Cells | CellCompartment::Bile => ImageWeight::Cells,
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
    let tissue = observed.problem.fractions.tissue_values();
    let [nx, ny, nz] = observed.problem.grid.dims;
    let images = observed.images();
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
    let tissue = observed.problem.fractions.tissue_values();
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

/// A cell model of two independent laws, `S + Sc` and `Q + Qc` ([`two_laws_model`]), `S` linked
/// to the field `S` and `Q` to `Q`, both of the blood: each field closes its own law, so each
/// has its amount in the hepatocytes per region, `region.<r>.S.amount.cells` of `Sc` and
/// `region.<r>.Q.amount.cells` of `Qc`, with their means; in `all` each the cells' amount of its
/// field ([`voxel::cells::CellAmounts::coupled`]).
#[test]
fn every_closing_field_of_the_blood_has_its_amount_in_the_cells_per_region() {
    one_thread();
    let (problem, flow, field) = set_10_flow_at("trees", 1000.0);
    let fields = ["S", "Q"].map(|id| FieldSpec {
        id: id.into(),
        ..field.clone()
    });
    let options = VoxelOptions {
        regions: four_regions(),
        ..VoxelOptions::default()
    };
    let model = Arc::new(two_laws_model("observe"));
    let mut transports: Vec<Transport> = (fields.iter())
        .map(|f| Transport::new(plan_at(&problem, &flow, f, &options, DT), 1).unwrap())
        .collect();
    let mut linked: Vec<&mut Transport> = transports.iter_mut().collect();
    let mut cells = Cells::new(
        Arc::clone(&model),
        &mut linked,
        0.0,
        1,
        Precision::Double,
        None,
    )
    .unwrap();
    // Sc at 1 + c and Qc at 3 + c' mM in each voxel's hepatocytes, `(1 - porosity) t` of it.
    let voxels = problem.grid.len();
    let (c, d) = (random_state(voxels, 41), random_state(voxels, 42));
    let tissue = problem.fractions.tissue_values();
    let mut stored = cells.stored().unwrap();
    for (j, values) in stored.iter_mut().enumerate() {
        let id = &model.source.state_ids[model.stored[j]];
        for (v, value) in values.iter_mut().enumerate() {
            if !value.is_nan() {
                let concentration = match id.as_str() {
                    "Sc" => 1.0 + c[v],
                    "Qc" => 3.0 + d[v],
                    other => panic!("a stored state {other}"),
                };
                *value = concentration * (1.0 - POROSITY) * f64::from(tissue[v]);
            }
        }
    }
    cells.set_stored(&stored).unwrap();
    let observation = Observation::new(&problem, None, &options, &fields, Some(&model)).unwrap();
    let names = observation.names();
    let now = (observation.at(&[&transports[0], &transports[1]], Some(&cells))).unwrap();
    let curves: Vec<(String, f64)> = names.into_iter().zip(now.curves().unwrap()).collect();
    let amounts = cells.amounts().unwrap();
    assert_eq!(amounts.coupled.len(), 2, "two closing links");
    for (i, id) in ["S", "Q"].iter().enumerate() {
        for r in ["all", "q00", "q10", "q01", "core"] {
            for what in ["amount", "mean"] {
                let name = format!("region.{r}.{id}.{what}.cells");
                assert!(curves.iter().any(|(n, _)| *n == name), "no {name}");
            }
        }
        let all = curve(&curves, &format!("region.all.{id}.amount.cells"));
        let mean = curve(&curves, &format!("region.all.{id}.mean.cells"));
        eprintln!(
            "{id}: the cells' amount {all:.6e} mM um^3 (theirs {:.6e}), mean {mean:.4} mM",
            amounts.coupled[i]
        );
        assert!(close(all, amounts.coupled[i], 1e-12), "{id}");
        let (least, most) = if i == 0 { (1.0, 2.0) } else { (3.0, 4.0) };
        assert!(least < mean && mean < most, "{id}: {mean}");
    }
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
    let summary = run(
        &study,
        &out,
        &RunOptions::new(DeviceChoice::Cpu, Some(THREADS)),
    )
    .unwrap();
    let storage = Arc::new(FilesystemStore::new(out.join(RESULT_STORE)).unwrap());
    let root = zarrs::group::Group::open(storage, "/").unwrap();
    let meta: VoxelResultMeta =
        serde_json::from_value(root.attributes()["voxstrata"].clone()).unwrap();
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
    assert!(observation.lumen.blood.reached > 0);
    assert_eq!(observation.lumen.bile, None, "no field of the bile phase");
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
fn a_cells_image_the_cells_do_not_store_is_refused_before_the_outputs() {
    // `voxel.images` names a state of no species of the model: the run refuses the entry as the
    // model loads, and the outputs of an earlier run stay.
    let dir = dir("cells-image");
    let study = observed_study(&dir, "beads", json!([]), 0);
    let mut doc: Value = serde_json::from_str(&std::fs::read_to_string(&study).unwrap()).unwrap();
    doc["voxel"]["images"] = json!([{"images": ["cells.ged", "cells.nope"]}]);
    std::fs::write(&study, doc.to_string()).unwrap();
    let out = dir.join("out");
    std::fs::create_dir_all(&out).unwrap();
    std::fs::write(out.join(SUMMARY_FILE), "earlier").unwrap();
    let e = run(&study, &out, &RunOptions::new(DeviceChoice::Cpu, Some(1))).unwrap_err();
    let message = e.to_string();
    assert!(
        message.contains("voxel.images[0].images: 'cells.nope' is no image of the run")
            && message.contains("cells.ged"),
        "{message}"
    );
    assert_eq!(
        std::fs::read_to_string(out.join(SUMMARY_FILE)).unwrap(),
        "earlier"
    );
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
    let e = run(&study, &out, &RunOptions::new(DeviceChoice::Cpu, Some(1))).unwrap_err();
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

/// The MRI protocol at [`common::observe::FIELD_T`] and level 0 with the agents of the blood's
/// field `ged` (its cell species `cell_species`) and of the bile's field `ged_bile`, each of the
/// default r1 and r2* (r1 in the bile and in B's lumen the blood table's at the field strength,
/// r2* 0).
fn bile_mri(cell_species: Option<&str>) -> MriProtocol {
    let agent = |field: &str, cell_species: Option<&str>| MriAgent {
        field: field.into(),
        cell_species: cell_species.map(String::from),
        r1: Shares::default(),
        r2s: Shares::default(),
    };
    MriProtocol {
        level: 0,
        field_t: Some(common::observe::FIELD_T),
        agents: vec![agent("ged", cell_species), agent("ged_bile", None)],
        ..MriProtocol::default()
    }
}

/// The blood's field `ged` and the bile's field `ged_bile`, their transports, the cells of the
/// variant of the bile phase linked to both where the study has cells, and the observation of
/// the blood's problem `problem` and the bile's `bile`.
struct WithBile {
    problem: PerfusionProblem,
    bile: PerfusionProblem,
    transports: [Transport; 2],
    model: Option<Arc<CellModel>>,
    cells: Option<Cells>,
    observation: Observation,
}

impl WithBile {
    /// The tissue box ([`tissue_box`]) of every inner voxel at the tissue fraction 0.875 with the
    /// bile phase of the share [`BILE`] ([`bile_of`]): `ged` and `ged_bile` at `blood` and
    /// `bile` mM, neither flowing nor diffusing, the cells where `cells`, on one thread.
    fn tissue_box(blood: f64, bile: f64, cells: bool, options: VoxelOptions) -> WithBile {
        let (problem, flow) = tissue_box(|_| 0.875);
        let bile_problem = bile_of(&problem);
        let fields = [still_field(blood), still_bile(bile)];
        WithBile::of(
            problem,
            bile_problem,
            [&flow, &flow],
            fields,
            cells,
            options,
        )
    }

    /// Set 10 trees at 1000 um with the bile phase of the tests ([`bile::set_10_phases`]), both
    /// phases perfused in double on one thread: `ged` (0.5 mM at A's and P's roots) and
    /// `ged_bile` at 0 mM, the cells where `cells`.
    fn set_10(cells: bool, options: VoxelOptions) -> WithBile {
        let (_, _, of_bile, _) = bile::set_10_bile(1000.0);
        let phases = bile::set_10_phases(1000.0, of_bile.secretion_per_s);
        let double = Precision::Double;
        let blood_flow = bile::solve("blood", &phases.blood, &ONE, double);
        let bile_flow = bile::solve("bile", &phases.bile, &ONE, double);
        let fields = [
            common::transport::field(0.0, true, &["A_root", "P_root"], 0.5),
            bile::bile_field(0.0),
        ];
        WithBile::of(
            phases.blood,
            phases.bile,
            [&blood_flow, &bile_flow],
            fields,
            cells,
            options,
        )
    }

    /// The problems `problem` and `bile` with their perfusions `flows` and `fields`.
    fn of(
        problem: PerfusionProblem,
        bile: PerfusionProblem,
        flows: [&PerfusionSolution; 2],
        fields: [FieldSpec; 2],
        cells: bool,
        options: VoxelOptions,
    ) -> WithBile {
        let mut transports = [
            Transport::new(plan_at(&problem, flows[0], &fields[0], &options, DT), 1).unwrap(),
            Transport::new(plan_at(&bile, flows[1], &fields[1], &options, DT), 1).unwrap(),
        ];
        let model = cells.then(|| {
            let (spec, dir) = two_links();
            Arc::new(CellModel::load(&spec, &link_fields(), &dir).unwrap())
        });
        let cells = (model.as_ref()).map(|model| {
            let [blood, bile] = &mut transports;
            Cells::new(
                Arc::clone(model),
                &mut [blood, bile],
                BILE,
                1,
                Precision::Double,
                None,
            )
            .unwrap()
        });
        let observation =
            Observation::new(&problem, Some(&bile), &options, &fields, model.as_deref()).unwrap();
        WithBile {
            problem,
            bile,
            transports,
            model,
            cells,
            observation,
        }
    }

    /// The transports of the observation, in the order of the fields.
    fn transports(&self) -> [&Transport; 2] {
        [&self.transports[0], &self.transports[1]]
    }

    /// The MRI signal and, where the study has CT, the CT attenuation of each voxel.
    fn signals(&self) -> (Vec<f64>, Option<Vec<f64>>) {
        let transports = self.transports();
        let now = (self.observation)
            .at(&transports, self.cells.as_ref())
            .unwrap();
        let signals = now.signals().unwrap();
        (signals.mri.unwrap(), signals.ct)
    }

    /// The region curves now, by their names.
    fn curves(&self) -> Vec<(String, f64)> {
        let transports = self.transports();
        let now = (self.observation)
            .at(&transports, self.cells.as_ref())
            .unwrap();
        (self.observation.names().into_iter())
            .zip(now.curves().unwrap())
            .collect()
    }

    /// Sets the state of the field `f` (0 the blood's, 1 the bile's): its tissue cells to
    /// `tissue(cell)`, its nodes to `nodes(node)`.
    fn set(&mut self, f: usize, tissue: impl Fn(usize) -> f64, nodes: impl Fn(usize) -> f64) {
        let transport = &mut self.transports[f];
        let tissue_cells = transport.plan().unwrap().tissue_cells();
        let state: Vec<f64> = (0..transport.cells())
            .map(|c| {
                if c < tissue_cells {
                    tissue(c)
                } else {
                    nodes(c - tissue_cells)
                }
            })
            .collect();
        transport.set_state(&state).unwrap();
    }
}

#[test]
fn the_mri_counts_the_agent_in_bile_with_its_share() {
    one_thread();
    // Every inner voxel of the box holds tissue 0.875 (phi 0.15, beta 0.005), 2 mM of the agent in
    // its bile and none in its blood, its lumen (the beads have none) or its cells: its R1 is
    // the tissue's own and r1_bile beta t 2 (r1_bile gadoxetate's measured in bile, 5.6 at 3 T),
    // its R2* the tissue's own (r2*_bile 0), each the CPU's sum in the agents' order, and its
    // signal the spoiled gradient echo of them, bit for bit. A bead voxel has no signal.
    let protocol = bile_mri(None);
    assert_eq!(protocol.bile_r1(), Some(5.6));
    assert_bile_signal(protocol, 5.6);
}

#[test]
fn a_studys_own_r1_in_bile_wins_over_the_default() {
    one_thread();
    // The bile field's agent gives r1.bile 4.5: the voxels' R1 takes it, not the default 5.6.
    let mut protocol = bile_mri(None);
    protocol.agents[1].r1.bile = Some(4.5);
    assert_bile_signal(protocol, 4.5);
}

/// The signals of the box of tissue 0.9 with 2 mM of the agent in its bile alone, under
/// `protocol`, are the spoiled gradient echo of r1 `r1_bile` in the bile, bit for bit.
fn assert_bile_signal(protocol: MriProtocol, r1_bile: f64) {
    let options = VoxelOptions {
        precision: Precision::Double,
        mri: Some(protocol.clone()),
        ..VoxelOptions::default()
    };
    let with_bile = WithBile::tissue_box(0.0, 2.0, false, options);
    let c = MriConstants::of(&protocol);
    let (signal, _) = with_bile.signals();
    let tissue = &with_bile.problem.fractions.tissue_values();
    let beads = &with_bile.problem.held_tag;
    let mut inner = 0;
    for v in 0..signal.len() {
        if beads[v] != 0 {
            assert!(signal[v].is_nan(), "{v}");
            continue;
        }
        let t = f64::from(tissue[v]);
        assert_eq!(t, 0.875, "{v}");
        let r1 = c.r1_0 + r1_bile * (BILE * t) * 2.0;
        let expected = spgr(&c, r1, c.r2s_0);
        assert_eq!(signal[v].to_bits(), expected.to_bits(), "{v}");
        // The agent in the bile brightens the voxel.
        assert!(signal[v] > spgr(&c, c.r1_0, c.r2s_0), "{v}");
        inner += 1;
    }
    assert_eq!(inner, 64);
}

#[test]
fn the_hepatocytes_share_shrinks_by_the_bile() {
    one_thread();
    // With the bile phase the hepatocytes hold (1 - phi - beta) t of a voxel: the cells of the
    // variant linked to the blood and the bile, 1.5 mM of `ged` in them, nothing elsewhere. The
    // region's mean in the cells is the amount over (1 - phi - beta) t V, not over (1 - phi) t
    // V; the MRI's cells' term r1_cells (1 - phi - beta) t times the concentration in them, the
    // CPU's bits.
    let protocol = bile_mri(Some("ged"));
    let options = VoxelOptions {
        precision: Precision::Double,
        mri: Some(protocol.clone()),
        ..VoxelOptions::default()
    };
    let mut with_bile = WithBile::tissue_box(0.0, 0.0, true, options);
    let model = with_bile.model.clone().unwrap();
    let ged = (model.stored.iter())
        .position(|&k| model.source.state_ids[k] == "ged")
        .unwrap();
    let tissue = with_bile.problem.fractions.tissue_values();
    let share = |v: usize| (1.0 - POROSITY - BILE) * f64::from(tissue[v]);
    let cells = with_bile.cells.as_mut().unwrap();
    let mut stored = cells.stored().unwrap();
    for (j, values) in stored.iter_mut().enumerate() {
        for (v, value) in values.iter_mut().enumerate() {
            if !value.is_nan() {
                *value = if j == ged { 1.5 * share(v) } else { 0.0 };
            }
        }
    }
    cells.set_stored(&stored).unwrap();
    let curves = with_bile.curves();
    let volume = with_bile.problem.grid.voxel_volume_um3();
    let (mut amount, mut held, mut without_bile) = (0.0, 0.0, 0.0);
    for (v, y) in stored[ged].iter().enumerate() {
        if !y.is_nan() {
            amount += y * volume;
            held += share(v) * volume;
            without_bile += (1.0 - POROSITY) * f64::from(tissue[v]) * volume;
        }
    }
    let got = curve(&curves, "region.all.ged.amount.cells");
    assert!(close(got, amount, 1e-12), "{got} {amount}");
    let mean = curve(&curves, "region.all.ged.mean.cells");
    assert!(
        close(mean, amount / held, 1e-12),
        "{mean} {}",
        amount / held
    );
    assert!(close(mean, 1.5, 1e-12), "{mean}");
    assert!(!close(mean, amount / without_bile, 1e-3), "{mean}");
    let c = MriConstants::of(&protocol);
    let (signal, _) = with_bile.signals();
    let mut checked = 0;
    for (v, y) in stored[ged].iter().enumerate() {
        if y.is_nan() {
            continue;
        }
        let s = share(v);
        let r1 = c.r1_0 + GADOXETATE_R1_CELLS * s * (y / s);
        assert_eq!(signal[v].to_bits(), spgr(&c, r1, c.r2s_0).to_bits(), "{v}");
        checked += 1;
    }
    assert_eq!(checked, 64);
}

#[test]
fn the_lumen_of_b_is_the_bile_phases_at_the_biles_concentration() {
    one_thread();
    // Set 10 trees with the bile phase: B's lumen is the bile's lumen map's and the rest of a
    // voxel's lumen the blood's, the two shares together its lumen `1 - t`. With 3 mM in B's
    // pieces and nothing elsewhere, a voxel's R1 is the tissue's own and r1 (the bile's default,
    // B's lumen taking it) times its share of B's lumen times its bile group's concentration:
    // the blood's lumen holds none of it.
    let protocol = bile_mri(None);
    let options = VoxelOptions {
        precision: Precision::Double,
        mri: Some(protocol.clone()),
        ..VoxelOptions::default()
    };
    let mut with_bile = WithBile::set_10(false, options);
    with_bile.set(0, |_| 0.0, |_| 0.0);
    with_bile.set(1, |_| 0.0, |_| 3.0);
    let (blood, of_bile) = (
        with_bile.observation.lumen(Phase::Blood),
        with_bile.observation.lumen(Phase::Bile),
    );
    assert_eq!(blood, &LumenMap::of(&with_bile.problem));
    assert_eq!(of_bile, &LumenMap::of(&with_bile.bile));
    assert!(!of_bile.lumen_voxels().is_empty());
    assert_eq!(of_bile.unreached(), 0);
    let tissue = &with_bile.problem.fractions.tissue_values();
    let (mut with_b, mut both) = (0, 0);
    for (v, &t) in tissue.iter().enumerate() {
        let (a, b) = (blood.share_of(v as u64), of_bile.share_of(v as u64));
        assert_eq!(a + b, 1.0 - f64::from(t), "{v}");
        with_b += usize::from(b > 0.0);
        both += usize::from(a > 0.0 && b > 0.0);
    }
    eprintln!("{with_b} voxels with B's lumen, {both} with the blood's too");
    assert!(with_b > 100, "{with_b}");
    let c = MriConstants::of(&protocol);
    let r1 = protocol.bile_r1().unwrap();
    assert_eq!(r1, 5.6);
    let nodes = vec![3.0; with_bile.bile.graph.nodes.len()];
    let (signal, _) = with_bile.signals();
    for (v, &s) in signal.iter().enumerate() {
        let in_b = of_bile.group_of(v as u64).map_or(0.0, |g| {
            let c = of_bile.concentration(g, &nodes);
            assert!(close(c, 3.0, 1e-15), "{v}: {c}");
            c
        });
        let expected = spgr(&c, c.r1_0 + r1 * of_bile.share_of(v as u64) * in_b, c.r2s_0);
        assert!(close(s, expected, 1e-15), "{v}: {s} {expected}");
    }
}

#[test]
fn a_bile_field_has_region_curves_and_images() {
    // Set 10 trees at 1000 um with the bile phase over 20 s, the bile's field at 1 mM at the
    // start, regions and MRI of both fields: the store has the bile field's images, its level 1
    // the mean of its blocks weighted by their bile volume `beta t`; the totals the bile
    // field's region curves in its bile and B's lumen, `all`'s the field's own amounts.
    let dir = dir("bile-run");
    let study = bile::bile_study(&dir, 1000.0, 1.0, &[0.0, 10.0, 20.0], |study| {
        study["voxel"] = json!({
            "precision": "double",
            "curve_dt": 5.0,
            "regions": [{"id": "left", "min_um": [0, 0, 0], "max_um": [50000, 100000, 20000]}],
            "mri": serde_json::to_value(bile_mri(None)).unwrap(),
        });
    });
    let out = dir.join("out");
    let summary = run(
        &study,
        &out,
        &RunOptions::new(DeviceChoice::Cpu, Some(THREADS)),
    )
    .unwrap();
    let names: Vec<String> = ["amount", "mean"]
        .iter()
        .flat_map(|what| ["bile", "lumen"].map(|c| format!("region.left.ged_bile.{what}.{c}")))
        .collect();
    for name in &names {
        let values = total(&out, name);
        assert_eq!(values.len(), 5, "{name}");
        assert!(values.iter().all(|x| x.is_finite()), "{name}: {values:?}");
    }
    for what in ["bile", "lumen"] {
        let all = total(&out, &format!("region.all.ged_bile.amount.{what}"));
        let field = total(&out, &format!("ged_bile.amount.{what}"));
        assert!(field[0] > 0.0, "{what}");
        for (a, f) in all.iter().zip(&field) {
            assert!(close(*a, *f, 1e-12), "{what}: {a} {f}");
        }
    }
    let mri = total(&out, "region.left.mri");
    assert!(mri.iter().all(|s| s.is_finite()), "{mri:?}");
    let observation = summary.observation.as_ref().expect("an observation");
    assert_eq!(observation.regions, ["all", "left"]);
    // Each phase's lumen map counts its own voxels: the bile's those of B's lumen.
    let bile = observation.lumen.bile.expect("the bile's lumen map");
    assert!(bile.reached > 0, "{bile:?}");
    assert!(
        observation.lumen.blood.reached > bile.reached,
        "{:?}",
        observation.lumen
    );
    // The bile field's image at the last output: level 1 its blocks' means by `beta t`.
    let (fine, shape) = level_at(&out, "ged_bile", 0, 2);
    let (coarse, _) = level_at(&out, "ged_bile", 1, 2);
    let [nz, ny, nx] = [shape[1], shape[2], shape[3]].map(|n| n as usize);
    let grid = Grid::new([[0.0; 3], [100_000.0, 100_000.0, 20_000.0]], 1000.0).unwrap();
    assert_eq!(grid.dims, [nx, ny, nz]);
    let (_, _, of_bile, _) = bile::set_10_bile(1000.0);
    let phases = bile::set_10_phases(1000.0, of_bile.secretion_per_s);
    let tissue = &phases.bile.fractions.tissue_values();
    let [cx, cy] = [nx.div_ceil(2), ny.div_ceil(2)];
    let mut checked = 0;
    for k in 0..nz.div_ceil(2) {
        for j in 0..cy {
            for i in 0..cx {
                let (mut sum, mut weights) = (0.0, 0.0);
                for kk in 2 * k..(2 * k + 2).min(nz) {
                    for jj in 2 * j..(2 * j + 2).min(ny) {
                        for ii in 2 * i..(2 * i + 2).min(nx) {
                            let v = ii + nx * (jj + ny * kk);
                            if fine[v].is_nan() {
                                continue;
                            }
                            let w = f64::from((BILE * f64::from(tissue[v])) as f32);
                            sum += w * f64::from(fine[v]);
                            weights += w;
                        }
                    }
                }
                let got = f64::from(coarse[i + cx * (j + cy * k)]);
                if weights == 0.0 {
                    assert!(got.is_nan(), "[{i}, {j}, {k}]: {got}");
                    continue;
                }
                assert!(close(got, sum / weights, 1e-6), "[{i}, {j}, {k}]");
                checked += 1;
            }
        }
    }
    assert!(checked > 1000, "{checked}");
}

#[test]
fn a_study_without_mri_has_no_mri_description() {
    // Set 10 with beads at 1000 um, cells and CT but no MRI: the observation has no MRI
    // description, its CT's names the agent's concentration in the blood and in the cells (the
    // beads have no lumen) with the study's attenuations; with MRI it has one. A run of the study
    // over 1 s writes no image `mri`, its `ct` described.
    one_thread();
    let without = VoxelOptions {
        mri: None,
        ..options(0, true, Vec::new())
    };
    let observed = Observed::set_10("beads", 1000.0, true, without.clone());
    assert_eq!(observed.observation.mri_info(&StudyKeys::default()), None);
    assert!(observed.observation.mri_agents().is_empty());
    let ct = observed
        .observation
        .ct_info()
        .expect("the CT's description");
    let inputs: Vec<(&str, Option<&str>)> = (ct.derivation.inputs.iter())
        .map(|i| (i.name.as_str(), i.compartment.as_deref()))
        .collect();
    assert_eq!(
        inputs,
        [("ged", Some("blood")), ("cells.ged", Some("cells"))]
    );
    let k: Vec<(&str, f64)> = (ct.derivation.parameters.iter())
        .map(|p| (p.name.as_str(), p.value))
        .collect();
    assert_eq!(
        k,
        [
            ("hu0", HU0),
            ("k of ged in blood", K[0]),
            ("k of ged in cells", K[2])
        ]
    );
    let with = Observed::set_10("beads", 1000.0, true, options(0, true, Vec::new()));
    let mri = with
        .observation
        .mri_info(&StudyKeys::default())
        .expect("the MRI's description");
    // At level 0, the voxel grid, as the contract has it: no level.
    assert_eq!(mri.derivation.level, None);

    let dir = dir("without-mri");
    let study = common::studies::shipped_study(&dir, "beads", 1000.0, |study| {
        study["cells"] = common::cells::cells_section();
        study["time"]["end"] = Value::from(1.0);
        study["time"]["outputs"] = json!([0.0, 1.0]);
        let mut voxel = serde_json::to_value(&without).unwrap();
        voxel["precision"] = Value::from("double");
        study["voxel"] = voxel;
    });
    let out = dir.join("out");
    run(
        &study,
        &out,
        &RunOptions::new(DeviceChoice::Cpu, Some(THREADS)),
    )
    .unwrap();
    let store = out.join(RESULT_STORE);
    let root: Value =
        serde_json::from_str(&std::fs::read_to_string(store.join("zarr.json")).unwrap()).unwrap();
    let fields = &root["attributes"]["voxstrata"]["fields"];
    assert_eq!(fields[0], "ged", "{fields}");
    assert_eq!(fields.as_array().unwrap().last().unwrap(), "ct", "{fields}");
    assert!(
        !fields.as_array().unwrap().contains(&json!("mri")),
        "{fields}"
    );
    assert!(!store.join("fields/mri").exists());
    let ct: Value =
        serde_json::from_str(&std::fs::read_to_string(store.join("fields/ct/zarr.json")).unwrap())
            .unwrap();
    assert_eq!(ct["attributes"]["voxstrata"]["long_name"], "CT attenuation");
}
