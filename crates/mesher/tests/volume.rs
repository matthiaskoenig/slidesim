//! Tests of the volume mesher: a domain given by a level set in a box to a tagged tetrahedral
//! mesh (Kuhn box, mmg3d, mmg3dls), its face tags at the walls and at the creases, its quality
//! and its determinism.

mod common;

use std::f64::consts::PI;
use std::time::Instant;

use common::{dist3, prism_mesh, prism_spec, slab_spec, spec3};
use contracts::LobuleSpec;
use mesher::{
    LevelSet, Lobules, Lobules3d, MeshTag, MesherError, Surface, TetMesh, TetQuality, VolumeDomain,
    generate_volume,
};

type P3 = [f64; 3];

fn sub(a: P3, b: P3) -> P3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross(a: P3, b: P3) -> P3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot(a: P3, b: P3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn tag(name: &str, dim: u8) -> MeshTag {
    MeshTag {
        name: name.to_string(),
        value: 1,
        dim,
    }
}

/// The index of the tag `name` of `mesh`.
fn tag_index(mesh: &TetMesh, name: &str) -> u16 {
    mesh.tags.iter().position(|t| t.name == name).unwrap() as u16
}

/// The signed volume of tetrahedron `t` of `mesh`.
fn volume(mesh: &TetMesh, t: [u32; 4]) -> f64 {
    let p = t.map(|v| mesh.vertices[v as usize]);
    dot(sub(p[1], p[0]), cross(sub(p[2], p[0]), sub(p[3], p[0]))) / 6.0
}

fn total_volume(mesh: &TetMesh) -> f64 {
    mesh.tetrahedra.iter().map(|&t| volume(mesh, t)).sum()
}

fn face_points(mesh: &TetMesh, f: [u32; 3]) -> [P3; 3] {
    f.map(|v| mesh.vertices[v as usize])
}

/// The faces of one tetrahedron of `mesh`, ascending, sorted.
fn boundary_faces(mesh: &TetMesh) -> Vec<[u32; 3]> {
    let mut faces: Vec<[u32; 3]> = Vec::new();
    for t in &mesh.tetrahedra {
        for skip in 0..4 {
            let mut f: Vec<u32> = (0..4).filter(|&i| i != skip).map(|i| t[i]).collect();
            f.sort_unstable();
            faces.push([f[0], f[1], f[2]]);
        }
    }
    faces.sort_unstable();
    let mut boundary = Vec::new();
    let mut i = 0;
    while i < faces.len() {
        let j = (i..faces.len())
            .find(|&j| faces[j] != faces[i])
            .unwrap_or(faces.len());
        if j - i == 1 {
            boundary.push(faces[i]);
        }
        i = j;
    }
    boundary
}

/// The faces of the tag `name`.
fn faces_of<'m>(mesh: &'m TetMesh, name: &str) -> impl Iterator<Item = [u32; 3]> + 'm {
    let t = tag_index(mesh, name);
    (mesh.faces.iter().zip(&mesh.face_tags))
        .filter(move |(_, tag)| **tag == t)
        .map(|(f, _)| *f)
}

/// FNV-1a over the mesh: coordinates (bits), tetrahedra, faces, tags (as `FIXTURE_HASH` of
/// `tests/mesher.rs`).
fn hash(mesh: &TetMesh) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    let mut eat = |x: u64| {
        for b in x.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x100000001b3);
        }
    };
    for v in &mesh.vertices {
        v.iter().for_each(|c| eat(c.to_bits()));
    }
    for (t, &a) in mesh.tetrahedra.iter().zip(&mesh.tetrahedron_tags) {
        t.iter().for_each(|&v| eat(v.into()));
        eat(a.into());
    }
    for (f, &a) in mesh.faces.iter().zip(&mesh.face_tags) {
        f.iter().for_each(|&v| eat(v.into()));
        eat(a.into());
    }
    for t in &mesh.tags {
        t.name.bytes().for_each(|b| eat(b.into()));
        eat(t.value as u64);
        eat(t.dim.into());
    }
    h
}

/// The distance of `x` from the axis `x = y = 100`.
fn radius(x: P3) -> f64 {
    (x[0] - 100.0).hypot(x[1] - 100.0)
}

/// The height of the cylinder domain.
const CYLINDER_HEIGHT: f64 = 10.0;

/// The tissue between a tube of radius 30 um around the axis `x = y = 100` and the coaxial
/// cylinder of radius 90 um, in the box `[0, 200]^2 x [0, 10]`: the size 5 um up to 10 um from
/// the tube, linear to 20 um at 200 um; the level sets the outer cylinder, then the tube (its
/// surface left out unless `tube`), and the planes as the surfaces of the box.
fn cylinder(tube: bool) -> VolumeDomain<'static> {
    let height = CYLINDER_HEIGHT;
    let tubes = if tube {
        vec![Surface {
            tag: 1,
            distance: Box::new(|x| radius(x) - 30.0),
            tol: 25.0 / 120.0,
        }]
    } else {
        Vec::new()
    };
    VolumeDomain {
        tags: vec![tag("tissue", 3), tag("tube", 2), tag("outer", 2)],
        volume_tag: 0,
        bounds: [[0.0, 0.0, 0.0], [200.0, 200.0, height]],
        level_sets: vec![
            LevelSet {
                value: Box::new(|x| 90.0 - radius(x)),
                surfaces: vec![Surface {
                    tag: 2,
                    distance: Box::new(|x| 90.0 - radius(x)),
                    tol: 20.0 * 20.0 / 360.0,
                }],
            },
            LevelSet {
                value: Box::new(|x| radius(x) - 30.0),
                surfaces: tubes,
            },
        ],
        size: Box::new(|x| {
            let d = (radius(x) - 30.0).max(0.0);
            if d <= 10.0 {
                5.0
            } else {
                5.0 + 15.0 * ((d - 10.0) / 190.0).min(1.0)
            }
        }),
        surfaces: vec![
            Surface {
                tag: 2,
                distance: Box::new(|x| x[2]),
                tol: 1e-6,
            },
            Surface {
                tag: 2,
                distance: Box::new(move |x| x[2] - height),
                tol: 1e-6,
            },
        ],
        background_um: 20.0,
        hausdorff_um: 25.0 / 240.0,
    }
}

/// The mesh of `spec`, and its domain's checks: every boundary face tagged, once.
fn mesh_of(spec: &LobuleSpec) -> Result<(TetMesh, TetQuality), MesherError> {
    let lobules = Lobules3d::new(spec)?;
    let (mesh, quality) = generate_volume(&lobules.domain(spec))?;
    let mut faces = mesh.faces.clone();
    faces.sort_unstable();
    assert_eq!(faces, boundary_faces(&mesh));
    Ok((mesh, quality))
}

#[test]
fn straight_tube_walls_are_the_cylinder() {
    let (mesh, quality) = generate_volume(&cylinder(true)).unwrap();
    let tube: Vec<[u32; 3]> = faces_of(&mesh, "tube").collect();
    let mut on_tube: Vec<u32> = tube.iter().flatten().copied().collect();
    on_tube.sort_unstable();
    on_tube.dedup();
    for &v in &on_tube {
        let x = mesh.vertices[v as usize];
        assert!(
            (radius(x) - 30.0).abs() <= 25.0 / 120.0,
            "tube vertex {x:?} at radius {}",
            radius(x)
        );
    }
    // The tube faces cover the cylinder: no gap of 5 um without a vertex of them.
    for k in 0..360 {
        let angle = (k as f64).to_radians();
        for j in 0..=20 {
            let p = [
                100.0 + 30.0 * angle.cos(),
                100.0 + 30.0 * angle.sin(),
                CYLINDER_HEIGHT * j as f64 / 20.0,
            ];
            let nearest = (on_tube.iter())
                .map(|&v| dist3(mesh.vertices[v as usize], p))
                .fold(f64::INFINITY, f64::min);
            assert!(
                nearest <= 5.0,
                "{p:?}: the nearest tube vertex {nearest} um away"
            );
        }
    }
    let exact = PI * (90f64.powi(2) - 30f64.powi(2)) * CYLINDER_HEIGHT;
    let v = total_volume(&mesh);
    assert!(((v - exact) / exact).abs() <= 5e-3, "volume {v} vs {exact}");
    assert!(faces_of(&mesh, "tube").count() > 0 && faces_of(&mesh, "outer").count() > 0);
    assert!(!mesh.tetrahedra.is_empty());
    assert_eq!(mesh.faces.len(), boundary_faces(&mesh).len());
    assert_eq!(quality.components, 1);
    assert!(quality.min_dihedral_deg > 0.0, "{quality:?}");
    eprintln!("{quality:?}");
}

#[test]
fn untagged_face_is_an_error() {
    let e = generate_volume(&cylinder(false)).unwrap_err();
    let MesherError::UntaggedFace { at } = e else {
        panic!("{e:?}")
    };
    assert!((radius(at) - 30.0).abs() <= 1.0, "{at:?}");
    assert!(
        e.to_string()
            .ends_with("um lies on no surface within its tolerance"),
        "{e}"
    );
    // A lobule without the surface of its central vein: its wall faces lie on no other surface.
    let spec = prism_spec();
    let lobules = Lobules3d::new(&spec).unwrap();
    let mut domain = lobules.domain(&spec);
    domain.level_sets[1].surfaces.remove(0);
    let e = generate_volume(&domain).unwrap_err();
    let MesherError::UntaggedFace { at } = e else {
        panic!("{e:?}")
    };
    assert!((at[0].hypot(at[1]) - 15.0).abs() <= 1.0, "{at:?}");
}

#[test]
fn straight_lobule_is_a_prism() {
    let spec = prism_spec();
    let mesh = prism_mesh();
    let (radius, rc, rk) = (100.0f64, 15.0f64, 12.0f64);
    let height = spec.axial.as_ref().unwrap().height_um;
    let exact =
        height * (1.5 * 3f64.sqrt() * radius.powi(2) - PI * rc.powi(2) - 2.0 * PI * rk.powi(2));
    let v = total_volume(&mesh);
    assert!(((v - exact) / exact).abs() <= 1e-2, "volume {v} vs {exact}");
    assert_eq!(
        mesh.tags,
        vec![
            tag("area", 3),
            tag("centre", 2),
            tag("corner", 2),
            tag("outer", 2)
        ]
    );
    assert!(mesh.tetrahedron_tags.iter().all(|&t| t == 0) && !mesh.tetrahedra.is_empty());
    for name in ["centre", "corner", "outer"] {
        assert!(faces_of(&mesh, name).count() > 0, "{name}");
    }
    assert_eq!(mesh.faces.len(), boundary_faces(&mesh).len());
    let quality = mesh.quality(None).unwrap();
    assert_eq!(quality.components, 1);
    // Every vertex of the central wall within tol = h_w^2 / (4 r) of the straight axis, h_w =
    // min(wall_um, 2 pi r / 12).
    let h_w = spec.size.wall_um.min(2.0 * PI * rc / 12.0);
    let tol = h_w * h_w / (4.0 * rc);
    for f in faces_of(&mesh, "centre") {
        for x in face_points(&mesh, f) {
            assert!((x[0].hypot(x[1]) - rc).abs() <= tol, "{x:?}");
        }
    }
}

#[test]
fn mesh_is_deterministic() {
    // Axes tilted by the jitter: up to 10 um over a height of 10 um.
    let mut spec = slab_spec(0.05, 1);
    spec.axial.as_mut().unwrap().height_um = 10.0;
    let (a, quality) = mesh_of(&spec).unwrap();
    let (b, _) = mesh_of(&spec).unwrap();
    let bits =
        |m: &TetMesh| -> Vec<u64> { m.vertices.iter().flatten().map(|c| c.to_bits()).collect() };
    assert_eq!(bits(&a), bits(&b));
    assert_eq!(a, b);
    assert_eq!(quality.components, 1);
    assert!(quality.wall_deviation.unwrap() <= 1.0, "{quality:?}");
    eprintln!("{quality:?}");
    #[cfg(not(target_arch = "wasm32"))]
    {
        let h = hash(&prism_mesh());
        assert_eq!(h, FIXTURE_HASH_3D, "{h:#018x}");
    }
}

/// The hash of [`prism_mesh`] (x86_64 Linux, the native PETSc builds and their Mmg).
#[cfg(not(target_arch = "wasm32"))]
const FIXTURE_HASH_3D: u64 = 0x19fa3ef115ebb965;

#[test]
fn quality_counts_fit_the_mesh() {
    let spec = prism_spec();
    let lobules = Lobules3d::new(&spec).unwrap();
    let domain = lobules.domain(&spec);
    let (mesh, quality) = generate_volume(&domain).unwrap();
    assert_eq!(quality.tetrahedra, mesh.tetrahedra.len());
    assert_eq!(quality.vertices, mesh.vertices.len());
    assert!(
        0.0 < quality.min_dihedral_deg
            && quality.min_dihedral_deg <= quality.max_dihedral_deg
            && quality.max_dihedral_deg < 180.0,
        "{quality:?}"
    );
    assert!((0.0..=1.0).contains(&quality.dihedral_15_share));
    assert!(quality.edge_ratio.is_some() && quality.wall_deviation.is_some());
    let without = mesh.quality(None).unwrap();
    assert_eq!((without.edge_ratio, without.wall_deviation), (None, None));
    assert_eq!(without.min_dihedral_deg, quality.min_dihedral_deg);
    eprintln!("{quality:?}");
}

/// Prints the quality of a heavy mesh, its time, and whether it meets the goal of the dihedral
/// angles (every one at least 5 degrees, 99.9 % at least 15): a miss is reported, not asserted.
fn report(name: &str, quality: &TetQuality, seconds: f64) {
    let goal = quality.min_dihedral_deg >= 5.0 && quality.dihedral_15_share >= 0.999;
    eprintln!("{name}: {quality:?}");
    eprintln!(
        "{name}: {seconds:.1} s; goal (min 5 deg, 99.9 % at 15 deg): {}",
        if goal { "met" } else { "MISSED" }
    );
}

#[test]
#[ignore = "release only: scripts/check.sh runs it"]
fn ring_1_faces_are_tagged_and_connected() {
    // Seven lobules, their axes tilted by the jitter (up to 10 um over the height of 20 um).
    let mut spec = spec3(100.0, 1, 0.05, 2, 20.0, 300.0);
    spec.size.wall_um = 8.0;
    spec.size.interior_um = 16.0;
    let start = Instant::now();
    let (mesh, quality) = mesh_of(&spec).unwrap();
    report("rings 1", &quality, start.elapsed().as_secs_f64());
    assert_eq!(quality.components, 1);
    assert!(quality.wall_deviation.unwrap() <= 1.0, "{quality:?}");
    let on_plane = |f: [u32; 3]| {
        (face_points(&mesh, f).iter()).all(|x| x[2].abs() <= 1e-6)
            || (face_points(&mesh, f).iter()).all(|x| (x[2] - 20.0).abs() <= 1e-6)
    };
    let (planes, border): (Vec<[u32; 3]>, Vec<[u32; 3]>) =
        faces_of(&mesh, "outer").partition(|&f| on_plane(f));
    assert!(!planes.is_empty() && !border.is_empty());
}

#[test]
#[ignore = "release only: scripts/check.sh runs it"]
fn edge_specs_mesh_or_refuse() {
    // The largest radii the 2D check allows at the largest jitter: the 3D generator meshes them
    // or refuses them by its checks, never another error.
    for seed in 0..4 {
        let mut spec = spec3(100.0, 1, 0.25, seed, 20.0, 300.0);
        spec.centre.radius_um = 13.0;
        spec.corner.radius_um = 11.0;
        spec.size.wall_um = 8.0;
        spec.size.interior_um = 16.0;
        Lobules::new(&spec).unwrap();
        let start = Instant::now();
        match mesh_of(&spec) {
            Ok((_, quality)) => {
                report(
                    &format!("edge seed {seed}"),
                    &quality,
                    start.elapsed().as_secs_f64(),
                );
                assert_eq!(quality.components, 1, "seed {seed}");
                assert!(quality.wall_deviation.unwrap() <= 1.0, "seed {seed}");
            }
            Err(
                e @ (MesherError::VesselsTooClose { .. }
                | MesherError::VesselReachesBorder { .. }
                | MesherError::VesselBendsTooTightly { .. }),
            ) => eprintln!("edge seed {seed}: refused: {e}"),
            Err(e) => panic!("seed {seed}: {e}"),
        }
    }
}

#[test]
#[ignore = "release only: scripts/check.sh runs it"]
fn lobule_3d_quality_heavy() {
    // The default spec of one lobule (R 300, centre 30, corner 25, wall 5, interior 20), a slab
    // of H 150 with control heights 75 um apart.
    let mut spec = spec3(300.0, 0, 0.1, 0, 150.0, 75.0);
    spec.corner.radius_um = 25.0;
    let start = Instant::now();
    let (_, quality) = mesh_of(&spec).unwrap();
    report("default slab", &quality, start.elapsed().as_secs_f64());
    assert_eq!(quality.components, 1);
    assert!(quality.min_dihedral_deg > 0.0, "{quality:?}");
    assert!(quality.wall_deviation.unwrap() <= 1.0, "{quality:?}");
    // The cylinder of `straight_tube_walls_are_the_cylinder` at the brief's height of 100 um.
    let mut domain = cylinder(true);
    domain.bounds[1][2] = 100.0;
    domain.surfaces[1].distance = Box::new(|x| x[2] - 100.0);
    let start = Instant::now();
    let (mesh, quality) = generate_volume(&domain).unwrap();
    report("cylinder H 100", &quality, start.elapsed().as_secs_f64());
    let exact = PI * (90f64.powi(2) - 30f64.powi(2)) * 100.0;
    let v = total_volume(&mesh);
    assert!(((v - exact) / exact).abs() <= 5e-3, "volume {v} vs {exact}");
    assert_eq!(quality.components, 1);
}
