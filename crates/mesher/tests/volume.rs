//! Tests of the volume mesher: a domain given by a level set in a box to a tagged tetrahedral
//! mesh (Kuhn box, mmg3d, mmg3dls), its face tags at the walls and at the creases, its quality
//! and its determinism; the mesh into a DMPlex and back, and as JSON.
//!
//! Mmg runs silent (verbosity -1): what these tests print to stderr is their own quality lines
//! (`eprintln!`), nothing of Mmg's.

mod common;

use std::f64::consts::PI;
use std::time::Instant;

use common::{dist3, prism_mesh, prism_spec, slab_spec, spec3};
use contracts::LobuleSpec;
use lobules::{LobuleError, Lobules, Lobules3d, Vessel};
use mesher::{
    GeneratedMesh, LevelSet, MeshQuality, MeshTag, MesherError, Surface, TaggedMesh, TetMesh,
    TetQuality, VolumeDomain, generate_volume, lobule_volume_domain,
};
use petsc::{Dm, Petsc};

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
            crease_tol: 25.0 / 120.0,
            precedence: 0,

            near: None,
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
                hausdorff_um: 25.0 / 240.0,
                value: Box::new(|x| 90.0 - radius(x)),
                surfaces: vec![Surface {
                    tag: 2,
                    distance: Box::new(|x| 90.0 - radius(x)),
                    tol: 20.0 * 20.0 / 360.0,
                    crease_tol: 20.0 * 20.0 / 360.0,
                    precedence: 0,

                    near: None,
                }],
            },
            LevelSet {
                hausdorff_um: 25.0 / 240.0,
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
                crease_tol: 1e-6,
                precedence: 0,

                near: None,
            },
            Surface {
                tag: 2,
                distance: Box::new(move |x| x[2] - height),
                tol: 1e-6,
                crease_tol: 1e-6,
                precedence: 0,

                near: None,
            },
        ],
        background_um: 20.0,
    }
}

/// The mesh of `spec`, and its domain's checks: every boundary face tagged, once.
fn mesh_of(spec: &LobuleSpec) -> Result<(TetMesh, TetQuality), MesherError> {
    let lobules = Lobules3d::new(spec)?;
    let (mesh, quality) = generate_volume(&lobule_volume_domain(&lobules, spec), &mut |_| {})?;
    let mut faces = mesh.faces.clone();
    faces.sort_unstable();
    assert_eq!(faces, boundary_faces(&mesh));
    Ok((mesh, quality))
}

#[test]
fn straight_tube_walls_are_the_cylinder() {
    let (mesh, quality) = generate_volume(&cylinder(true), &mut |_| {}).unwrap();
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
fn bounds_which_cut_the_domain_are_an_error() {
    // The cylinder's outer radius 90 reaches x = 10 and 190; the background grid of the bounds
    // [60, 140] in x and y has its sides at 40 and 160, inside the tissue.
    let mut domain = cylinder(true);
    domain.bounds = [[60.0, 60.0, 0.0], [140.0, 140.0, CYLINDER_HEIGHT]];
    let e = generate_volume(&domain, &mut |_| {}).unwrap_err();
    let MesherError::InvalidDomain(m) = &e else {
        panic!("{e:?}")
    };
    assert!(
        m.contains("on a side of the background box") && m.contains("do not contain the domain"),
        "{e}"
    );
}

#[test]
fn domain_of_two_pieces_is_an_error() {
    // Two vertical cylinders of radius 20 um, 50 um apart, the level set positive inside either.
    let r = |x: P3, cx: f64| (x[0] - cx).hypot(x[1] - 25.0);
    let tol = 5.0 * 5.0 / (4.0 * 20.0);
    let wall = |cx: f64| Surface {
        tag: 1,
        distance: Box::new(move |x| r(x, cx) - 20.0),
        tol,
        crease_tol: tol,
        precedence: 0,

        near: None,
    };
    let plane = |z: f64| Surface {
        tag: 1,
        distance: Box::new(move |x: P3| x[2] - z),
        tol: 1e-6,
        crease_tol: 1e-6,
        precedence: 0,

        near: None,
    };
    let domain = VolumeDomain {
        tags: vec![tag("inside", 3), tag("wall", 2)],
        volume_tag: 0,
        bounds: [[0.0, 0.0, 0.0], [100.0, 50.0, 10.0]],
        level_sets: vec![LevelSet {
            hausdorff_um: tol / 2.0,
            value: Box::new(move |x| (20.0 - r(x, 25.0)).max(20.0 - r(x, 75.0))),
            surfaces: vec![wall(25.0), wall(75.0)],
        }],
        size: Box::new(|_| 5.0),
        surfaces: vec![plane(0.0), plane(10.0)],
        background_um: 10.0,
    };
    let e = generate_volume(&domain, &mut |_| {}).unwrap_err();
    let MesherError::Pieces { count, at } = e else {
        panic!("{e:?}")
    };
    assert_eq!(count, 2);
    // The first tetrahedron of the second piece lies in the other cylinder.
    assert!(r(at, 25.0).min(r(at, 75.0)) <= 20.0, "{at:?}");
    assert!(
        e.to_string().contains("falls into 2 pieces, not one"),
        "{e}"
    );
}

/// One tetrahedron, positively oriented and canonical, with its four faces tagged.
fn one_tetrahedron() -> TetMesh {
    TetMesh {
        tags: vec![tag("inside", 3), tag("wall", 2)],
        vertices: vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        tetrahedra: vec![[0, 1, 2, 3]],
        tetrahedron_tags: vec![0],
        faces: vec![[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]],
        face_tags: vec![1; 4],
        cell_fields: Vec::new(),
    }
}

/// A box of Kuhn tetrahedra: valid, of the volume of the box, its six sides tagged in the order
/// x = lo, x = hi, y = lo, y = hi, z = lo, z = hi, each face on the plane of its side.
#[test]
fn kuhn_box_is_valid_and_tagged() {
    let sides = ["left", "right", "bottom", "top", "front", "back"];
    let mesh = TetMesh::kuhn_box([0.0; 3], [1.0, 2.0, 3.0], [1, 2, 3], "domain", sides);
    mesh.validate().unwrap();
    assert_eq!(mesh.tetrahedra.len(), 36);
    assert_eq!(mesh.vertices.len(), 24);
    assert!(
        (total_volume(&mesh) - 6.0).abs() < 1e-12,
        "{}",
        total_volume(&mesh)
    );
    assert_eq!(mesh.tags[0].name, "domain");
    assert_eq!((mesh.tags[0].dim, mesh.tags[0].value), (3, 1));
    assert!(mesh.tetrahedron_tags.iter().all(|&t| t == 0));
    assert_eq!(mesh.faces.len(), 44);
    let hi = [1.0, 2.0, 3.0];
    for (side, name) in sides.iter().enumerate() {
        let tag = &mesh.tags[side + 1];
        assert_eq!((tag.name.as_str(), tag.dim), (*name, 2));
        assert_eq!(tag.value, 11 + side as i32);
        let (axis, plane) = (side / 2, if side % 2 == 0 { 0.0 } else { hi[side / 2] });
        let faces: Vec<[u32; 3]> = faces_of(&mesh, name).collect();
        assert_eq!(faces.len(), [12, 6, 4][axis], "{name}");
        for f in faces {
            assert!(
                face_points(&mesh, f).iter().all(|x| x[axis] == plane),
                "{name}: {f:?}"
            );
        }
    }
}

#[test]
fn validate_checks_what_the_type_states() {
    one_tetrahedron().validate().unwrap();
    let fails = |change: fn(&mut TetMesh), expected: &str| {
        let mut mesh = one_tetrahedron();
        change(&mut mesh);
        let e = mesh.validate().unwrap_err();
        assert!(
            matches!(e, MesherError::InvalidMesh(_)) && e.to_string().contains(expected),
            "{e}"
        );
    };
    // Inverted, with the canonical rotation kept.
    fails(
        |m| m.tetrahedra[0] = [0, 1, 3, 2],
        "is not positively oriented",
    );
    fails(
        |m| m.vertices[3] = [0.0, 0.0, 0.0],
        "is not positively oriented",
    );
    // An even permutation: the orientation kept, not the rotation.
    fails(
        |m| m.tetrahedra[0] = [1, 0, 3, 2],
        "is not in its canonical rotation",
    );
    fails(|m| m.faces.swap(0, 1), "is out of order or repeated");
    fails(|m| m.faces[1] = [0, 1, 2], "is out of order or repeated");
    fails(
        |m| {
            m.tags.push(tag("other", 2));
            m.face_tags[0] = 2;
        },
        "is out of order or repeated",
    );
}

#[test]
fn untagged_face_is_an_error() {
    let e = generate_volume(&cylinder(false), &mut |_| {}).unwrap_err();
    let MesherError::UntaggedFace {
        at,
        surface,
        ref tag,
        distance,
        tol,
        ..
    } = e
    else {
        panic!("{e:?}")
    };
    assert!((radius(at) - 30.0).abs() <= 1.0, "{at:?}");
    // The nearest relative to its tolerance is the outer cylinder (after the two planes), 60 um
    // off.
    assert_eq!((surface, tag.as_str()), (2, "outer"), "{e}");
    assert!((distance - 60.0).abs() <= 1.0, "{e}");
    assert_eq!(tol, 20.0 * 20.0 / 360.0);
    let message = e.to_string();
    assert!(
        message.contains(
            "um lies on no surface within its tolerance: the nearest is surface 2 (outer), "
        ) && message.contains(" um off at a vertex against a tol of 1.111 um ("),
        "{e}"
    );
    // A lobule without the surface of its central vein: its wall faces lie on no other surface.
    let spec = prism_spec();
    let lobules = Lobules3d::new(&spec).unwrap();
    let mut domain = lobule_volume_domain(&lobules, &spec);
    domain.level_sets[1].surfaces.remove(0);
    let e = generate_volume(&domain, &mut |_| {}).unwrap_err();
    let MesherError::UntaggedFace {
        at,
        ref tag,
        distance,
        tol,
        ..
    } = e
    else {
        panic!("{e:?}")
    };
    assert!((at[0].hypot(at[1]) - 15.0).abs() <= 1.0, "{at:?}");
    assert!(tag != &spec.centre.tag && distance > tol, "{e}");
}

#[test]
fn an_untagged_face_names_only_a_surface_whose_box_reaches_it() {
    // A surface of a large tolerance, boxed into a corner outside the domain: the tagging never
    // offers it the faces at the tube, so the error must not name it either, however near it
    // looks relative to its own tolerance.
    let mut domain = cylinder(false);
    domain.tags.push(tag("decoy", 2));
    domain.level_sets[0].surfaces.push(Surface {
        tag: 3,
        distance: Box::new(|x: P3| x[0] - 195.0),
        tol: 1000.0,
        crease_tol: 1000.0,
        precedence: 0,
        near: Some([[190.0, 190.0, 0.0], [200.0, 200.0, CYLINDER_HEIGHT]]),
    });
    let e = generate_volume(&domain, &mut |_| {}).unwrap_err();
    let MesherError::UntaggedFace {
        surface, ref tag, ..
    } = e
    else {
        panic!("{e:?}")
    };
    assert_eq!((surface, tag.as_str()), (2, "outer"), "{e}");
}

#[test]
fn an_untagged_face_reports_the_element_it_was_cut_in() {
    // The tolerance a face has to meet follows the element it was cut in, so the error states
    // that element: the longest edge of the face, and the size the domain asked for there.
    let e = generate_volume(&cylinder(false), &mut |_| {}).unwrap_err();
    let MesherError::UntaggedFace {
        edge_um, size_um, ..
    } = e
    else {
        panic!("{e:?}")
    };
    // The faces at the tube lie where the size field asks for 5 um, and Mmg makes edges of a
    // small multiple of it.
    assert_eq!(size_um, 5.0, "{e}");
    assert!(edge_um > 0.0 && edge_um <= 4.0 * size_um, "{e}");
    assert!(
        e.to_string().contains(&format!(
            "its longest edge is {edge_um:.3} um, against the size {size_um:.3} um the domain \
             asks for there"
        )),
        "{e}"
    );
}

#[test]
fn straight_lobule_is_a_prism() {
    let spec = prism_spec();
    let lobules = Lobules3d::new(&spec).unwrap();
    let (mesh, quality) =
        generate_volume(&lobule_volume_domain(&lobules, &spec), &mut |_| {}).unwrap();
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
    // Every vertex of the central wall within tol = wall_um^2 / (4 r) of the straight axis (no
    // floor of 12 segments in 3D).
    let tol = spec.size.wall_um.powi(2) / (4.0 * rc);
    for f in faces_of(&mesh, "centre") {
        for x in face_points(&mesh, f) {
            assert!((x[0].hypot(x[1]) - rc).abs() <= tol, "{x:?}");
        }
    }

    // The quality fits the mesh; without the domain, the measures against it are left out.
    assert_eq!(quality.tetrahedra, mesh.tetrahedra.len());
    assert_eq!(quality.vertices, mesh.vertices.len());
    assert_eq!(quality.components, 1);
    assert!(
        0.0 < quality.min_dihedral_deg
            && quality.min_dihedral_deg <= quality.max_dihedral_deg
            && quality.max_dihedral_deg < 180.0,
        "{quality:?}"
    );
    assert!((0.0..=1.0).contains(&quality.dihedral_15_share));
    let at = quality.min_dihedral_at.unwrap();
    assert!((0.0..=height).contains(&at[2]), "{at:?}");
    assert!(quality.edge_ratio.is_some() && quality.wall_deviation.is_some());
    let without = mesh.quality(None).unwrap();
    assert_eq!((without.edge_ratio, without.wall_deviation), (None, None));
    assert_eq!(without.min_dihedral_deg, quality.min_dihedral_deg);
    eprintln!("{quality:?}");

    // The mesh, bit for bit, on this target (the 3D twin of `fixture_mesh_is_stable` of
    // `tests/mesher.rs`): a change of the mesher, of Mmg or of its build shows here.
    let h = hash(&mesh);
    assert_eq!(h, FIXTURE_HASH_3D, "{h:#018x}");
}

/// A face on a tube is the tube's, whatever the lateral border's tolerance: the jittered slab with
/// `interior_um` 100, whose border tolerance `interior_um^2 / R` (100 um) far exceeds the tubes'
/// (about 1 um), so that faces of the portal tracts cut open by the border lie within both. No
/// face of `outer` off the planes has its three vertices within the tolerance of one tube (by
/// their distance to it), and the mesh meets the goal of the dihedral angles.
#[test]
fn tube_faces_near_the_border_are_the_tubes() {
    let mut spec = slab_spec(0.1, 0);
    spec.size.interior_um = 100.0;
    let lobules = Lobules3d::new(&spec).unwrap();
    let (mesh, quality) = mesh_of(&spec).unwrap();
    let height = spec.axial.as_ref().unwrap().height_um;
    let tol = |hole: &contracts::HoleSpec| spec.size.wall_um.powi(2) / (4.0 * hole.radius_um);
    let (tol_c, tol_k) = (tol(&spec.centre), tol(&spec.corner));
    let mut border = 0;
    let mut on_a_tube = Vec::new();
    for f in faces_of(&mesh, "outer") {
        let p = face_points(&mesh, f);
        // The planes, within their tolerance (1e-6 um).
        if p.iter().all(|x| x[2].abs() <= 1e-6) || p.iter().all(|x| (x[2] - height).abs() <= 1e-6) {
            continue;
        }
        border += 1;
        let near = p.map(|x| lobules.vessel_distance(x));
        let within = near.iter().all(|&(d, v)| {
            v == near[0].1
                && d.abs()
                    <= match v {
                        Vessel::Central(_) => tol_c,
                        Vessel::Portal(_) => tol_k,
                    }
        });
        if within {
            on_a_tube.push(centroid3(p));
        }
    }
    assert!(border > 0);
    assert!(
        on_a_tube.is_empty(),
        "{} of {border} border faces lie on a tube, the first at {:?}",
        on_a_tube.len(),
        on_a_tube.first()
    );
    assert!(faces_of(&mesh, "corner").count() > 0);
    assert!(
        quality.min_dihedral_deg >= 5.0 && quality.dihedral_15_share >= 0.999,
        "{quality:?}"
    );
}

fn centroid3(p: [P3; 3]) -> P3 {
    std::array::from_fn(|i| (p[0][i] + p[1][i] + p[2][i]) / 3.0)
}

/// The hash of the mesh of [`prism_spec`] (x86_64 Linux, the native PETSc builds and their Mmg;
/// see `docs/development.md` for the check on both legs of CI).
const FIXTURE_HASH_3D: u64 = 0x9b4c3e26dac9c03c;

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
}

/// Prints the quality of a heavy mesh, its time, and whether it meets the goal of the dihedral
/// angles (every one at least 5 degrees, 99.9 % at least 15): a miss is reported, not asserted.
/// With the lobules, also where the tetrahedron of the smallest angle sits ([`worst_place`]).
fn report(name: &str, quality: &TetQuality, seconds: f64, lobules: Option<&Lobules3d>) {
    let goal = quality.min_dihedral_deg >= 5.0 && quality.dihedral_15_share >= 0.999;
    eprintln!("{name}: {quality:?}");
    eprintln!(
        "{name}: {seconds:.1} s; goal (min 5 deg, 99.9 % at 15 deg): {}",
        if goal { "met" } else { "MISSED" }
    );
    if let (Some(lobules), Some(at)) = (lobules, quality.min_dihedral_at) {
        eprintln!("{name}: smallest angle {}", worst_place(lobules, at));
    }
}

/// Where `x` sits in `lobules`: its distances from the nearest vessel wall (and the tilt of that
/// vessel's axis from z there), from the lateral border and from the nearer plane.
fn worst_place(lobules: &Lobules3d, x: P3) -> String {
    let (d, vessel) = lobules.vessel_distance(x);
    let (kind, axis) = match vessel {
        Vessel::Central(i) => (format!("central {i}"), &lobules.centrals()[i]),
        Vessel::Portal(i) => (format!("portal {i}"), &lobules.portals()[i]),
    };
    let n = axis.nearest(x);
    let (a, b) = ((n.t - 1e-6).max(0.0), (n.t + 1e-6).min(1.0));
    let tangent = sub(axis.at(n.segment, b), axis.at(n.segment, a));
    let tilt = tangent[0].hypot(tangent[1]).atan2(tangent[2].abs());
    let heights = lobules.heights();
    let height = heights[heights.len() - 1];
    format!(
        "at ({:.1}, {:.1}, {:.1}) um: {d:.2} um from the wall of {kind} (axis tilt {:.1} deg), \
         {:.2} um from the border, {:.2} um from the nearer plane",
        x[0],
        x[1],
        x[2],
        tilt.to_degrees(),
        lobules.border_distance(x),
        x[2].min(height - x[2]),
    )
}

#[test]
#[ignore = "release only: scripts/check.sh runs it"]
fn ring_1_faces_are_tagged_and_connected() {
    // Seven lobules, their axes tilted by the jitter (up to 10 um over the height of 20 um), the
    // vessels of `slab_spec` (wall_um 8 within 0.8 of the corners' 12 um).
    let mut spec = spec3(100.0, 1, 0.05, 2, 20.0, 300.0);
    spec.centre.radius_um = 15.0;
    spec.corner.radius_um = 12.0;
    spec.size.wall_um = 8.0;
    spec.size.interior_um = 16.0;
    let start = Instant::now();
    let (mesh, quality) = mesh_of(&spec).unwrap();
    let lobules = Lobules3d::new(&spec).unwrap();
    report(
        "rings 1",
        &quality,
        start.elapsed().as_secs_f64(),
        Some(&lobules),
    );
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
fn edge_specs_mesh_or_refuse_at_height_40() {
    edge_specs_mesh_or_refuse(40.0);
}

#[test]
#[ignore = "release only: scripts/check.sh runs it"]
fn edge_specs_mesh_or_refuse_at_height_20() {
    edge_specs_mesh_or_refuse(20.0);
}

/// The largest radii the 2D check allows at the largest jitter, at the height `height` of the
/// slab and the seeds 0 to 3: the 3D generator meshes them or refuses them by its checks, never
/// another error. In one interval of the control heights the axes are straight, tilted by up to
/// atan(50 / H) (jitter 0.25 of R 100 at both ends): 51 deg at the briefed H 40, 68 deg at H 20.
/// One test per height, so that the two run beside each other.
fn edge_specs_mesh_or_refuse(height: f64) {
    for seed in 0..4 {
        let name = format!("edge H {height} seed {seed}");
        let mut spec = spec3(100.0, 1, 0.25, seed, height, 300.0);
        spec.centre.radius_um = 13.0;
        spec.corner.radius_um = 11.0;
        spec.size.wall_um = 8.0;
        spec.size.interior_um = 16.0;
        Lobules::new(&spec).unwrap();
        let start = Instant::now();
        match mesh_of(&spec) {
            Ok((_, quality)) => {
                let lobules = Lobules3d::new(&spec).unwrap();
                let seconds = start.elapsed().as_secs_f64();
                report(&name, &quality, seconds, Some(&lobules));
                assert_eq!(quality.components, 1, "{name}");
                assert!(quality.wall_deviation.unwrap() <= 1.0, "{name}");
            }
            Err(
                e @ MesherError::Lobules(
                    LobuleError::VesselsTooClose { .. }
                    | LobuleError::VesselReachesBorder { .. }
                    | LobuleError::VesselBendsTooTightly { .. },
                ),
            ) => eprintln!("{name}: refused: {e}"),
            Err(e) => panic!("{name}: {e}"),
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
    let lobules = Lobules3d::new(&spec).unwrap();
    report(
        "default slab",
        &quality,
        start.elapsed().as_secs_f64(),
        Some(&lobules),
    );
    assert_eq!(quality.components, 1);
    assert!(quality.min_dihedral_deg > 0.0, "{quality:?}");
    assert!(quality.wall_deviation.unwrap() <= 1.0, "{quality:?}");
}

/// The cylinder of `straight_tube_walls_are_the_cylinder` at the brief's height of 100 um: its
/// volume within 0.5 %, in one piece. A test of its own beside [`lobule_3d_quality_heavy`].
#[test]
#[ignore = "release only: scripts/check.sh runs it"]
fn cylinder_3d_quality_heavy() {
    let mut domain = cylinder(true);
    domain.bounds[1][2] = 100.0;
    domain.surfaces[1].distance = Box::new(|x| x[2] - 100.0);
    let start = Instant::now();
    let (mesh, quality) = generate_volume(&domain, &mut |_| {}).unwrap();
    report(
        "cylinder H 100",
        &quality,
        start.elapsed().as_secs_f64(),
        None,
    );
    let exact = PI * (90f64.powi(2) - 30f64.powi(2)) * 100.0;
    let v = total_volume(&mesh);
    assert!(((v - exact) / exact).abs() <= 5e-3, "volume {v} vs {exact}");
    assert_eq!(quality.components, 1);
}

/// The tetrahedra of `mesh` as sorted vertex sets with the names of their tags, and its faces
/// with theirs, sorted: the mesh up to the order of its elements.
#[allow(clippy::type_complexity)]
fn elements(mesh: &TetMesh) -> (Vec<([u32; 4], &str)>, Vec<([u32; 3], &str)>) {
    let name = |t: u16| mesh.tags[t as usize].name.as_str();
    let mut tetrahedra: Vec<([u32; 4], &str)> = (mesh.tetrahedra.iter())
        .zip(&mesh.tetrahedron_tags)
        .map(|(t, &tag)| {
            let mut t = *t;
            t.sort_unstable();
            (t, name(tag))
        })
        .collect();
    tetrahedra.sort_unstable();
    let mut faces: Vec<([u32; 3], &str)> = (mesh.faces.iter())
        .zip(&mesh.face_tags)
        .map(|(f, &tag)| (*f, name(tag)))
        .collect();
    faces.sort_unstable();
    (tetrahedra, faces)
}

#[test]
fn tet_mesh_round_trips_through_dmplex() {
    let petsc = Petsc::init(&[]).unwrap();
    let mesh = prism_mesh();
    let dm = mesh.to_dm(&petsc.comm_self()).unwrap();
    dm.check_geometry().unwrap();
    assert_eq!(dm.height_stratum(0).unwrap().len(), mesh.tetrahedra.len());
    let back = TetMesh::from_dm(&dm).unwrap();
    let bits =
        |m: &TetMesh| -> Vec<u64> { m.vertices.iter().flatten().map(|c| c.to_bits()).collect() };
    assert_eq!(bits(&back), bits(&mesh));
    assert_eq!(back.tags, mesh.tags);
    assert_eq!(elements(&back), elements(&mesh));
    // In the order of the cells, and canonical: the same arrays.
    assert_eq!(back, mesh);
    back.validate().unwrap();
    // An invalid mesh is the same error on every process, before a DMPlex is made.
    let mut invalid = mesh.clone();
    invalid.tetrahedra[0].swap(2, 3);
    let e = invalid.to_dm(&petsc.comm_self()).unwrap_err();
    assert!(e.message.contains("is not positively oriented"), "{e}");
}

#[test]
fn tetrahedron_without_one_volume_tag_is_an_error() {
    let petsc = Petsc::init(&[]).unwrap();
    let mut mesh = one_tetrahedron();
    mesh.tags.push(tag("other", 3));
    let mut dm = mesh.to_dm(&petsc.comm_self()).unwrap();
    // The cell of two volume tags.
    dm.set_label_value("other", 0, 1).unwrap();
    let e = TetMesh::from_dm(&dm).unwrap_err();
    assert!(
        matches!(
            e,
            MesherError::VolumeTags {
                tetrahedron: 0,
                count: 2
            }
        ),
        "{e:?}"
    );
    assert_eq!(e.to_string(), "tetrahedron 0 has 2 volume tags, not one");
    // A cell which no volume label marks (as a gmsh file without a physical volume gives): a
    // DMPlex of the tetrahedron with a face label alone.
    let coordinates: Vec<f64> = one_tetrahedron().vertices.concat();
    let mut dm = Dm::plex_from_cells(
        &petsc.comm_self(),
        "mesh",
        3,
        4,
        &[0, 2, 1, 3],
        3,
        &coordinates,
    )
    .unwrap();
    let face = dm.height_stratum(1).unwrap().start;
    dm.set_label_value("wall", face, 1).unwrap();
    let e = TetMesh::from_dm(&dm).unwrap_err();
    assert_eq!(e.to_string(), "tetrahedron 0 has 0 volume tags, not one");
}

#[test]
fn generated_mesh_round_trips_through_json() {
    let mut mesh = one_tetrahedron();
    mesh.cell_fields = vec![("porosity".to_string(), vec![0.25])];
    let generated = GeneratedMesh::Tetrahedra(mesh.clone());
    assert_eq!(generated.dimension(), 3);
    let json = serde_json::to_string(&generated).unwrap();
    // Untagged: the mesh itself.
    assert_eq!(json, serde_json::to_string(&mesh).unwrap());
    assert_eq!(
        serde_json::from_str::<GeneratedMesh>(&json).unwrap(),
        generated
    );
    // A 2D mesh as `voxstrata mesh` writes its `mesh.json` (a `TaggedMesh`) reads as triangles.
    let tagged = TaggedMesh {
        tags: vec![tag("area", 2), tag("wall", 1)],
        vertices: vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
        triangles: vec![[0, 1, 2], [0, 2, 3]],
        triangle_tags: vec![0, 0],
        edges: vec![[0, 1]],
        edge_tags: vec![1],
    };
    let json = serde_json::to_string(&tagged).unwrap();
    let read = serde_json::from_str::<GeneratedMesh>(&json).unwrap();
    assert_eq!(read, GeneratedMesh::Triangles(tagged.clone()));
    assert_eq!(read.dimension(), 2);
    // The qualities serialize as their own types.
    let quality = tagged.quality(None).unwrap();
    assert_eq!(
        serde_json::to_string(&MeshQuality::Triangles(quality.clone())).unwrap(),
        serde_json::to_string(&quality).unwrap()
    );
    let quality = mesh.quality(None).unwrap();
    assert_eq!(
        serde_json::to_string(&MeshQuality::Tetrahedra(quality.clone())).unwrap(),
        serde_json::to_string(&quality).unwrap()
    );
}

/// A malformed mesh is an error which names what is wrong and, in JSON, where.
#[test]
fn malformed_generated_mesh_is_a_precise_error() {
    let json = serde_json::to_value(one_tetrahedron()).unwrap();
    type Change = dyn Fn(&mut serde_json::Value);
    let error = |change: &Change| {
        let mut doc = json.clone();
        change(&mut doc);
        let text = serde_json::to_string(&doc).unwrap();
        serde_json::from_str::<GeneratedMesh>(&text)
            .unwrap_err()
            .to_string()
    };
    // `cell_fields` is a tetrahedral mesh's, and a triangle mesh carrying one is refused.
    let two_d = serde_json::json!({
        "tags": [{"name": "area", "value": 1, "dim": 2}],
        "vertices": [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
        "triangles": [[0, 1, 2]],
        "triangle_tags": [0],
        "edges": [],
        "edge_tags": [],
        "cell_fields": [["porosity", [0.25]]],
    });
    let text = serde_json::to_string(&two_d).unwrap();
    let e = serde_json::from_str::<GeneratedMesh>(&text).unwrap_err();
    assert!(
        (e.to_string()).contains("the field `cell_fields` in a mesh of dimension 2"),
        "{e}"
    );

    let cases: [(&Change, &str); 7] = [
        (
            &|d| d["tetrahedra"][0] = serde_json::json!([0, 1, 2]),
            "invalid length 3, expected an array of length 4 at line 1 column",
        ),
        (
            &|d| d["vertices"][2] = serde_json::json!([0.0, 1.0]),
            "vertex 2 has 2 coordinates, vertex 0 has 3",
        ),
        (
            &|d| {
                d.as_object_mut().unwrap().remove("faces");
            },
            "missing field `faces`",
        ),
        (
            &|d| d["edges"] = serde_json::json!([]),
            "the field `edges` in a mesh of dimension 3",
        ),
        (
            &|d| d["triangles"] = serde_json::json!([]),
            "a mesh has triangles or tetrahedra, not both",
        ),
        (
            &|d| {
                d.as_object_mut().unwrap().remove("tetrahedra");
            },
            "a mesh has `triangles` (2D) or `tetrahedra` (3D)",
        ),
        (
            &|d| d["colour"] = serde_json::json!(1),
            "unknown field `colour`",
        ),
    ];
    for (change, message) in cases {
        let e = error(change);
        assert!(e.contains(message), "{e}");
    }
    // The vertices of a mesh of triangles have 2 coordinates.
    let mut flat = json.clone();
    let flat = flat.as_object_mut().unwrap();
    flat.remove("tetrahedra");
    flat.insert("triangles".into(), serde_json::json!([]));
    for key in ["tetrahedron_tags", "faces", "face_tags"] {
        flat.remove(key);
    }
    for key in ["triangle_tags", "edges", "edge_tags"] {
        flat.insert(key.into(), serde_json::json!([]));
    }
    let e = serde_json::from_value::<GeneratedMesh>(flat.clone().into()).unwrap_err();
    assert!(
        e.to_string()
            .contains("vertices of 3 coordinates in a mesh of triangles"),
        "{e}"
    );
}

/// Two overlapping vertical cylinders: one solid with a concave crease down each side where the
/// two walls meet. The cut of a level set strays at a crease by a fraction of an element size,
/// which is far outside the chord tolerance a smooth wall needs, so a wall declares how far its
/// own kinks reach as well.
#[test]
fn a_crease_between_two_walls_is_tagged_within_the_crease_tolerance() {
    const H: f64 = 5.0;
    const R: f64 = 20.0;
    let centre = |x: P3, cx: f64| (x[0] - cx).hypot(x[1] - 25.0);
    let chord = H * H / (4.0 * R);
    // 25 um apart and 20 um in radius, so each cylinder reaches 15 um past the other's axis.
    let domain = |crease_tol: f64| {
        let wall = move |cx: f64| Surface {
            tag: 1,
            distance: Box::new(move |x| centre(x, cx) - R),
            tol: chord,
            crease_tol,
            precedence: 0,
            near: None,
        };
        let plane = |z: f64| Surface {
            tag: 1,
            distance: Box::new(move |x: P3| x[2] - z),
            tol: 1e-6,
            crease_tol: 1e-6,
            precedence: 0,
            near: None,
        };
        VolumeDomain {
            tags: vec![tag("inside", 3), tag("wall", 2)],
            volume_tag: 0,
            bounds: [[0.0, 0.0, 0.0], [100.0, 50.0, 10.0]],
            level_sets: vec![LevelSet {
                hausdorff_um: chord / 2.0,
                value: Box::new(move |x| (R - centre(x, 37.5)).max(R - centre(x, 62.5))),
                surfaces: vec![wall(37.5), wall(62.5)],
            }],
            size: Box::new(|_| H),
            surfaces: vec![plane(0.0), plane(10.0)],
            background_um: 10.0,
        }
    };

    // The chord tolerance alone leaves the faces at the crease untagged, and the error names the
    // wall and how far off it is.
    let e = generate_volume(&domain(chord), &mut |_| {}).unwrap_err();
    let MesherError::UntaggedFace { distance, tol, .. } = &e else {
        panic!("{e:?}")
    };
    assert!(*distance > *tol, "{e}");
    assert!(
        *distance < H,
        "a crease strays by less than an element: {e}"
    );

    // A whole element of crease tolerance covers it, and every face is still a wall.
    let (mesh, quality) = generate_volume(&domain(H), &mut |_| {}).unwrap();
    assert_eq!(quality.components, 1);
    assert_eq!(mesh.faces.len(), boundary_faces(&mesh).len());
    assert!(
        quality.wall_deviation.is_some_and(|d| d <= 1.0),
        "{quality:?}"
    );
}
