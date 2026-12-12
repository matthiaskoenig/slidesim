//! The fixed properties of a simulation per cell or per vertex of its finest mesh, which do not
//! change with time ([`Property`]): `properties/<name>` of `result/4`, and what the browser build
//! serves.
//!
//! In the order of the canonical mesh; each is a value the solvers use, but `mesh.volume` (the
//! measure of the cell) and `mesh.porosity` (the mesher's lumen fraction, which they do not use):
//!
//! - `mesh.volume` (cell): the measure of each cell, um^2 in 2D, um^3 in 3D, from the coordinates
//!   of the canonical mesh.
//! - `<map id>` (point): each map of the scene the study uses, and the zonation map of a
//!   `lobules` scene whether the study uses it or not (0 at the portal, 1 at the central walls),
//!   at the vertices, in the units of the map; NaN where a raster map has no value.
//! - `<field>.<coefficient>` (cell): each coefficient of a field (`diffusion`, `decay`, `source`,
//!   `porosity`) which is a table over a map, the mean over the cell of its values at the
//!   quadrature points. A constant one is not written: it is in the study.
//! - `perfusion.permeability_along` and `perfusion.permeability_across` (cell): with perfusion,
//!   the principal permeabilities of `K` the flow used, the cell means of
//!   [`pde::Flow::cell_permeability`] (um^2).
//! - `mesh.porosity` (cell): of a `vessels` scene the mesher generated, the fraction of each
//!   coarse element outside the vessel lumina the radius cutoff left in the tissue (as the
//!   `porosity` of `cells.vtu` of `voxstrata mesh`), on each of its cells. The solvers do not use
//!   it: the porosity of a field is its coefficient.
//!
//! The parameters of the cells per element are the cell values `cells/<name>` already. A map id
//! has no `.`, so no name of a map is that of another property.

use anyhow::Result;
use contracts::{Coefficient, MeshSource, Scene, Study};
use maps::{MapRef, Maps};
use mesh::{CanonicalMesh, Mesh};
use mesher::MeshQuality;
use pde::{Flow, Problem};

/// Where the values of a [`Property`] are.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Location {
    /// One value per cell of the canonical mesh.
    Cell,
    /// One value per vertex of the canonical mesh.
    Point,
}

impl Location {
    /// `cell` or `point`, the attribute `location` of the array.
    pub fn as_str(self) -> &'static str {
        match self {
            Location::Cell => "cell",
            Location::Point => "point",
        }
    }

    /// The location of the attribute `location`; `None` for another text.
    pub fn from_name(name: &str) -> Option<Location> {
        match name {
            "cell" => Some(Location::Cell),
            "point" => Some(Location::Point),
            _ => None,
        }
    }
}

/// A fixed property of the simulation (see the module): `properties/<name>`.
#[derive(Debug, Clone, PartialEq)]
pub struct Property {
    pub name: String,
    pub units: String,
    pub description: String,
    pub location: Location,
    /// One value per canonical cell or vertex.
    pub values: Vec<f64>,
}

/// A [`Property`] on this process before the gather: one value per local vertex (depth 0) or per
/// local cell of the finest level, in their local order.
#[derive(Debug, Clone)]
pub(crate) struct LocalProperty {
    pub(crate) name: String,
    pub(crate) units: String,
    pub(crate) description: String,
    pub(crate) location: Location,
    pub(crate) values: Vec<f64>,
}

/// The properties of a simulation on this process which need the maps or the solvers (all but
/// `mesh.volume` and `mesh.porosity`, which process 0 takes from the canonical and the generated
/// mesh): the maps at the local vertices, the tables of the fields and the permeabilities per
/// local cell. `zonation` is the zonation map of a `lobules` scene the study does not use (one it
/// uses is in `maps`). Collective: the tables of the fields
/// ([`pde::coefficient_values`]) and the coordinates of the vertices first, every process in the
/// same order (their errors are those of every process); the rest is local and does not fail (a
/// raster map without a value at a vertex gives NaN there), so that no process waits in a
/// collective call after an error of its own.
pub(crate) fn local_properties(
    study: &Study,
    scene: &Scene,
    mesh: &Mesh,
    maps: &Maps,
    zonation: Option<&maps::VertexMap>,
    problems: &[Problem],
    flow: Option<&Flow>,
) -> Result<Vec<LocalProperty>> {
    // The collective calls.
    let mut tables = Vec::new();
    for (field, problem) in study.fields.iter().zip(problems) {
        let disc = problem.discretization();
        for (name, coefficient, units) in [
            ("diffusion", &field.diffusion, "um^2/s"),
            ("decay", &field.decay, "1/s"),
            ("source", &field.source, "mM/s"),
            ("porosity", &field.porosity, "1"),
        ] {
            let Coefficient::Table(table) = coefficient else {
                continue;
            };
            let values = pde::coefficient_values(disc, coefficient, maps)?;
            tables.push(LocalProperty {
                name: format!("{}.{name}", field.id),
                units: units.to_string(),
                description: format!(
                    "the {name} of the field {}, a table over the map {}: its mean over the cell",
                    field.id, table.map
                ),
                location: Location::Cell,
                values: cell_means(disc, &values),
            });
        }
    }
    let dim = mesh.dimension();
    let dm = mesh.finest();
    let vertices = dm.depth_stratum(0)?;
    let coordinate_dm = dm.coordinate_dm()?;
    let coordinates = dm.local_coordinates()?;
    let points = vertices
        .map(|v| {
            let i = coordinate_dm.local_dofs(v)?.start;
            Ok(coordinates[i..i + dim].to_vec())
        })
        .collect::<petsc::Result<Vec<Vec<f64>>>>()?;

    // The local work, which does not fail.
    let mut out = Vec::new();
    let mut found: Vec<MapRef<'_>> = maps.ids().filter_map(|id| maps.get(id).ok()).collect();
    found.extend(zonation.map(MapRef::Vertices));
    found.sort_by(|a, b| a.id().cmp(b.id()));
    for map in found {
        let id = map.id();
        let units = scene
            .maps
            .iter()
            .find(|m| m.id == id)
            .map_or("1", |m| m.units.as_str());
        let values = points
            .iter()
            .map(|x| match map {
                MapRef::Raster(map) => map.sample([x[0], x[1]]).unwrap_or(f64::NAN),
                MapRef::Vertices(map) => map.value(x),
            })
            .collect();
        let description = match &scene.mesh {
            MeshSource::Lobules(spec) if spec.zonation.map == id => {
                "the zonation map of the lobules, the relative position between the walls: 0 at \
                 the portal walls, 1 at the central walls"
                    .to_string()
            }
            _ => format!("the map {id} of the scene"),
        };
        out.push(LocalProperty {
            name: id.to_string(),
            units: units.to_string(),
            description,
            location: Location::Point,
            values,
        });
    }
    out.extend(tables);
    if let Some(flow) = flow {
        for (k, (name, which)) in [
            (
                "permeability_along",
                "along the direction of the direction map, k_across + w (k_along - k_across)",
            ),
            ("permeability_across", "across the direction, k_across"),
        ]
        .into_iter()
        .enumerate()
        {
            out.push(LocalProperty {
                name: format!("perfusion.{name}"),
                units: "um^2".to_string(),
                description: format!(
                    "the principal permeability of the perfusion {which}: its mean over the cell"
                ),
                location: Location::Cell,
                values: flow.cell_permeability().iter().map(|p| p[k]).collect(),
            });
        }
    }
    Ok(out)
}

/// The mean of `values` (one per quadrature point of the local cells of `disc`) over each local
/// cell: `sum_q w_q v_q / sum_q w_q`.
fn cell_means(disc: &pde::Discretization, values: &[f64]) -> Vec<f64> {
    let q = disc.points_per_cell();
    values
        .chunks_exact(q)
        .zip(disc.quadrature_weights().chunks_exact(q))
        .map(|(v, w)| v.iter().zip(w).map(|(v, w)| v * w).sum::<f64>() / w.iter().sum::<f64>())
        .collect()
}

/// `mesh.volume`: the measure of each cell of `canonical` (um^2 or um^3).
pub(crate) fn volume(canonical: &CanonicalMesh) -> Property {
    let dim = canonical.dimension;
    let values = (0..canonical.cell_count())
        .map(|c| {
            let corners: Vec<&[f64]> = canonical
                .cell(c)
                .iter()
                .map(|&v| canonical.vertex(v as usize))
                .collect();
            let edge = |i: usize| -> Vec<f64> {
                (0..dim).map(|k| corners[i][k] - corners[0][k]).collect()
            };
            if dim == 2 {
                let (a, b) = (edge(1), edge(2));
                (a[0] * b[1] - a[1] * b[0]).abs() / 2.0
            } else {
                let (a, b, c) = (edge(1), edge(2), edge(3));
                let cross = [
                    a[1] * b[2] - a[2] * b[1],
                    a[2] * b[0] - a[0] * b[2],
                    a[0] * b[1] - a[1] * b[0],
                ];
                (cross[0] * c[0] + cross[1] * c[1] + cross[2] * c[2]).abs() / 6.0
            }
        })
        .collect();
    Property {
        name: "mesh.volume".to_string(),
        units: if dim == 2 { "um^2" } else { "um^3" }.to_string(),
        description: if dim == 2 {
            "the area of the cell"
        } else {
            "the volume of the cell"
        }
        .to_string(),
        location: Location::Cell,
        values,
    }
}

/// `mesh.porosity` of the mesh `mesh` generated for a `vessels` scene, on process 0, on the cells
/// of `canonical` (each the value of its coarse element); `None` without it.
pub(crate) fn mesh_porosity(mesh: &Mesh, canonical: &CanonicalMesh) -> Option<Property> {
    let (generated, MeshQuality::Tetrahedra(quality)) = mesh.generated()? else {
        return None;
    };
    quality.vessels.as_ref()?;
    let mesher::GeneratedMesh::Tetrahedra(tetrahedra) = generated else {
        return None;
    };
    let (_, porosity) = tetrahedra
        .cell_fields
        .iter()
        .find(|(name, _)| name == "porosity")?;
    Some(Property {
        name: "mesh.porosity".to_string(),
        units: "1".to_string(),
        description: "the fraction of the coarse element outside the vessel lumina the radius \
                      cutoff left in the tissue (the porosity of cells.vtu of voxstrata mesh); the \
                      solvers do not use it"
            .to_string(),
        location: Location::Cell,
        values: canonical
            .element
            .iter()
            .map(|&e| porosity[e as usize])
            .collect(),
    })
}
