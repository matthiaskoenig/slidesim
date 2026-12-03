//! The mass balance of a [`crate::Problem`] at the end of a time step, from its discrete
//! equations.

use std::cell::RefCell;
use std::collections::BTreeSet;
use std::rc::Rc;
use std::sync::Arc;

use petsc::{InsertMode, Point, Vector};

use crate::afc::Edges;
use crate::discretization::BoundaryFacet;
use crate::operators::PointValues;
use crate::{Discretization, PointData, Result, SourceField, Terms, Transport};

/// The name of the entry of [`MassBalance::boundary`] for the facets of the boundary which no
/// tag marks.
pub const UNTAGGED: &str = "(untagged)";

/// The balance of the amount of substance `int phi c` of a field `c` (porosity `phi`) at the end of
/// a time step ([`crate::Problem::mass_balance`]) or over an interval of steps, each term its mean
/// rate there ([`crate::Problem::interval_balance`]), in mM*um^2/s (mM*um^3/s in 3D), from the
/// discrete equations of [`crate::Problem`]:
///
/// `storage_rate = source + sum(boundary totals) + exchange + positivity - advection_defect`,
///
/// up to the residuals of the linear solves.
///
/// Derivation: the discrete equations of algebraic flux correction (the low-order operator, the
/// lumped mass and reaction, and the limited antidiffusive fluxes, see `crate::afc`) hold for
/// every free dof. Their sum over all dofs, the constrained (Dirichlet) ones included, is that of
/// the Galerkin equations tested with `v = 1`: the artificial diffusion and the fluxes cancel
/// edge by edge (each enters its two nodes with opposite signs), the lumped terms have the sums
/// of the consistent ones, and `grad v = 0` takes diffusion out:
///
/// `int phi c_t + int phi k c + int u . grad c + int_Gamma_N (u . n)^- c - int phi f
///   - int_Gamma_q q = sum_D R_i`,
///
/// with `R_i` the residual of the equation of dof `i`, zero at the free dofs and the consistent
/// flux (the diffusive inflow, as tested with `v_i`) at the Dirichlet dofs `D`,
/// `int_Gamma_q q` the fluxes of the conditions, and `int_Gamma_N (u . n)^- c` the backflow
/// term over the facets of the boundary `Gamma_N` without Dirichlet condition (edges in 2D,
/// triangles in 3D)
/// ([`PointData::with_backflow`], `(u . n)^- = max(0, -u . n)`). Advection is in the
/// non-conservative form, so its boundary term is apart: with `int_Gamma (u . n) c` over the
/// boundary of the domain,
///
/// `int u . grad c = int_Gamma (u . n) c + advection_defect`,
///
/// which defines `advection_defect`. On `Gamma_N` the backflow term cancels the inflowing part
/// of `int (u . n) c`, which leaves the outflow `int_Gamma_N (u . n)^+ c`; on the Dirichlet
/// facets `Gamma_D` the advective flux `int (u . n) c` is whole, in and out. For a velocity
/// which conserves mass (`div u = 0` with a continuous normal component), as the conservative
/// velocity of a [`crate::Flow`] ([`crate::Flow::velocity`]), it is zero up to rounding; for
/// another velocity, as the primal Darcy velocity of P1 pressures with its jumps of `u . n`
/// between the cells, `advection_defect` is their effect, `sum_facets int [u . n] c`, reported,
/// not corrected. Hence the terms:
///
/// - `storage_rate`: `int phi c_t`, with `c_t` the time derivative of the BDF formula at the end
///   of the step (Dirichlet values are constant);
/// - `source`: `int phi (f - k c)`, the sources less the decay;
/// - `boundary`: the inflow through each tag, positive into the domain, as a
///   [`BoundaryInflow`] of an advective and a diffusive part, whose sum is the term of the
///   balance. A facet of the boundary counts for one tag: of the tags of the conditions of the
///   field the one listed last which marks it, else the first tag of facets of the mesh which
///   marks it, else [`UNTAGGED`]. The entries: the tags of the conditions in the order listed,
///   then the other tags of facets of the mesh which mark facets of the boundary, in the order of
///   the mesh, then [`UNTAGGED`] if there are facets of the boundary without tag;
/// - `advection_defect`: `int u . grad c - int_Gamma (u . n) c`;
/// - `exchange`: what cell models gave to the field (negative where they took it,
///   [`crate::Exchange`]): between the steps ([`crate::Problem::modify`]), and over the steps by
///   the sink and source of the element terms ([`crate::Problem::set_element_terms`]), over every
///   node of their elements; the substance the Dirichlet values resupplied at the same time (the
///   share of the terms and of the changes at their nodes, which they hold fixed) counts as
///   inflow through their tags ([`BoundaryInflow::resupply`]). At the end of a step
///   ([`crate::Problem::mass_balance`]) the rate of the element terms; over an interval
///   ([`crate::Problem::interval_balance`]) the amounts the changes booked and the terms carried;
/// - `positivity`: what setting values below zero within the tolerance of the solves to zero
///   added after the steps (see [`crate::Problem::step_to`]), integrated through the steps of
///   BDF2 after a change (whose history it changed, by a third of the step before at each step,
///   until the time integration starts afresh); zero only where no value was set since the last
///   restart:
///
/// `storage_rate = source + sum(boundary totals) + exchange + positivity - advection_defect`.
///
/// The flow through a facet of the boundary is that of the flow ([`crate::Flow::boundary_fluxes`]):
/// the flux of the conservative velocity of its cell, whose normal component is constant on the
/// facet and zero on a wall without flow, so no substance leaves there.
#[derive(Clone, Debug, PartialEq)]
pub struct MassBalance {
    pub storage_rate: f64,
    pub source: f64,
    pub boundary: Vec<BoundaryInflow>,
    pub advection_defect: f64,
    pub exchange: f64,
    pub positivity: f64,
}

/// The inflow through the facets of the boundary one tag counts for (see [`MassBalance`]), in
/// mM*um^2/s (mM*um^3/s in 3D), positive into the domain, as three parts:
///
/// - `advective`: minus the advective flux through the facets, `-int (u . n) c` on a facet a
///   Dirichlet tag marks (in and out), else `-int (u . n)^+ c` (the outflow; the backflow term
///   lets nothing in); zero without advection. With `u . n` constant on a facet and `c` linear,
///   `int (u . n) c = F mean(c)` for the flux `F` through the facet and the mean of `c` at its
///   vertices;
/// - `diffusive`: at a Dirichlet tag the consistent flux `sum R_i` over its dofs (a dof of
///   several Dirichlet tags counts for the one listed last, as its value does); at a flux tag
///   `int q` over its facets; zero elsewhere (free outflow: no diffusive flux);
/// - `resupply`: at a Dirichlet tag, what its fixed values resupplied when cell models changed
///   the field next to it or the element terms took from it or gave to it at its nodes (negative
///   where they took substance away, see [`crate::Exchange`]); zero elsewhere.
#[derive(Clone, Debug, PartialEq)]
pub struct BoundaryInflow {
    pub tag: String,
    pub advective: f64,
    pub diffusive: f64,
    pub resupply: f64,
}

impl BoundaryInflow {
    /// The inflow, `advective + diffusive + resupply`: the term of the balance.
    pub fn total(&self) -> f64 {
        self.advective + self.diffusive + self.resupply
    }
}

/// What the mass balance of a problem is built for: the parts which stay from step to step.
pub(crate) struct Setup<'a> {
    /// The finest level, with the Dirichlet tags essential.
    pub(crate) disc: &'a Discretization,
    /// The finest level without essential boundaries, with the local vectors of `disc`.
    pub(crate) free: &'a Discretization,
    /// The coefficients of the equation at the points of `disc`.
    pub(crate) data: &'a Rc<PointData>,
    /// The tags of the conditions of the field, in the order listed.
    pub(crate) conditions: &'a [String],
    /// The Dirichlet tags, in the order listed.
    pub(crate) dirichlet: &'a [&'a str],
    /// The flux tags and their fluxes, in the order listed.
    pub(crate) fluxes: &'a [(&'a str, f64)],
    /// The tags of facets of the mesh, in its order.
    pub(crate) facet_tags: &'a [String],
    /// The edges of the low-order operator of `disc`.
    pub(crate) edges: &'a Arc<Edges>,
    /// The flux out of the domain through each facet of the boundary of `disc`, sorted by facet
    /// ([`crate::Flow::boundary_fluxes`]); none without advection.
    pub(crate) boundary_fluxes: &'a [(Point, f64)],
}

/// The state of a problem at the end of a step, of which [`Balance::compute`] computes the mass
/// balance.
pub(crate) struct State<'a> {
    /// The source `f` and the porosity `phi` at the points.
    pub(crate) f: &'a [f64],
    pub(crate) porosity: &'a [f64],
    /// The solution with its Dirichlet values: a local vector of the finest level.
    pub(crate) c: &'a Vector,
    /// Its time derivative, zero at the Dirichlet dofs: a local vector of the finest level.
    pub(crate) c_t: &'a Vector,
    /// The limited antidiffusive fluxes, this process's share: a local vector of the finest
    /// level.
    pub(crate) fluxes: &'a Vector,
    /// The values of local vectors of the finest level at its quadrature points.
    pub(crate) values: &'a PointValues,
    /// The factor of the terms which do not depend on the state (the fluxes of the
    /// conditions): 1 for the balance at an instant, the length of the interval (s) for the
    /// integral over it, with `c`, `c_t`, `fluxes` and `f` integrals over it too.
    pub(crate) duration: f64,
}

/// The mass balance of a problem (see [`MassBalance`]) with what stays from step to step built
/// once: the operators on the finest level without essential boundaries, the loads of the flux
/// conditions, and the facets of the boundary by entry of [`MassBalance::boundary`].
#[derive(Debug)]
pub(crate) struct Balance {
    disc: Discretization,
    free: Discretization,
    data: Rc<PointData>,
    /// The steady terms and the mass term of the low-order operator on `free`.
    steady: Transport,
    mass: Transport,
    /// `int u . grad c`: the advection of the Galerkin form, without the other terms.
    advection: Transport,
    /// `int phi f v` on `free`.
    sources: RefCell<SourceField>,
    /// The load of the flux conditions on `free`, if any.
    load: Option<Vector>,
    /// The global vector of ones of `free`.
    ones: Vector,
    /// The Dirichlet tags, in the order listed.
    dirichlet: Vec<String>,
    /// The entries of [`MassBalance::boundary`]: the tags of the conditions, then the other
    /// tags of facets of the mesh, then [`UNTAGGED`].
    entries: Vec<String>,
    /// The number of entries of the conditions.
    num_conditions: usize,
    /// Whether an entry after those of the conditions marks a facet of the boundary (on any
    /// process).
    marked: Vec<bool>,
    /// The diffusive inflow of each flux condition, by entry.
    flux_inflows: Vec<(usize, f64)>,
    /// The facets of the boundary with a flux (none without advection).
    facets: Vec<FacetFlux>,
}

/// A facet of the boundary with the flow through it.
#[derive(Debug)]
struct FacetFlux {
    /// The entry of [`MassBalance::boundary`] the facet counts for.
    entry: usize,
    /// Whether a Dirichlet tag marks it: its advective flux counts in and out.
    dirichlet: bool,
    /// The entries of local vectors of its vertices, the first `count` (the dimension).
    vertices: [usize; 3],
    count: usize,
    /// The flux out of the domain through it.
    flux: f64,
}

/// The entries of [`MassBalance::boundary`] of a field and the entry each facet of the boundary
/// counts for (see [`MassBalance`]).
pub(crate) struct BoundaryEntries {
    /// The tags of the conditions, then the other tags of facets of the mesh, then [`UNTAGGED`].
    entries: Vec<String>,
    /// The number of entries of the conditions.
    num_conditions: usize,
    /// Whether an entry after those of the conditions marks a facet of the boundary (on any
    /// process).
    marked: Vec<bool>,
    /// Each facet of the boundary on this process and its entry.
    facets: Vec<(BoundaryFacet, usize)>,
}

impl BoundaryEntries {
    /// The entries of the field of the conditions `conditions` (tags, in the order listed) on
    /// `disc`, whose mesh has the tags of facets `facet_tags`. Collective.
    pub(crate) fn new(
        disc: &Discretization,
        conditions: &[String],
        facet_tags: &[String],
    ) -> Result<BoundaryEntries> {
        let mut entries: Vec<String> = Vec::new();
        for tag in conditions {
            if !entries.contains(tag) {
                entries.push(tag.clone());
            }
        }
        let num_conditions = entries.len();
        let others: Vec<&String> = facet_tags.iter().filter(|t| !entries.contains(t)).collect();
        let num_others = others.len();
        entries.extend(others.iter().map(|t| t.to_string()));
        entries.push(UNTAGGED.to_string());
        let condition_points = conditions
            .iter()
            .map(|tag| marked_points(disc, tag))
            .collect::<Result<Vec<_>>>()?;
        let other_points = others
            .iter()
            .map(|tag| marked_points(disc, tag))
            .collect::<Result<Vec<_>>>()?;
        let mut marks = vec![0; num_others + 1];
        let mut facets = Vec::new();
        for facet in disc.boundary_facets()? {
            let entry = match conditions
                .iter()
                .zip(&condition_points)
                .rev()
                .find(|(_, points)| points.contains(&facet.point))
            {
                Some((tag, _)) => entries.iter().position(|n| n == tag).expect("a condition"),
                None => {
                    let other = other_points
                        .iter()
                        .position(|points| points.contains(&facet.point))
                        .unwrap_or(num_others);
                    marks[other] = 1;
                    num_conditions + other
                }
            };
            facets.push((facet, entry));
        }
        let comm = disc.dm().comm();
        let marked = marks
            .iter()
            .map(|&m| Ok(comm.max_int(m)? > 0))
            .collect::<Result<Vec<_>>>()?;
        Ok(BoundaryEntries {
            entries,
            num_conditions,
            marked,
            facets,
        })
    }

    /// The tags of [`MassBalance::boundary`] of every balance, in its order: the tags of the
    /// conditions, then the other tags of facets of the mesh which mark facets of the boundary,
    /// then [`UNTAGGED`] if facets of the boundary have no tag. The same on every process.
    pub(crate) fn tags(&self) -> Vec<String> {
        let others = (self.entries.iter().enumerate().skip(self.num_conditions))
            .filter(|(entry, _)| self.marked[entry - self.num_conditions])
            .map(|(_, tag)| tag.clone());
        self.entries[..self.num_conditions]
            .iter()
            .cloned()
            .chain(others)
            .collect()
    }
}

/// The points the tag `tag` of the DM of `disc` marks, of any value.
fn marked_points(disc: &Discretization, tag: &str) -> Result<BTreeSet<Point>> {
    let dm = disc.dm();
    let mut points = BTreeSet::new();
    for value in dm.label_values(tag)? {
        points.extend(dm.stratum_points(tag, value)?);
    }
    Ok(points)
}

impl Balance {
    /// The mass balance of the problem of `setup`. Collective.
    pub(crate) fn new(setup: &Setup<'_>) -> Result<Balance> {
        let Setup {
            disc,
            free,
            data,
            conditions,
            dirichlet,
            fluxes,
            facet_tags,
            boundary_fluxes,
            edges: low_order,
        } = *setup;
        let mut ones = free.global_vector()?;
        ones.set(1.0)?;
        let load = if fluxes.is_empty() {
            None
        } else {
            Some(free.boundary_load(fluxes)?)
        };

        let BoundaryEntries {
            entries,
            num_conditions,
            marked,
            facets: entry_of,
        } = BoundaryEntries::new(disc, conditions, facet_tags)?;
        let mut flux_inflows = Vec::with_capacity(fluxes.len());
        for &flux in fluxes {
            let entry = entries
                .iter()
                .position(|n| n == flux.0)
                .expect("a condition");
            flux_inflows.push((entry, free.boundary_load(&[flux])?.dot(&ones)?));
        }
        let mut fixed = BTreeSet::new();
        for tag in dirichlet {
            fixed.extend(marked_points(disc, tag)?);
        }
        let mut facets = Vec::new();
        for (facet, entry) in entry_of {
            // Without advection, no facet has a flux.
            if let Ok(k) = boundary_fluxes.binary_search_by_key(&facet.point, |(p, _)| *p) {
                let mut vertices = [0; 3];
                vertices[..facet.vertices().len()].copy_from_slice(facet.vertices());
                facets.push(FacetFlux {
                    entry,
                    dirichlet: fixed.contains(&facet.point),
                    vertices,
                    count: facet.vertices().len(),
                    flux: boundary_fluxes[k].1,
                });
            }
        }
        // The velocity alone, for the advection of the Galerkin form.
        let n = disc.num_quadrature_points();
        let velocity = Rc::new(
            PointData::new(vec![0.0; n], vec![0.0; n], vec![[0.0; 6]; n])
                .with_velocity(data.velocity().to_vec()),
        );
        Ok(Balance {
            disc: disc.clone(),
            free: free.clone(),
            data: Rc::clone(data),
            steady: Transport::low_order_with(
                free,
                Rc::clone(data),
                Terms::Steady,
                Arc::clone(low_order),
            )?,
            mass: Transport::low_order_with(
                free,
                Rc::clone(data),
                Terms::Mass,
                Arc::clone(low_order),
            )?,
            advection: Transport::new(free, velocity, Terms::Steady)?,
            sources: RefCell::new(SourceField::new(free)?),
            load,
            ones,
            dirichlet: dirichlet.iter().map(|t| t.to_string()).collect(),
            entries,
            num_conditions,
            marked,
            flux_inflows,
            facets,
        })
    }

    /// The mass balance at `state` (see [`MassBalance`]). Collective.
    pub(crate) fn compute(&self, state: &State<'_>) -> Result<MassBalance> {
        let State {
            f,
            porosity,
            c,
            c_t,
            fluxes,
            values,
            duration,
        } = *state;
        let (disc, free, data) = (&self.disc, &self.free, &self.data);
        let comm = disc.dm().comm();
        let weights = disc.quadrature_weights();
        let mut c_q = vec![0.0; disc.num_quadrature_points()];
        values.apply(c, &mut c_q)?;
        let mut c_t_q = vec![0.0; disc.num_quadrature_points()];
        values.apply(c_t, &mut c_t_q)?;

        let storage: f64 = (weights.iter().zip(data.mass()).zip(&c_t_q))
            .map(|((w, m), c_t)| w * m * c_t)
            .sum();
        let source: f64 = (weights.iter().zip(f).zip(porosity))
            .zip(data.reaction().iter().zip(&c_q))
            .map(|(((w, f), phi), (r, c))| w * (phi * f - r * c))
            .sum();

        // The residual of the equations of every dof:
        // R = S_L c + M_L c_t - fluxes - int phi f v - load.
        let mut residual = free.global_vector()?;
        let mut work = free.global_vector()?;
        self.steady.apply_local(c, &mut residual)?;
        self.mass.apply_local(c_t, &mut work)?;
        residual.axpy(1.0, &work)?;
        {
            let mut sources = self.sources.borrow_mut();
            for ((s, f), phi) in sources.values_mut().iter_mut().zip(f).zip(porosity) {
                *s = phi * f;
            }
            sources.apply(&mut work)?;
        }
        residual.axpy(-1.0, &work)?;
        work.set(0.0)?;
        free.dm()
            .local_to_global(fluxes, InsertMode::Add, &mut work)?;
        residual.axpy(-1.0, &work)?;
        if let Some(load) = &self.load {
            residual.axpy(-duration, load)?;
        }
        let dirichlet: Vec<&str> = self.dirichlet.iter().map(String::as_str).collect();
        let dirichlet_inflows = disc.essential_sums(free, &residual, &dirichlet)?;

        // int u . grad c: the advection of the Galerkin form, tested with v = 1.
        self.advection.apply_local(c, &mut work)?;
        let advection = work.dot(&self.ones)?;

        // The advective outflow through each facet of the boundary, by entry, and
        // int_Gamma (u . n) c, in and out: the flux of the facet times the mean of c there.
        let mut outflow = vec![0.0; self.entries.len()];
        let mut through = 0.0;
        c.with_array(|c| {
            for facet in &self.facets {
                let vertices = &facet.vertices[..facet.count];
                let sum: f64 = vertices.iter().map(|&i| c[i]).sum();
                let flux = facet.flux * sum / facet.count as f64;
                through += flux;
                if facet.dirichlet || facet.flux > 0.0 {
                    outflow[facet.entry] += flux;
                }
            }
        })?;

        let storage_rate = comm.sum_real(storage)?;
        let source = comm.sum_real(source)?;
        let outflow = outflow
            .iter()
            .map(|&o| comm.sum_real(o))
            .collect::<petsc::Result<Vec<f64>>>()?;
        let mut boundary: Vec<BoundaryInflow> = self.entries[..self.num_conditions]
            .iter()
            .zip(&outflow)
            .map(|(tag, o)| BoundaryInflow {
                tag: tag.clone(),
                advective: -o,
                diffusive: 0.0,
                resupply: 0.0,
            })
            .collect();
        for &(entry, inflow) in &self.flux_inflows {
            boundary[entry].diffusive += duration * inflow;
        }
        for (tag, inflow) in self.dirichlet.iter().zip(&dirichlet_inflows) {
            let entry = self
                .entries
                .iter()
                .position(|n| n == tag)
                .expect("a condition");
            boundary[entry].diffusive += inflow;
        }
        for (entry, tag) in self.entries.iter().enumerate().skip(self.num_conditions) {
            if self.marked[entry - self.num_conditions] {
                boundary.push(BoundaryInflow {
                    tag: tag.clone(),
                    advective: -outflow[entry],
                    diffusive: 0.0,
                    resupply: 0.0,
                });
            }
        }
        Ok(MassBalance {
            storage_rate,
            source,
            boundary,
            advection_defect: advection - comm.sum_real(through)?,
            exchange: 0.0,
            positivity: 0.0,
        })
    }
}
