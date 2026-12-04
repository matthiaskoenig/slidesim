//! Optional libCEED edge kernels for the convex limiter and its Newton matrix.
//! PETSc owns the halo exchanges and COO insertion on the mesh communicator.

use std::{cell::RefCell, rc::Rc};

use ceed::{CVector, Ceed, ElemRestriction, EvalMode, FieldVector, MemType, Operator, QFunction};
use petsc::{AsVec, AsVecMut, Matrix, MemoryType, Vector};

use super::{Correction, Edges};
use crate::{Discretization, PdeError, Result, Transport, qfunctions as qf};

/// One COO destination shared by fields on a layout using the same AFC backend.
#[derive(Debug)]
pub(crate) struct Workspace {
    resource: String,
    ceed: Ceed,
    memory: MemType,
    coo: RefCell<Option<CVector>>,
}

impl Workspace {
    fn get(disc: &Discretization, resource: &str) -> Result<Rc<Self>> {
        let mut workspaces = disc.shared().afc_workspaces.borrow_mut();
        if let Some(workspace) = workspaces.iter().find(|w| w.resource == resource) {
            return Ok(Rc::clone(workspace));
        }
        let memory = match resource {
            "/gpu/cuda/ref" | "/gpu/cuda/shared" => MemType::Device,
            "/cpu/self/ref/serial" => MemType::Host,
            _ => {
                return Err(PdeError::Unsupported(format!(
                    "AFC resource {resource:?}: use /gpu/cuda/ref, /gpu/cuda/shared or /cpu/self/ref/serial"
                )));
            }
        };
        // libCEED and PETSc select their CUDA contexts independently. A single visible
        // device makes every borrowed device pointer accessible to both libraries.
        if memory == MemType::Device {
            let count = petsc::cuda_device_count()?;
            if count != 1 {
                return Err(PdeError::Unsupported(format!(
                    "CUDA AFC requires exactly one visible CUDA device per MPI rank, found {count}. Set CUDA_VISIBLE_DEVICES for each rank"
                )));
            }
        }
        let workspace = Rc::new(Self {
            resource: resource.into(),
            ceed: Ceed::new(resource)?,
            memory,
            coo: RefCell::default(),
        });
        workspaces.push(Rc::clone(&workspace));
        Ok(workspace)
    }
}

/// A restriction with one quadrature point per entry, its components adjacent.
fn packed(ceed: &Ceed, entries: usize, width: usize) -> Result<ElemRestriction> {
    Ok(ElemRestriction::strided_with(
        ceed,
        entries,
        1,
        width,
        entries * width,
        [1, 1, width],
    )?)
}

type Field<'a> = (&'a str, usize, &'a ElemRestriction, FieldVector<'a>);

/// Constructs an operator with the EVAL_NONE fields declared by the corresponding afc.h kernel.
fn operator(
    ceed: &Ceed,
    kernel: qf::Kernel,
    inputs: &[Field<'_>],
    outputs: &[Field<'_>],
    shifted: bool,
) -> Result<(Operator, QFunction)> {
    // SAFETY: the four callers supply the field order and widths from afc.h (or Values).
    // Only the two shifted Jacobian kernels read a context, a single scalar.
    let mut q = unsafe { QFunction::interior(ceed, 1, kernel.0, kernel.1) }?;
    for &(name, width, _, _) in inputs {
        q.add_input(name, width, EvalMode::None)?;
    }
    for &(name, width, _, _) in outputs {
        q.add_output(name, width, EvalMode::None)?;
    }
    if shifted {
        q.set_context(&[0.0])?;
    }
    let mut op = Operator::new(ceed, &q)?;
    for &(name, _, restriction, vector) in inputs.iter().chain(outputs) {
        op.set_field(name, Some(restriction), None, vector)?;
    }
    Ok((op, q))
}

#[derive(Debug)]
struct EdgeOps {
    flux: Operator,
    gather: Operator,
    jacobian: Operator,
    jacobian_q: QFunction,
    u: CVector,
    rate: CVector,
    coefficients: CVector,
    bounds_view: CVector,
    signed: CVector,
    branch: CVector,
}

impl EdgeOps {
    fn new(ceed: &Ceed, edges: &Edges) -> Result<Self> {
        let n = edges.node_count;
        let count = edges.len();
        let indices = |side: usize| {
            edges
                .ends
                .iter()
                .map(|ends| i32::try_from(ends[side]).expect("PETSc local node"))
                .collect::<Vec<_>>()
        };
        let [i, j] = [indices(0), indices(1)];
        let nodes = |width: usize, ids: &[i32]| -> Result<_> {
            Ok(ElemRestriction::new(
                ceed,
                count,
                1,
                width,
                n,
                width * n,
                ids,
            )?)
        };
        let [ui, uj, bi, bj] = [nodes(1, &i)?, nodes(1, &j)?, nodes(2, &i)?, nodes(2, &j)?];
        let one = packed(ceed, count, 1)?;
        let two = packed(ceed, count, 2)?;
        let four = packed(ceed, count, 4)?;
        let five = packed(ceed, count, 5)?;
        let mut coef = Vec::with_capacity(5 * count);
        for e in edges.iter() {
            coef.extend([e.mass, e.diffusion, e.low[0], e.low[1], e.lambda]);
        }
        let coef = CVector::from_slice(ceed, &coef)?;
        let bounds_view = CVector::new(ceed, 2 * n)?;
        let u = CVector::new(ceed, n)?;
        let rate = CVector::new(ceed, n)?;
        let signed = CVector::new(ceed, 2 * count)?;
        let branch = CVector::new(ceed, count)?;
        use FieldVector::{Active, Passive};
        let flux = operator(
            ceed,
            qf::CONVEX_FLUX,
            &[
                ("u_i", 1, &ui, Passive(&u)),
                ("u_j", 1, &uj, Passive(&u)),
                ("rate_i", 1, &ui, Passive(&rate)),
                ("rate_j", 1, &uj, Passive(&rate)),
                ("bounds_i", 2, &bi, Passive(&bounds_view)),
                ("bounds_j", 2, &bj, Passive(&bounds_view)),
                ("edge", 5, &five, Active),
            ],
            &[
                ("signed", 2, &two, Active),
                ("branch", 1, &one, Passive(&branch)),
            ],
            false,
        )?
        .0;
        // The deterministic restriction transpose sums the two signed entries of each edge
        // in edge order at each node, including ghosts. PETSc sums ranks separately.
        let ends: Vec<_> = i.into_iter().zip(j).flat_map(|(i, j)| [i, j]).collect();
        let into_nodes = ElemRestriction::new(ceed, 2 * count, 1, 1, 1, n, &ends)?;
        let sides = packed(ceed, 2 * count, 1)?;
        let gather = operator(
            ceed,
            qf::COPY,
            &[("signed", 1, &sides, Active)],
            &[("node", 1, &into_nodes, Active)],
            false,
        )?
        .0;
        let (jacobian, jacobian_q) = operator(
            ceed,
            qf::CONVEX_JACOBIAN,
            &[
                ("edge", 5, &five, Passive(&coef)),
                ("branch", 1, &one, Active),
            ],
            &[("block", 4, &four, Active)],
            true,
        )?;
        Ok(Self {
            flux,
            gather,
            jacobian,
            jacobian_q,
            u,
            rate,
            coefficients: coef,
            bounds_view,
            signed,
            branch,
        })
    }
}

#[derive(Debug)]
pub(crate) struct ConvexDevice {
    workspace: Rc<Workspace>,
    edges: Option<EdgeOps>,
    /// Global-to-local PETSc scatters are unchanged. Only the step bounds are staged on host.
    bounds: [CVector; 2],
    bounds_valid: [bool; 2],
    affine: Operator,
    affine_q: QFunction,
    /// Element steady entries followed by the local lumped diagonal.
    steady: CVector,
    element_entries: usize,
    sink_generation: Option<u64>,
    shift: Option<f64>,
}

impl ConvexDevice {
    pub(crate) fn new(
        resource: &str,
        disc: &Discretization,
        correction: &Correction,
        transport: &Transport,
        krylov: &Matrix,
    ) -> Result<Self> {
        let workspace = Workspace::get(disc, resource)?;
        if workspace.memory == MemType::Device && !krylov.supports_cuda_coo()? {
            return Err(PdeError::Unsupported(
                "CUDA AFC requires -mat_type aijcusparse".into(),
            ));
        }
        let ceed = &workspace.ceed;
        let n = correction.edges.node_count;
        let edges = (!correction.edges.ends.is_empty())
            .then(|| EdgeOps::new(ceed, &correction.edges))
            .transpose()?;
        let (steady, mass, element_entries) =
            transport.with_affine_terms(|s, m| -> Result<_> {
                let count = s.len();
                let mut s = s.to_vec();
                s.extend_from_slice(transport.lumped_entries());
                let mut m = m.to_vec();
                m.resize(s.len(), 0.0);
                Ok((
                    CVector::from_slice(ceed, &s)?,
                    CVector::from_slice(ceed, &m)?,
                    count,
                ))
            })??;
        let scalar = packed(ceed, steady.len(), 1)?;
        let (affine, affine_q) = operator(
            ceed,
            qf::AFFINE_JACOBIAN,
            &[
                ("steady", 1, &scalar, FieldVector::Active),
                ("mass", 1, &scalar, FieldVector::Passive(&mass)),
            ],
            &[("value", 1, &scalar, FieldVector::Active)],
            true,
        )?;
        let bounds = [CVector::new(ceed, 2 * n)?, CVector::new(ceed, 2 * n)?];
        Ok(Self {
            workspace,
            edges,
            bounds,
            bounds_valid: [false; 2],
            affine,
            affine_q,
            steady,
            element_entries,
            sink_generation: Some(0),
            shift: None,
        })
    }

    pub(crate) fn changed_bounds(&mut self) {
        self.bounds_valid = [false; 2];
    }

    pub(crate) fn fluxes(
        &mut self,
        correction: &Correction,
        u: &Vector,
        rate: &Vector,
        before: bool,
        out: &mut Vector,
    ) -> Result<()> {
        let Some(edges) = &mut self.edges else {
            out.set(0.0)?;
            return Ok(());
        };
        let index = usize::from(before);
        let bounds = &mut self.bounds[index];
        if !self.bounds_valid[index] {
            let [hi, lo] = if before {
                &correction.before
            } else {
                &correction.start
            };
            bounds.with_array_mut(|v| {
                let (max, min) = v.split_at_mut(hi.len());
                max.copy_from_slice(hi);
                min.copy_from_slice(lo);
                for (i, &essential) in correction.essential.iter().enumerate() {
                    if essential {
                        max[i] = f64::INFINITY;
                        min[i] = f64::NEG_INFINITY;
                    }
                }
            })?;
            self.bounds_valid[index] = true;
        }
        let memory = self.workspace.memory;
        // SAFETY: each passive view is read only, uses the verified memory location, and
        // is detached before PETSc releases its vector. Output storage is separate.
        let EdgeOps {
            flux,
            gather,
            u: u_view,
            rate: rate_view,
            coefficients,
            bounds_view,
            signed,
            ..
        } = edges;
        with_input(u_view, u, memory, || {
            with_input(rate_view, rate, memory, || {
                // Both endpoint restrictions have their own passive E-vector. The CUDA reference
                // backend shares a temporary E-vector between active input restrictions.
                bounds.with_raw_read(memory, |ptr, len| unsafe {
                    bounds_view.with_borrowed_raw_read(ptr, len, memory, || {
                        flux.apply(coefficients, signed)
                    })
                })???;
                Ok(())
            })
        })?;
        // SAFETY: the gather writes the complete local vector. The input stays borrowed until
        // the PETSc device fence has completed, and the two allocations are distinct.
        signed.with_raw_read(memory, |input, len| unsafe {
            out.with_raw_write(|output, n, location| -> Result<()> {
                check_location(memory, location, n)?;
                Ok(gather.apply_raw_arrays((input, len, memory), (output, n, memory))?)
            })
        })???;
        Ok(())
    }

    pub(crate) fn jacobian(
        &mut self,
        transport: &Transport,
        sink_generation: u64,
        matrix: &mut Matrix,
    ) -> Result<()> {
        let memory = self.workspace.memory;
        if self.sink_generation != Some(sink_generation) {
            self.steady.with_array_mut(|s| {
                s[self.element_entries..].copy_from_slice(transport.lumped_entries())
            })?;
            self.sink_generation = Some(sink_generation);
        }
        if self.shift != Some(transport.shift) {
            self.affine_q.set_context(&[transport.shift])?;
            if let Some(edges) = &mut self.edges {
                edges.jacobian_q.set_context(&[transport.shift])?;
            }
            self.shift = Some(transport.shift);
        }
        let prefix = self.steady.len();
        let suffix = self.edges.as_ref().map_or(0, |e| 4 * e.branch.len());
        let mut slot = self.workspace.coo.borrow_mut();
        if slot.as_ref().is_none_or(|v| v.len() != prefix + suffix) {
            *slot = Some(CVector::new(&self.workspace.ceed, prefix + suffix)?);
        }
        let coo = slot.as_mut().expect("allocated above");
        // SAFETY: the two immediate CEED operators write disjoint complete ranges of this
        // allocation on the same backend. A failed operation never submits the matrix.
        unsafe {
            coo.with_raw_write(memory, |dst, _| -> Result<()> {
                if prefix > 0 {
                    self.steady.with_raw_read(memory, |s, len| {
                        self.affine
                            .apply_raw_arrays((s, len, memory), (dst, prefix, memory))
                    })??;
                }
                if let Some(edges) = &mut self.edges {
                    edges.branch.with_raw_read(memory, |b, len| {
                        edges.jacobian.apply_raw_arrays(
                            (b, len, memory),
                            (dst.wrapping_add(prefix), suffix, memory),
                        )
                    })??;
                }
                Ok(())
            })??;
            // PETSc fences both sides of the CUDA COO insertion before releasing the borrow.
            coo.with_raw_read(memory, |v, len| {
                matrix.set_values_coo_raw(
                    v,
                    len,
                    match memory {
                        MemType::Host => MemoryType::Host,
                        MemType::Device => MemoryType::Cuda,
                    },
                )
            })??;
        }
        Ok(())
    }
}

fn check_location(memory: MemType, location: MemoryType, n: usize) -> Result<()> {
    if n > 0
        && !matches!(
            (memory, location),
            (MemType::Host, MemoryType::Host) | (MemType::Device, MemoryType::Cuda)
        )
    {
        return Err(PdeError::Unsupported(format!(
            "AFC backend uses {memory:?} memory but PETSc vector uses {location:?}; CUDA AFC requires -dm_vec_type cuda"
        )));
    }
    Ok(())
}

fn with_input(
    view: &mut CVector,
    vector: &Vector,
    memory: MemType,
    f: impl FnOnce() -> Result<()>,
) -> Result<()> {
    vector.with_raw_read(|ptr, len, location| -> Result<()> {
        check_location(memory, location, len)?;
        // SAFETY: `f` only reads this passive input and PETSc keeps it alive and fenced.
        unsafe { view.with_borrowed_raw_read(ptr, len, memory, f) }??;
        Ok(())
    })??;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::afc::{Linearization, Rooms, limit};

    #[test]
    fn flux_and_shifted_blocks_match_scalar_limiter() {
        let ceed = Ceed::new("/cpu/self/ref/serial").unwrap();
        let ends = vec![[0, 1], [1, 2], [2, 3], [3, 0], [1, 3]];
        let edges = Edges::from_parts(
            4,
            ends,
            vec![[1., -2.], [-1., 1.], [0., 0.], [1., -1.], [-1., 1.]],
            vec![0.5; 5],
        );
        let mut ops = EdgeOps::new(&ceed, &edges).unwrap();
        let mut blocks = CVector::new(&ceed, 4 * edges.len()).unwrap();
        let mut gathered = CVector::new(&ceed, 4).unwrap();
        let max = [1., 0.75, 0.5, 1.];
        let min = [0., 0.25, 0., 0.];
        let essential = [true, false, false, false];
        let mut bounds = [max, min].concat();
        bounds[0] = f64::INFINITY;
        bounds[4] = f64::NEG_INFINITY;
        let bounds = CVector::from_slice(&ceed, &bounds).unwrap();
        for u in [[0.; 4], [1., 0., 0.5, 0.75], [0.25, 0.5, 0.75, 0.]] {
            for rate in [[0.; 4], [1., 0.25, 0.5, 0.75], [2., -4., 8., -16.]] {
                ops.u.set_from_slice_padded(&u, &[]).unwrap();
                ops.rate.set_from_slice_padded(&rate, &[]).unwrap();
                bounds
                    .with_array(|b| ops.bounds_view.set_from_slice_padded(b, &[]))
                    .unwrap()
                    .unwrap();
                ops.flux.apply(&ops.coefficients, &mut ops.signed).unwrap();
                ops.gather.apply(&ops.signed, &mut gathered).unwrap();
                let rooms = Rooms {
                    u: &u,
                    u_t: &rate,
                    max: &max,
                    min: &min,
                    essential: &essential,
                };
                for shift in [0., 0.5, 4.] {
                    let mut expected = Vec::new();
                    let mut sum = [0.; 4];
                    for e in edges.iter() {
                        let (raw, room) = rooms.of(&e);
                        let (f, derivative) = limit(&e, raw, room);
                        let [i, j] = e.ends;
                        sum[i] += f;
                        sum[j] -= f;
                        let w = e.diffusion + shift * e.mass;
                        let [g, h] = match derivative {
                            Linearization::Fraction(a) => [a * w, -a * w],
                            Linearization::Room(pair) => pair,
                        };
                        expected.extend([w - g, -w - h, -w + g, w + h]);
                    }
                    ops.jacobian_q.set_context(&[shift]).unwrap();
                    ops.jacobian.apply(&ops.branch, &mut blocks).unwrap();
                    blocks.with_array(|v| assert_eq!(v, expected)).unwrap();
                    gathered.with_array(|v| assert_eq!(v, sum)).unwrap();
                }
            }
        }
    }
}
