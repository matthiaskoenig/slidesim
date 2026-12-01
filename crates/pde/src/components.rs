//! The connected components of the cells of a level of a mesh (cells joined through their
//! vertices, across processes), and the level with an overlap of one cell, through which both
//! they and the patches of the equilibrated fluxes ([`crate::fluxes`]) see the cells of other
//! processes.

use std::ops::Range;

use petsc::{Dm, Point, Sf};

use crate::agree::agree;
use crate::{PdeError, Result};

/// A level of a mesh (distributed without overlap) distributed again with an overlap of one cell
/// ([`Dm::distribute_overlap`]): every cell which shares a point with a cell of this process is
/// here too. On one process, the level itself.
pub(crate) struct Overlap {
    dm: Dm,
    /// From the points of the level (roots) to those of `dm` (leaves); `None` on one process.
    sf: Option<Sf>,
    /// The cells of the level.
    cells: Range<Point>,
    /// For each cell of `dm`, its index among the cells of the level if it is a cell of this
    /// process.
    local: Vec<Option<usize>>,
}

impl Overlap {
    /// The level `level` (a DM of a level of a mesh) with an overlap of one cell. Collective.
    ///
    /// Errors (on every process) where one process fails: the callers' next calls are
    /// collective.
    pub(crate) fn new(level: &Dm) -> Result<Overlap> {
        let comm = level.comm();
        let mine = || -> Result<_> { Ok((level.height_stratum(0)?, level.clone_mesh()?)) };
        let (cells, base) = agree(&comm, mine())?;
        let Some((dm, sf)) = base.distribute_overlap(1)? else {
            return Ok(Overlap {
                dm: base,
                sf: None,
                local: (0..cells.len()).map(Some).collect(),
                cells,
            });
        };
        let mine = || -> Result<_> {
            let overlap_cells = dm.height_stratum(0)?;
            let (_, graph) = sf.graph()?;
            let rank = comm.rank();
            let mut local = vec![None; overlap_cells.len()];
            for l in &graph {
                if l.rank == rank && overlap_cells.contains(&l.leaf) && cells.contains(&l.root) {
                    local[(l.leaf - overlap_cells.start) as usize] =
                        Some((l.root - cells.start) as usize);
                }
            }
            Ok(local)
        };
        let local = agree(&comm, mine())?;
        Ok(Overlap {
            dm,
            sf: Some(sf),
            cells,
            local,
        })
    }

    /// The level with the overlap.
    pub(crate) fn dm(&self) -> &Dm {
        &self.dm
    }

    /// For each cell of [`Overlap::dm`], its index among the cells of the level if it is a cell
    /// of this process.
    pub(crate) fn local(&self) -> &[Option<usize>] {
        &self.local
    }

    /// The level with the overlap, and for each of its cells its index among the cells of the
    /// level if it is a cell of this process.
    pub(crate) fn into_parts(self) -> (Dm, Vec<Option<usize>>) {
        (self.dm, self.local)
    }

    /// The values `values` of the cells of the level (one per cell, on every process) at the
    /// cells of [`Overlap::dm`], each from the process of the cell. Collective.
    ///
    /// Errors (on every process) [`PdeError::Unsupported`] where a process has not one value per
    /// cell.
    pub(crate) fn values(&self, values: &[f64]) -> Result<Vec<f64>> {
        let mine = || -> Result<_> {
            if values.len() != self.cells.len() {
                return Err(PdeError::Unsupported(format!(
                    "{} values for the {} cells of the level",
                    values.len(),
                    self.cells.len()
                )));
            }
            let Some(sf) = &self.sf else {
                return Ok(None);
            };
            let overlap_cells = self.dm.height_stratum(0)?;
            let (roots, graph) = sf.graph()?;
            let chart = graph
                .iter()
                .map(|l| l.leaf as usize + 1)
                .chain([overlap_cells.end as usize])
                .max()
                .unwrap_or(0);
            let mut root = vec![0.0; roots];
            root[self.cells.start as usize..self.cells.end as usize].copy_from_slice(values);
            Ok(Some((sf, root, chart, overlap_cells)))
        };
        let Some((sf, root, chart, overlap_cells)) = agree(&self.dm.comm(), mine())? else {
            return Ok(values.to_vec());
        };
        let mut leaf = vec![0.0; chart];
        sf.bcast(&root, &mut leaf)?;
        Ok(leaf[overlap_cells.start as usize..overlap_cells.end as usize].to_vec())
    }
}

/// For each cell of this process of the level `level` (a DM of a level of a mesh, distributed
/// without overlap): the connected component of cells joined through their vertices which it
/// belongs to (a part of a 3D mesh which touches the rest along an edge or at a vertex is of its
/// component; in 2D, where `mesh::Mesh::load` splits the vertices at which the boundary touches
/// itself, the same as through their edges), named by the smallest global number of its cells, and
/// whether a cell of the component is marked (`marked`, one per cell of this process). The same
/// on every process for the cells of a component, and for any number of processes. Collective.
///
/// Each process joins the cells of the level with an overlap of one cell ([`Overlap`]) which
/// share a vertex, and takes for its cells the smallest name and any mark of the cells joined to
/// them, the cells of other processes with the names and marks their processes have; until no
/// process changes a name or a mark (one round more than the longest chain of processes a
/// component passes through).
pub(crate) fn components(level: &Dm, marked: &[bool]) -> Result<Vec<(i64, bool)>> {
    let numbering = level.cell_numbering()?;
    // Global cell numbers are below 2^53: exact as f64, which the star forest broadcasts.
    let mut names: Vec<f64> = numbering.iter().map(|&n| n as f64).collect();
    let mut marks: Vec<f64> = marked.iter().map(|&m| f64::from(u8::from(m))).collect();
    let overlap = Overlap::new(level)?;
    let joined = joined_cells(overlap.dm())?;
    let groups = joined.iter().max().map_or(0, |&g| g + 1);
    loop {
        let overlap_names = overlap.values(&names)?;
        let overlap_marks = overlap.values(&marks)?;
        let mut group_name = vec![f64::INFINITY; groups];
        let mut group_mark = vec![0.0_f64; groups];
        for (c, &g) in joined.iter().enumerate() {
            group_name[g] = group_name[g].min(overlap_names[c]);
            group_mark[g] = group_mark[g].max(overlap_marks[c]);
        }
        let mut changed = false;
        for (c, &g) in joined.iter().enumerate() {
            if let Some(local) = overlap.local()[c] {
                changed |= names[local] != group_name[g] || marks[local] != group_mark[g];
                names[local] = group_name[g];
                marks[local] = group_mark[g];
            }
        }
        if level.comm().max_int(changed.into())? == 0 {
            break;
        }
    }
    Ok(names
        .iter()
        .zip(&marks)
        .map(|(&name, &mark)| (name as i64, mark > 0.0))
        .collect())
}

/// For each cell of `dm`, the group of the cells of `dm` joined to it through their vertices,
/// numbered from zero.
fn joined_cells(dm: &Dm) -> Result<Vec<usize>> {
    let cells = dm.height_stratum(0)?;
    let vertices = dm.depth_stratum(0)?;
    let mut parent: Vec<usize> = (0..cells.len()).collect();
    fn find(parent: &mut [usize], mut c: usize) -> usize {
        while parent[c] != c {
            parent[c] = parent[parent[c]];
            c = parent[c];
        }
        c
    }
    // Each cell joined to the first cell of each of its vertices.
    let mut first = vec![usize::MAX; vertices.len()];
    for (c, cell) in cells.clone().enumerate() {
        for point in dm.closure(cell)? {
            if !vertices.contains(&point) {
                continue;
            }
            let v = (point - vertices.start) as usize;
            if first[v] == usize::MAX {
                first[v] = c;
                continue;
            }
            let a = find(&mut parent, first[v]);
            let b = find(&mut parent, c);
            parent[a.max(b)] = a.min(b);
        }
    }
    let mut group = vec![usize::MAX; cells.len()];
    let mut groups = 0;
    let mut joined = Vec::with_capacity(cells.len());
    for c in 0..cells.len() {
        let root = find(&mut parent, c);
        if group[root] == usize::MAX {
            group[root] = groups;
            groups += 1;
        }
        joined.push(group[root]);
    }
    Ok(joined)
}

#[cfg(test)]
mod tests {
    use ceed::{Ceed, DEFAULT_RESOURCE};
    use mesh::Mesh;
    use mesher::{GeneratedMesh, TetMesh};
    use petsc::Petsc;

    use super::*;
    use crate::{Discretization, PdeError};

    /// A failure of one process before the broadcast of [`Overlap::values`] (process 1 gives one
    /// value too many) is the error of both processes, the same, and neither waits for the other:
    /// the other process does not enter the broadcast alone.
    #[test]
    fn overlap_error_agrees_on_2_processes() {
        const NAME: &str = "components::tests::overlap_error_agrees_on_2_processes";
        if test_support::ranks() == 1 {
            test_support::parallel(2, &[NAME]);
            return;
        }
        let p = Petsc::init(&[]).unwrap();
        let sides = ["left", "right", "bottom", "top", "front", "back"];
        let cube = TetMesh::kuhn_box([0.0; 3], [1.0; 3], [2; 3], "domain", sides);
        let generated = (p.comm().rank() == 0).then_some(GeneratedMesh::Tetrahedra(cube));
        let mesh = Mesh::from_generated(&p, generated.as_ref(), 0).unwrap();
        let disc = Discretization::new(&mesh, 0, &Ceed::new(DEFAULT_RESOURCE).unwrap(), 1).unwrap();
        let overlap = Overlap::new(disc.dm()).unwrap();
        let rank = p.comm().rank();
        let cells = disc.dm().height_stratum(0).unwrap().len();
        // Every process has cells of the 48 tetrahedra.
        let all = p.comm().sum_int(cells as petsc::sys::PetscInt).unwrap();
        assert!(cells > 0 && all == 48, "{cells} of {all}");
        let fine = overlap.values(&vec![1.0; cells]).unwrap();
        assert_eq!(fine.len(), overlap.local().len());
        assert!(fine.iter().all(|&v| v == 1.0));

        let e = overlap.values(&vec![1.0; cells + rank]).unwrap_err();
        let expected = p
            .comm()
            .max_int(if rank == 1 {
                cells as petsc::sys::PetscInt
            } else {
                0
            })
            .unwrap();
        let message = format!(
            "{} values for the {expected} cells of the level",
            expected + 1
        );
        assert!(
            matches!(&e, PdeError::Unsupported(m) if *m == message),
            "process {rank}: {e}"
        );
    }
}
