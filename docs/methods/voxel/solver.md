# Linear solver

!!! success "Implemented on the CPU; the GPU is in progress"

    The conjugate gradient with the tree solve and the multigrid runs on the CPU in double
    precision, the reference (`crates/voxel/src/perfusion/{cpu,tree,multigrid}.rs`). The GPU
    path ([On the GPU](#on-the-gpu)) is being built: what that section describes is its design.

The [pressure system](perfusion.md#the-pressure-system) has two parts of very different shape: a
few million to a few billion tissue voxels on a regular grid, coupled by a 7-point stencil, and
up to about 1e7 vessel nodes on trees, coupled to the tissue only through the wells of the
terminals. The solver treats each part with the method that is exact or optimal for it and joins
them in a preconditioned conjugate gradient.

## Conjugate gradient

The matrix is symmetric and positive definite (on every part a bead or a root holds), so the
system is solved by the preconditioned conjugate gradient (PCG; [Saad 2003](#references), chapter
9) in double precision over the vector of the tissue voxels and the nodes. A voxel that is no
unknown is an identity row with a zero right-hand side. The iteration stops when both the
relative residual \(\|\mathbf{b} - A\mathbf{x}\| / \|\mathbf{b}\|\) and the imbalance of the
flows (in against out over the roots and beads) are at most 1e-10. The residual of the
recurrence drifts from the true residual over many iterations, so the true residual is computed
again where the recurrence's reaches the tolerance and every 50 iterations; the iteration stops
with an error naming the residual and the imbalance reached when the true residual has fallen by
less than a factor 0.9 over 50 iterations, or after 2000.

## The preconditioner

The preconditioner is one symmetric block Gauss-Seidel sweep over the two blocks, with an exact
solve of the node block and one multigrid V-cycle for the tissue block:

```mermaid
flowchart LR
  R["residual<br/>rₜ, rₙ"] --> T1["tree solve<br/>tissue held at 0"]
  T1 --> M["V-cycle<br/>on the tissue"]
  M --> T2["tree solve<br/>with the new tissue"]
  T2 --> Z["preconditioned<br/>residual zₜ, zₙ"]
```

In matrix form, with \(D = \operatorname{diag}(A_{nn}, M_t)\), \(M_t\) the V-cycle as an operator
on the tissue block and \(L\), \(U = L^T\) the off-diagonal blocks in the order nodes, tissue,
this applies

\[
M^{-1} = (D + U)^{-1}\, D\, (D + L)^{-1},
\]

the symmetric Gauss-Seidel (block SSOR at relaxation 1) of the two blocks: the forward sweep
solves the nodes, then the tissue; the backward sweep keeps the tissue's values (the last block
of the forward sweep) and solves the nodes again. \(M\) is symmetric because \(D\) is, and
positive definite when \(M_t\) is, which is what the conjugate gradient needs. In the beads mode there are no nodes
and the preconditioner is the V-cycle alone.

## The exact tree solve

The node block \(A_{nn}\) is the Laplacian of a forest plus a positive diagonal (the conductances
to the roots and, through the wells, to the tissue held fixed). Gaussian elimination from the
leaves to the roots creates no fill on a tree: once the children of a node are eliminated, its
equation couples it to its parent alone. With \(d_i\) the diagonal of node \(i\), \(g_{ic}\) the
conductance of the edge to its child \(c\) and \(b_i\) its right-hand side, the elimination runs
in breadth-first order reversed,

\[
\tilde d_i = d_i - \sum_{c} \frac{g_{ic}^2}{\tilde d_c}, \qquad
\tilde b_i = b_i + \sum_{c} \frac{g_{ic}\, \tilde b_c}{\tilde d_c},
\]

and the substitution from the top of each tree back to the leaves,

\[
x_{\text{top}} = \frac{\tilde b_{\text{top}}}{\tilde d_{\text{top}}}, \qquad
x_c = \frac{\tilde b_c + g_{ic}\, x_i}{\tilde d_c}.
\]

\(\tilde d_i - g_{i,\text{parent}}\) is the conductance of the subtree below \(i\) to its
Dirichlet points, so every pivot is positive. Both sweeps are \(O(n)\) and exact; it is the
algorithm [Hines (1984)](#references) gave for the cable equations of branched neurons. The
order and the pivots are fixed when the solver is built, so every solve repeats the same
operations. A part of the graph that neither a root nor a well holds has no determined pressure
and is an error naming the tree. The tree solve runs on the host in double precision: the trees
of the first project have at most about 1e7 nodes.

## The tissue multigrid

The tissue block is preconditioned by one V-cycle of a cell-centred geometric multigrid
([Trottenberg et al. 2001](#references); [Briggs et al. 2000](#references); for the cell-centred
variant [Mohr and Wienands 2004](#references)), on the voxel grid padded to a multiple of
\(2^\ell\) with cells that are no unknowns, \(\ell\) the fewest levels for which the coarsest has
at most 8 cells along each axis.

<figure class="vx-figure">
--8<-- "methods/voxel/multigrid.svg"
<figcaption>Coarsening by 2 along each axis. Left: a coarse cell is the block of 8 fine cells.
Right: the face between two coarse cells is made of 4 fine faces, and its conductance is half
their sum.</figcaption>
</figure>

**Transfer.** The restriction sums the residuals of the 8 children of a coarse cell; the
prolongation adds the coarse correction to each child, the transpose of the restriction.

**Coarse operators.** The coarse operator is discretized again rather than formed as the
Galerkin product: a coarse face's conductance is half the sum of the 4 fine faces on it,

\[
G^{2h} = \tfrac12 \sum_{4\ \text{fine faces}} G^{h},
\]

which for a constant conductivity gives \(2\sigma h = \sigma (2h)^2 / (2h)\), the conductance of
the coarse cells' distance. The Galerkin product with piecewise constant transfers would sum the 4
faces and give twice that, the known flaw of the simplest cell-centred transfers. A fine face
that is closed (a vessel's lumen) contributes nothing, so the coarse faces see the closures as
reduced conductance. The diagonal terms that couple to no other free voxel are restricted by what
they are: the wells, volume terms, as the sum of the 8 children's; the faces to bead voxels as
that sum at the first coarsening (where the bead voxels are cells of the finest level beside
the free ones) and as half the sum below it, as the faces are. Summed on every level they would
grow by 4 per level against the faces' 2, and the V-cycle would slow with the depth (residual
factors of 0.25, 0.38 and 0.49 per cycle on 32^3, 64^3 and 128^3 voxels held at two faces,
against 0.14, 0.16 and 0.17 with the rule above).

**Smoothing.** Red-black Gauss-Seidel, the cells of even \(i + j + k\) then those of odd: 2
sweeps (red, black, red, black) before the coarse correction and 2 in the reverse order after.
The coarsest level takes 101 half sweeps of alternating colours, red first and last. The
reversed order after the correction and the palindrome on the coarsest level make the V-cycle
from zero a symmetric operator, as the conjugate gradient requires. Each half sweep reads only
the other colour, so it runs in parallel without any dependence on the order of the threads.

**Convergence.** On a constant coefficient the V-cycle reduces the residual by a factor of about
0.14 per cycle (64^3 voxels), below the design's gate of 0.2. As a preconditioner its effect
shows in the iterations: the conjugate gradient needs 10 to 13 iterations on set 10 at 1000 and
at 400 um, whatever the voxel count ([Perfusion](perfusion.md#the-pressure-system)).

## Determinism

Two runs of the same build give the same bits, on any number of threads. Every reduction (dot
products, norms, flows) sums blocks of 4096 entries one after the other and adds the blocks'
sums in their order; every other operation is per entry, and each red-black half sweep writes
the new values of one colour from the other's into a scratch array. No reduction uses atomics.

## On the GPU

!!! warning "In progress"

    The CUDA path of the perfusion is being built (plan 1, Task 7); this section describes its
    design.

The kernels are plain CUDA C, compiled at run time by NVRTC with the floating type as a macro
(`REAL` is `float` or `double`) and cached on disk; the host drives them through `cudarc`, so no
CUDA toolkit is needed to build slidesim. On the GPU:

- the tissue vectors live on the device; the conjugate gradient runs in double precision, the
  V-cycle in `REAL`, single precision by default;
- the tree solve stays on the host in double precision; each iteration moves only the pressures
  of the well voxels between the device and the host;
- dot products use a two-pass reduction of a fixed shape, so a run gives the same bits on the
  same GPU;
- the memory a problem needs is computed from the grid before anything is allocated, and a
  problem too large for the device stops with the memory needed and free.

A single-precision preconditioner inside a double-precision Krylov iteration is a form of mixed
precision iterative refinement ([Göddeke et al. 2007](#references); [Carson and Higham
2018](#references)): the preconditioner only needs to approximate the inverse, so its precision
bounds the rate of convergence but not the accuracy, which the residual computed in double sets.
On an RTX 4090 single precision runs at 64 times the rate of double, and the V-cycle, which is
bound by memory bandwidth, moves half the bytes. The design's gates: the GPU in double precision
agrees with the CPU to 1e-10, in single precision it reaches the same residual of 1e-10.

## References

- Briggs WL, Henson VE, McCormick SF (2000). *A Multigrid Tutorial*, 2nd ed. SIAM.
  [doi:10.1137/1.9780898719505](https://doi.org/10.1137/1.9780898719505)
- Carson E, Higham NJ (2018). Accelerating the solution of linear systems by iterative
  refinement in three precisions. *SIAM J. Sci. Comput.* 40(2):A817-A847.
  [doi:10.1137/17M1140819](https://doi.org/10.1137/17M1140819)
- Göddeke D, Strzodka R, Turek S (2007). Performance and accuracy of hardware-oriented native-,
  emulated- and mixed-precision solvers in FEM simulations. *Int. J. Parallel Emergent Distrib.
  Syst.* 22(4):221-256.
  [doi:10.1080/17445760601122076](https://doi.org/10.1080/17445760601122076)
- Hines M (1984). Efficient computation of branched nerve equations. *Int. J. Bio-Med.
  Comput.* 15(1):69-76.
  [doi:10.1016/0020-7101(84)90008-4](https://doi.org/10.1016/0020-7101(84)90008-4)
- Mohr M, Wienands R (2004). Cell-centred multigrid revisited. *Comput. Vis. Sci.*
  7(3-4):129-140. [doi:10.1007/s00791-004-0137-0](https://doi.org/10.1007/s00791-004-0137-0)
- Saad Y (2003). *Iterative Methods for Sparse Linear Systems*, 2nd ed. SIAM.
  [doi:10.1137/1.9780898718003](https://doi.org/10.1137/1.9780898718003)
- Trottenberg U, Oosterlee CW, Schüller A (2001). *Multigrid*. Academic Press, San Diego.
  ISBN 978-0-12-701070-0.
