# Methods

voxstrata discretizes the fields with P1 finite elements on the triangles of a 2D mesh (a slideviz
mesh, or the ideal lobules) or the tetrahedra of a 3D mesh (3D lobules), applies its operators
matrix-free with libCEED or assembled from them, and integrates in time with PETSc. The cell
models run on the coarse elements of the same mesh, one model instance per element (a triangle
or a tetrahedron). One code path serves both dimensions: the dimension of the mesh selects the
QFunctions and the size of the data per quadrature point, and the measure of an element is an
area (um^2) in 2D and a volume (um^3) in 3D. Every piece is written once for all targets: the
same libCEED QFunctions run on the CPU backends now and are what libCEED's JIT compiles for GPUs
later.

| Layer | Component |
| --- | --- |
| Mesh | a gmsh mesh (triangles or tetrahedra), or tagged polygons or ideal lobules meshed by voxstrata (`spade` and Mmg; 3D lobules by Mmg's level-set mode), in PETSc DMPlex with its tags, partitioned by PT-Scotch, refined uniformly `mesh.refinements` times; the coarse mesh is the level of the cells, the finest the level of the fields |
| Maps | Zarr v3 rasters, each process reads the window over its cells, sampled bilinearly at the quadrature points of every level |
| Operators | libCEED QFunctions in C (`crates/pde/qfunctions/`): mass, tensor diffusion, advection, Darcy (the geometry, transport and velocity QFunctions one per dimension), with the reaction lumped and algebraic flux correction (monolithic convex limiting) for the transport; element restrictions and bases from the PETSc discretization, as Ratel and HONEE do |
| Time stepping | BDF2 of PETSc `TS`, fixed or adaptive steps |
| Solvers | CG for the Darcy pressure; Newton's method for the transport (the limiter makes it nonlinear) with GMRES, relative tolerance `solver.linear_rtol` (1e-10 by default) |
| Preconditioner | geometric multigrid (`PCMG`) over the refinement levels, the operator discretized again on every level, Chebyshev-Jacobi smoothers (the finest on the Newton Jacobian, its interval from a Gershgorin bound); on the coarse level LU on one process, algebraic multigrid (`PCGAMG`) on several |
| Cells | sbmlsim-core: the engine (CVODE) per element on native C model code, or the model with a Rosenbrock integrator as a libCEED QFunction over all elements of a process |
| Coupling | the driven coupling: the cells driven by the blood of the fields over each split step, the transport carrying their exchange as element sinks and sources, passes to the fixed point of the coefficients, the remainder given back exactly |

## A run in time

<svg class="sim-diagram" viewBox="0 10 684 186" xmlns="http://www.w3.org/2000/svg" role="img"
     aria-label="The pressure is solved once. Then each split step of length h steps the linked fields with the exchange of the cells as sinks and sources of each element, advances the cells driven by the blood of the fields over the step, and repeats both from t with new coefficients until they agree; the remainder is given back to the fields exactly.">
  <defs>
    <marker id="sd-arrow-m" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 0 L 10 5 L 0 10 z" fill="currentColor"/>
    </marker>
  </defs>
  <g class="sd-module">
    <rect x="8" y="56" width="116" height="56" rx="6"/>
  </g>
  <text x="66" y="80">pressure</text>
  <text class="sd-sub" x="66" y="97">once, at the start</text>
  <line x1="130" y1="84" x2="152" y2="84" marker-end="url(#sd-arrow-m)"/>
  <g class="sd-instance">
    <rect x="158" y="20" width="504" height="132" rx="10"/>
  </g>
  <text class="sd-title" x="410" y="40">one split step from t to t + h, to each output time</text>
  <g class="sd-module">
    <rect x="172" y="56" width="146" height="56" rx="6"/>
    <rect x="336" y="56" width="146" height="56" rx="6"/>
    <rect x="500" y="56" width="146" height="56" rx="6"/>
  </g>
  <text x="245" y="80">fields, h</text>
  <text class="sd-sub" x="245" y="97">cells as sinks, sources</text>
  <text x="409" y="80">cells, h</text>
  <text class="sd-sub" x="409" y="97">driven by the blood</text>
  <text x="573" y="80">remainder</text>
  <text class="sd-sub" x="573" y="97">given back exactly</text>
  <line x1="320" y1="84" x2="332" y2="84" marker-end="url(#sd-arrow-m)"/>
  <line x1="484" y1="84" x2="496" y2="84" marker-end="url(#sd-arrow-m)"/>
  <text class="sd-sub" x="410" y="136">without cells: the fields step alone, from output time to output time</text>
  <text class="sd-sub" x="410" y="180">fields and cells repeat from t with new coefficients until their exchanges agree (passes)</text>
</svg>

The pages of this section:

- [Meshing](meshing.md): tagged polygons to a graded mesh (constrained Delaunay triangulation,
  Mmg to the metric of a size field, the boundary frozen), the ideal lobules and their zonation.
- [Transport](transport.md): diffusion-reaction and advection of the fields, algebraic flux
  correction, BDF2, the multigrid, the mass balance.
- [Perfusion](perfusion.md): the Darcy pressure with an anisotropic permeability, and the
  conservative velocity from equilibrated facet fluxes (edges in 2D, triangles in 3D).
- [Cell models](cells.md): the engine, batched and kernel paths, the driven coupling and the
  exchange with the blood.
- [Regimes](regimes.md): capacity- and flow-limited uptake, the extraction of a lobule, and what
  the coupling does in each.
- [Perfusion parameters](../parameters/m2-perfusion-mouse.md): the literature parameters of the
  mouse liver lobule behind the perfusion studies.

## The voxel simulator

A second engine, without a mesh and without PETSc, runs perfusion and transport on a regular grid
of cubic voxels for whole vessel sets at the scale of an organ on GPUs: the vessel trees as graphs
of vessel pieces with their true lengths, the tissue as a porous medium, the terminals as wells,
and the cell models per voxel. Its pages introduce the method, its equations and their background,
and say per page what runs today and what is planned: [Voxel simulator](voxel/index.md).
