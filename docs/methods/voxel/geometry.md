# Grid and geometry

!!! success "Implemented"

    The grid, the vessel graph and the volume fractions run today on the CPU (`crates/voxel`:
    `grid.rs`, `clip.rs`, `graph.rs`, `fractions.rs`), each rule below with its tests; the
    lobules of a lobules scene on their grid in `lobule.rs` (`crates/voxel/tests/lobule.rs`).

The geometry of a run is built once: the grid over the box of the scene, the trees of the vessel
set drawn into it as graphs of vessel pieces (the blood's of the A, P and V trees, the bile's of
the biliary tree B), and the share of every voxel that the lumen of all four trees fills. Nothing
of it changes during a run.

## The voxel grid

The scene gives a box, `bounds_um` (its lower corner \(\mathbf{x}_{\min}\) and its upper
corner), and the voxel edge \(h\) (`voxel_um`). The extent along each axis must be a whole
number of voxels: a box of 250 um at \(h = 100\) um is refused with both numbers named, never
rounded. The grid has \(n_x \times n_y \times n_z\) voxels; voxel \((i, j, k)\) spans
\(\mathbf{x}_{\min} + [i, i+1) \times [j, j+1) \times [k, k+1)\, h\), its centre is at
\(\mathbf{x}_{\min} + (i + \tfrac12, j + \tfrac12, k + \tfrac12)\, h\), and its linear index runs
x fastest:

\[
i + n_x \,(j + n_y\, k).
\]

The other pages name a voxel by this linear index alone, as \(i\) or \(j\).

A voxel owns its lower faces, so a point on an upper face of the box lies in no voxel. Every
per-voxel array of the engine (fractions, conductances, pressures, concentrations) is one
contiguous array in this order, a structure of arrays. A voxel's position in the whole grid is
64-bit: the block of 100 x 100 x 20 mm holds 1.6e9 voxels at 50 um and 2.5e10 at 20 um, past the
2^32 a 32-bit index holds. On a card a voxel's position inside the card's slab is 32-bit, so a
slab with its halo (a layer of each neighbouring slab) holds at most `u32::MAX` voxels
(`SLAB_VOXELS_MAX`); a partition that would cut a larger slab is refused naming the card and its
voxels, and on one card the whole grid is that card's slab
([across several cards](transport.md#across-several-cards)).

## The vessel trees as graphs of pieces

A vessel set is a directory of Arrow files, one per tree (`A`, `P`, `V`, `B`) and one of the
terminals (`T`), with positions in mm, a radius per segment and pressures and flows from the
generator ([the vessel files](../meshing.md#the-vessel-files)). A graph is drawn for some of the
trees, by the same rules below for each: the blood's graph holds A, P and V with the blood's
viscosity for its conductances, the bile's holds B alone with the bile's
([The gadoxetate model](gadoxetate.md#the-bile-phase)), each with the pieces, roots and terminals
of its own trees only. A tree's topology comes from its segment ends,
which meet where their coordinates are equal to the bit, and is oriented from the tree's root
breadth first. A cycle, a segment not reached from the root, or a terminal at no node of its
tree is an error naming the tree. The radius of a segment is its `radius_mm` where the file
gives one, else that of a cylinder of its volume and length.

<figure class="vx-figure">
--8<-- "methods/voxel/vessel-pieces.svg"
<figcaption>A segment from a root outside the box branches into two children that end at
terminals, drawn on a slice of the grid. Each segment is cut into one piece per voxel, and its
part outside the box into pieces no longer than a voxel, without a voxel (here one); a sliver
shorter than h/4 merges into its neighbour. Each piece is a node of the graph with a pressure
point at its midpoint, but the last piece of a segment has it at the segment's downstream end:
the bifurcation, or the terminal. Below: the edges along one path from the root to a terminal,
each spanning the parts of pieces between two pressure points; together they cover every piece
exactly once.</figcaption>
</figure>

### Clipping a segment against the voxels

A segment from \(\mathbf{a}\) to \(\mathbf{b}\) is the line \(\mathbf{x}(t) = \mathbf{a} +
t\,(\mathbf{b} - \mathbf{a})\), \(t \in [0, 1]\). It is first clipped to the box, the interval
\([t_{\text{in}}, t_{\text{out}}]\) where the line is inside all three slabs of the box, and then
traversed voxel by voxel with the algorithm of [Amanatides and Woo (1987)](#references): from the
voxel it is in, the line leaves across the face whose plane it reaches first,

\[
t_{\text{next}} = \min_{\xi:\, b_\xi \ne a_\xi}
\frac{x_{\min,\xi} + c_\xi\, h - a_\xi}{b_\xi - a_\xi},
\qquad c_\xi = \begin{cases} i_\xi + 1 & b_\xi > a_\xi, \\ i_\xi & b_\xi < a_\xi, \end{cases}
\]

over the axes \(\xi\), with \(i_\xi\) the voxel's index along \(\xi\) (the plane \(c_\xi\) is the
voxel's upper or lower face along \(\xi\)), and steps into the neighbour across that face. Each
voxel crossed gives a piece (its voxel, \(t_0\), \(t_1\)) of length \((t_1 - t_0)\, |\mathbf{b} -
\mathbf{a}|\); consecutive pieces share their ends, so the lengths add up to the length of the
segment in the box exactly (to rounding), and a crossing through an edge or a corner of a voxel,
where two or three planes are reached at once, gives no piece of length zero. The cost is one step
per voxel crossed, a few floating point operations each.

### Vessels outside the box

A tree's root may lie outside the box (the roots of set 10 lie about 5 mm outside the box of the
finite element study), and a tree may branch outside it and enter it several times (the arterial
tree of set 1000 enters its box three times through vessels its entries share). Every segment on a
path from the root to a part inside the box or to a terminal is kept: its pieces in the box, and
each part outside the box, before it, after it or the whole segment, as **pieces without a
voxel**: a part of length \(L\) is split into \(\lceil L / h \rceil\) equal pieces, none longer
than a voxel, so the vessels outside the box are resolved as those inside are, and a bolus front
entering through a 5 mm inlet is not smeared over one cell of the whole inlet. Such a piece is a
node like any other, with its length, radius, lumen volume \(\pi r^2 L\), pressure point and edges
(below); it exchanges with no tissue and fills no voxel. A segment that leaves the box and a later
one that comes back are pieces outside the box between pieces inside. The trees keep their true
resistance from the root to every terminal, the shared vessels carrying the summed flow of the
entries they feed. A terminal lies in the closed box, its faces included, so a terminal on a face
reached from outside the box (or along an upper face, which holds no voxel) ends pieces without a
voxel, and its well couples it to the tissue of its ball as any terminal. Segments that lead to no
part inside the box and to no terminal are left out, and so is the part of a segment beyond which
none follows: where a segment leaves the box for good, the tree in the box ends there, a dead end.
The 20 um windows of a later stage will feed such cut ends from a coarser run.

### Slivers

A line that cuts the corner of a voxel leaves a piece far shorter than the voxel. As a node of
its own such a sliver would hold a tiny lumen volume \(\pi r^2 L\) and, carrying the full flow of
its vessel, be a cell of the upwind graph that holds almost nothing and takes in many times its
volume in a step ([Transport](transport.md#the-upwind-graph-and-its-order)). A piece shorter than
\(h/4\)
therefore merges into the longer of its neighbours along the same segment, repeatedly, until
every piece is at least \(h/4\) or the segment is one piece. A part outside the box shorter than
\(h/4\) merges the same way, and a sliver inside the box may merge into a piece outside it. The
merged piece keeps the summed length, so the segment's length, resistance and volume stay exact;
it lies in the voxel of its midpoint, or in none where the midpoint lies outside the box. A
terminal within \(h/4\) of a face of the box whose segment enters from outside can so sit on a
node without a voxel: its well is built from the terminal point as every well
([Perfusion](perfusion.md)), so it couples to the tissue of its ball as any terminal. Pieces
never merge across the ends of segments, so only a whole segment shorter than \(h/4\) stays a
short node.

### Nodes, edges and pressure points

Every piece is a node \(n\) of the graph with its tree, its voxel (none outside the box), its
length \(L_n\), the radius \(r_n\) of its segment and its lumen volume \(V_n = \pi r_n^2 L_n\).
The graph is a forest, one tree per root (below): consecutive pieces of a segment are linked by an
edge, and the last piece of a segment is linked to the first piece of each segment it branches
into. There is no extra node at a bifurcation and no node of zero volume.

The flow along a vessel is Poiseuille's ([Sutera and Skalak 1993](#references)): a cylinder of
radius \(r\) and length \(L\) carries

\[
Q = G\, \Delta p, \qquad G = \frac{\pi r^4}{8 \mu L},
\]

for laminar, fully developed flow of a Newtonian fluid of viscosity \(\mu\) in a rigid tube. The
engine takes one viscosity for all vessels (2.4 mPa s in the studies); the lower apparent
viscosity of blood in the smallest vessels (the Fåhræus-Lindqvist effect) is not modelled, nor
are pulsatility and the compliance of the walls.

Each node carries one pressure, the pressure at its **pressure point**: the midpoint of the
piece, except for the last piece of a segment, whose pressure point is the segment's downstream
end (the bifurcation where its children leave, or its terminal point). An edge from node \(a\)
(towards the root) to node \(b\) spans the part of \(a\) beyond its pressure point and the part of
\(b\) before its own, in series:

\[
\frac{1}{G_{ab}} = \frac{8\mu}{\pi} \left( \frac{L^{\mathrm{d}}_a}{r_a^4}
+ \frac{L^{\mathrm{u}}_b}{r_b^4} \right),
\]

\[
L^{\mathrm{d}}_a = \begin{cases} 0 & a \text{ last of its segment,} \\ L_a / 2 & \text{else,}
\end{cases}
\]

\[
L^{\mathrm{u}}_b = \begin{cases} L_b & b \text{ last of its segment,} \\ L_b / 2 & \text{else,}
\end{cases}
\]

the part of \(a\) downstream of its pressure point and the part of \(b\) upstream of its own.

Along a segment this is two half pieces, or the half before the last piece and the whole last
piece; across a bifurcation it is only the child's first half piece (or the whole child where
it is a single piece), since the parent's pressure point already sits at the junction.

**Why the paths are exact.** Follow a path from a root to a terminal. Every piece that is not
the last of its segment contributes \(L/2\) to the edge into it and \(L/2\) to the edge out of
it; every last piece contributes \(L\) to the edge into it and nothing to the edges to the
children. Each piece is counted once and whole, so the resistance of the path, the reciprocal of
its conductance, is

\[
\frac{1}{G_{\text{path}}} = \sum_{\text{segments } s \text{ on the path}}
\frac{8 \mu\, L_s}{\pi\, r_s^4},
\]

the Poiseuille sum of its segments with their true lengths \(L_s\), at any voxel size and for any
direction of the vessels: a diagonal vessel has its true length, resistance, volume and transit
time, not that of a staircase of voxels. The branches of a bifurcation meet at the true junction.
Joining the pieces at their midpoints instead would join the children at the middle of the
parent's last piece and shift the shares of the flow at the bifurcations. And since a node per
piece is kept (no junction nodes), the graph stays a tree with a node of positive volume
everywhere, which the exact tree solve and the transport need. On set 10 at 1000 um, with every
terminal held at the pressure the vessel set stores for it and the tissue left out, each
terminal's share of its tree's flow equals the share of the generator's own graph solution to
1e-12.

**Roots.** A root is a Dirichlet point at the true root of the Arrow file, at the root pressure
(the study's `A_root`, `P_root`, `V_root`, or the root node pressure of the file). Each segment
leaving the root point has a root of its own: one per tree in the real sets, whose roots are
leaves, and one per branch where several segments leave the root point (the star trees of the
test fixture), so no branch's path runs through another's first piece. A root connects to the
first piece of its segment, its node, inside the box or outside it, through the part of that
piece up to its pressure point:

\[
\frac{1}{G_{\text{root}}} = \frac{8\mu}{\pi} \frac{L^{\mathrm{u}}_n}{r_n^4},
\]

its half, or all of it where it is also the last piece of its segment. The vessels outside the box
are nodes of their own, so the paths from the root are exact as everywhere. On set 10, whose trees
enter the box once each, the root's conductance and the edges up to the first piece inside the box
in series are the conductance the root had when it held the vessels outside the box itself, to
rounding: its flows are unchanged. The pressure is never interpolated: the root pressure applies
where the vessel set states it.

**Terminals.** A terminal of `T.arrow` sits on the last piece of the segment ending at its
point, whose pressure point is the terminal point. A terminal outside the box is an error
naming the tree and the point.

Set 10 measurements: the blood's graph of the three trees has 1,119 nodes at 1000 um and 2,769
at 400 um, for 33 terminals; 29 and 70 of them, the inlets of the trees before the box, lie
outside the box. The bile's graph of B has 394 nodes at 1000 um and 951 at 400 um, for 11
terminals; 12 and 30 of them lie outside the box.

## Volume fractions

The lumen fraction \(f_i\) of voxel \(i\) is the share of its 64 stratified samples, the centres
of the cells of a \(4 \times 4 \times 4\) subdivision of the voxel (the same on every run),
that lie inside the lumen of any vessel of the four trees, the bile ducts of B with the blood's
vessels of A, P and V. A vessel segment is a capsule: the points within its
radius of the segment between its ends. A sample is one bit of a 64-bit mask per voxel, the masks
of all capsules are joined by OR, so a point inside several capsules (two segments at their
joint) is counted once and the result does not depend on the order of the capsules or the
threads. Only the voxels in a capsule's bounding box are visited, and a voxel whose centre lies
farther inside or outside the capsule than its samples reach is decided without testing them.
The tissue fraction is

\[
\theta_i = 1 - f_i .
\]

The engine keeps of each voxel its count \(m_i\) of samples in the lumen, a byte, and nothing
else: \(f_i = m_i / 64\) and \(\theta_i = 1 - m_i / 64\), each a `float`, exact multiples of 1/64
the CPU and the GPU take alike from the counts.

The accuracy is that of 64 samples: a vessel of a radius of 3 voxels has its volume within
2.1 % at worst and 0.37 % on average (over the axis shifted against the samples), and a vessel
thinner than a voxel fills it by a coarser share. The fractions only carve the vessels' space out
of the tissue; the volume of the lumen itself is that of the graph, exact per piece. With
`carve_lumen` false (the beads mode, as the finite element study, which carves no lumen) every
voxel is tissue, \(\theta_i = 1\).

Set 10 measurements at 400 um: the lumen of A, P and V takes 12.2 cm^3 of the block's 200 cm^3.
B's lumen is 14.2 mm^3 in the graph and 12.9 mm^3 by the samples, of which 3.2 mm^3 lie inside
the blood's vessels it crosses, mostly the portal and venous ones (the generated trees of the set
do not avoid each other): carving B takes 9.7 mm^3 more from the tissue.

## Lobules

A scene of `format: "lobules"` has no vessel set: its geometry is that of the ideal lobules the
finite elements mesh (`crates/lobules`, the same signed distances), voxelized once
(`LobuleVoxels`).

**The grid.** It covers the box of the lobules from its lower corner (in 2D the box of the
corners widened by the portal radius, in 3D that of the portal tubes in x and y), \(\lceil
\text{extent} / h \rceil\) voxels per axis: unlike a voxels scene's, the box is rounded up to whole
voxels. A 2D scene is one voxel thick, \(z \in [0, h]\), the geometry the same at every height
and its amounts per unit thickness those over \(h\); a 3D slab of height \(H\) runs over \(z \in
[0, \lceil H / h \rceil h]\), its top layer partial where \(H\) is no whole number of voxels (the
75 um slab at 10 um: 8 layers, the top one half tissue).

**Tissue.** A voxel's tissue fraction is the share of its 64 samples (those of [Volume
fractions](#volume-fractions)) where the lobules' level set is above 0, off the veins and inside
the outer border, and in 3D at \(z \le H\); the rest is lumen, the vein's or outside. The level
set is a signed distance (or a lower bound of one, at the outer border), so a voxel whose centre
lies farther from its zero than the samples reach is decided by its centre alone. The 2D lobule
of radius 300 um at 5 um has 227 147 um^2 of tissue against the 227 072 of the hexagon less its
central disc and six thirds of its portal discs (+0.03 %).

**Held voxels.** A voxel whose centre lies inside a vein, its signed distance to the nearest
vessel wall below 0, is held at that wall's pressure and concentration, as a bead holds its
voxels ([beads mode](perfusion.md#beads-mode-the-finite-element-equivalent)): tag 1 in a portal
vein (`corner.tag`, where the blood enters, an inflow) and tag 2 in a central vein (`centre.tag`,
an outflow). In 3D the centre's height is taken within \([0, H]\), so a vein holds its column to
the top layer and the rounded cap of a tube holds nothing above \(H\).

**Wall faces.** A face between a free voxel \(v\) (some tissue, not held) and a held voxel
\(w\) crosses the wall between their centres. The distance \(d\) from \(v\)'s centre to the wall
along the face's axis is found by bisecting the signed distance to the vessel walls on the segment
between the two centres to \(10^{-6} h\), and

\[
\vartheta = \max(d / h,\ 1/8).
\]

The pressure and the concentration drop from \(v\)'s centre to the wall, through \(v\)'s tissue:
with \(t_v\) the tissue fraction of \(v\), the face's conductance is
\(\sigma h\, t_v / \vartheta\) in the perfusion and the diffusive conductance
\(D\, \phi\, h\, t_v / \vartheta\) in the transport, in place of the harmonic mean of the two
voxels' tissue fractions over the distance \(h\) between their centres (a held voxel deep in a
vein has no tissue, which would close the face). The floor of 1/8 bounds a face
at 8 times the conductance of a face between two voxels of the same tissue. A central vein's
faces carry the flow out and no diffusion, the finite elements' natural condition there. The wall
faces are kept sorted by the key \(6 v + k\) of the free voxel and the direction \(k\) to the held
one (\(-z, -y, -x, +x, +y, +z\)), the key of the transport's held links, by which the device's
plan finds a link's \(\vartheta\).

**Zonation.** A voxel's zonation is the lobules' relative position at its centre, 0 on the portal
walls and 1 on the central walls, as the finite elements sample the zonation map.

**Veins too thin for the grid.** Every vein must hold a voxel beside the tissue, or its wall would
hold no voxel and no blood would cross it there. A voxel edge too coarse for a vein (the portal
radius of 25 um at 60 um voxels) or a portal vein at a corner of the outer border cut to a sliver
is refused before any solve, naming each such vein's kind and centre and the voxel edge.

**Measured.** The 2D lobule of rings 0 at 5 um: 114 x 130 voxels, 136 wall faces; the SPT
study's pressures (390 Pa at the portal walls, 0 at the central) on its isotropic tissue drive a
portal inflow that leaves at the central vein to \(10^{-9}\) of it. The 75 um slab at 10 um: 60 x
65 x 8 voxels, 579 wall faces.

## References

- Amanatides J, Woo A (1987). A fast voxel traversal algorithm for ray tracing. In
  *Eurographics '87 Technical Papers*, Eurographics Association.
  [doi:10.2312/egtp.19871000](https://doi.org/10.2312/egtp.19871000)
- Sutera SP, Skalak R (1993). The history of Poiseuille's law. *Annu. Rev. Fluid Mech.*
  25:1-20.
  [doi:10.1146/annurev.fl.25.010193.000245](https://doi.org/10.1146/annurev.fl.25.010193.000245)
