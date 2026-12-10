# The gadoxetate model

!!! info "Implemented"

    Implemented: the liver model of gadoxetate and its variant for the bile phase, the
    compartments of every voxel in litres from its size and its fractions, the cells' tolerance as
    a concentration ([Cell models](cells.md)), the contract of the bile phase (`study.bile`, the
    `phase` of a field, a cell link per phase, `cells.volumes.bile`; [The bile
    phase](../../contracts.md#the-bile-phase)) with its checks, and the transport in the
    conservative form with volume sources on the CPU and the GPU ([The implicit
    step](transport.md#the-implicit-step)), and the biliary tree B as a graph of its own with its
    lumen carved from the tissue in every scene of the trees mode ([Grid and
    geometry](geometry.md#the-vessel-trees-as-graphs-of-pieces)), the bile's pressure solve with
    the secretion and the blood's matching sink, the fields of the bile phase with the excreted
    amount at `B_root`, the summary of the bile and of the fluid balance, the cells coupled to
    the blood and the bile with the balance of the agent over both phases, and the observation of
    both phases: the MRI of the agent in the bile and in B's lumen, the hepatocytes' share
    shrunk by the bile's, and the region curves and images of the fields of the bile phase
    ([Observation](observation.md)), and the default of the bile's permeability `k`, calibrated
    so that the highest bile pressure in set 10 is 2 kPa ([The bile's
    permeability](perfusion.md#the-biles-permeability)), with the shipped study of the bile
    phase, `vessels_10_ged_trees_bile.study.json` ([Example
    studies](../../examples.md#gadoxetate-on-the-voxel-grid)).

Gadoxetate (Gd-EOB-DTPA) is a contrast agent of the liver's MRI that the hepatocytes take up from
the blood and excrete into the bile. Its signal over the first minutes shows the blood and the
uptake; the hepatobiliary phase, from about 20 minutes on, shows where the hepatocytes hold it and
how they hand it on to the bile. This page gathers what the voxel engine does with it: the cell
model in every voxel, the voxel's compartments, the bile as a phase of the tissue that flows to
the biliary tree, the coupling over a split step and the balances of fluid and agent.

## The model

`testdata/models/gdeobdtpa_liver.xml` is the liver model of the gadoxetate PBPK model of
[pkdb_models](https://github.com/matthiaskoenig/pkdb_models) (`gdeobdtpa`), the model of the
finite element study ([Example studies](../../examples.md#gadoxetate-through-the-tissue)). Its
time unit is the minute (a study gives `cells.time_unit_s` 60), its amounts mmol, its
concentrations mM. Its species, each in a compartment of litres:

| Species | Compartment | Default size | What it is |
| --- | --- | --- | --- |
| `ged_ext` | `Vext`, plasma | 1.5 L | gadoxetate in the blood of the tissue, the field `ged` |
| `ged` | `Vli`, liver | 1.5 L | gadoxetate in the hepatocytes |
| `ged_bi` | `Vbi`, bile | 1 L | gadoxetate in the bile |
| `ged_lumen` | `Vlumen`, intestinal lumen | 0.1 L | gadoxetate passed on from the bile |

Four transporters move it, each at a Michaelis-Menten rate proportional to the hepatocytes'
volume `Vli` (with the flag `f_metabolism` and an activity factor of 1 each, left out below), and
a fifth reaction passes the bile's agent on:

| Reaction | Transporter | From, to | Rate (mmol/min) |
| --- | --- | --- | --- |
| `GEDIM_OATP1B1` | OATP1B1, uptake | `ged_ext` to `ged` | \(V_{\mathrm{1B1}}\, V_{\mathrm{li}}\, f_u c_{\mathrm{ext}} / (f_u c_{\mathrm{ext}} + K_{\mathrm{1B1}})\) |
| `GEDIM_OATP1B3` | OATP1B3, uptake | `ged_ext` to `ged` | \(V_{\mathrm{1B3}}\, V_{\mathrm{li}}\, f_u c_{\mathrm{ext}} / (f_u c_{\mathrm{ext}} + K_{\mathrm{1B3}})\) |
| `GEDEX2PL` | MRP3, export to the plasma | `ged` to `ged_ext` | \(k_{3}\, V_{\mathrm{li}}\, c / (c + K_{3})\) |
| `GEDEX` | MRP2, excretion into the bile | `ged` to `ged_bi` | \(k_{2}\, V_{\mathrm{li}}\, c / (c + K_{2})\) |
| `GEDBIEX` | the bile's pass-through | `ged_bi` to `ged_lumen` | the rate of `GEDEX` |

with \(c_{\mathrm{ext}}\) and \(c\) the concentrations of `ged_ext` and `ged` and the parameters:

| Parameter | Symbol | Value |
| --- | --- | --- |
| `fu_ged`, the fraction unbound in the plasma | \(f_u\) | 0.9 |
| `GEDIM_OATP1B1_Vmax` | \(V_{\mathrm{1B1}}\) | 0.3622 mmol/(min L) |
| `GEDIM_OATP1B1_Km_ged` | \(K_{\mathrm{1B1}}\) | 1.17 mM |
| `GEDIM_OATP1B3_Vmax`, `f_OATP1B3_OATP1B1` times \(V_{\mathrm{1B1}}\) | \(V_{\mathrm{1B3}}\) | 0.6701 \(V_{\mathrm{1B1}}\) = 0.2427 mmol/(min L) |
| `GEDIM_OATP1B3_Km_ged` | \(K_{\mathrm{1B3}}\) | 0.532 mM |
| `GEDEX2PL_k` | \(k_{3}\) | 0.2199 mmol/(min L) |
| `GEDEX2PL_Km_ged` | \(K_{3}\) | 1.8 mM |
| `GEDEX_k` | \(k_{2}\) | 0.01747 mmol/(min L) |
| `GEDEX_Km_ged` | \(K_{2}\) | 1 mM |

The model carries an MRI signal of its own (`SI`, `SE` and the relaxation rates, assignment
rules); the voxel engine computes the MRI from the voxel's compartments instead
([Observation](observation.md)), with the model's relaxivity `r1_ged` (14.6 1/(mM s)) as the
default of the hepatocytes'.

**The variant of the bile phase.** In the plain model the bile is a fixed 1 L in every voxel
and `GEDBIEX` passes its gadoxetate on at the rate of MRP2, so the bile never holds more than it
did at the start and the excreted agent ends in the intestinal lumen, a compartment with no place
in the voxel.
With the bile as a phase of the tissue, the engine carries the excreted agent away itself, through
the bile's flow and the biliary tree. The variant `testdata/models/gdeobdtpa_liver_bile.xml`,
generated from the plain model by `scripts/models/bile_variant.py` (do not edit it by hand), drops
`GEDBIEX`, `ged_lumen` and `Vlumen` with their ports; its excreted gadoxetate stays in `ged_bi`,
and `ged_ext`, `ged` and `ged_bi` are one conservation law, \(V_{\mathrm{ext}}\,
c_{\mathrm{ext}} + V_{\mathrm{li}}\, c + V_{\mathrm{bi}}\, c_{\mathrm{bi}}\) constant in a closed
voxel. No reaction is switched off by a study: a study of the bile phase names the variant as its
model.

## The compartments of a voxel

<figure class="vx-figure">
--8<-- "methods/voxel/voxel-compartments.svg"
<figcaption>The compartments of one voxel. The voxel's volume V = h³ holds the lumen of the four
trees, (1 − θ) V, and the tissue, θ V; the tissue splits into the blood φ θ V, the
hepatocytes (1 − φ − β) θ V and the bile β θ V, which the model's Vext, Vli and Vbi are. The
transporters (indigo) move the agent between them. The litres are those of a voxel of
h = 100 µm with θ = 0.8 at φ = 0.15 and β = 0.005; the bile is drawn far wider than its share.
The bile holds the field ged_bile, the blood the field ged.</figcaption>
</figure>

A voxel of edge \(h\) has the volume \(V = h^3\). Its tissue fraction \(\theta\) is the share
outside the lumen of the trees, B's bile ducts with the blood's vessels ([Volume
fractions](geometry.md#volume-fractions)); the tissue holds
three phases, the blood of the sinusoids (the field's `porosity` \(\phi\), 0.15 in the gadoxetate
studies), the bile of the canaliculi (`bile.fraction` \(\beta\), 0.005 by default, 0 without bile)
and the hepatocytes, the rest:

| Phase | Volume (um^3) | Compartment of the model |
| --- | --- | --- |
| blood | \(V_{\mathrm{ext}} = \phi\, \theta\, V\) | `Vext` (`cells.volumes.blood`) |
| bile | \(V_{\mathrm{bi}} = \beta\, \theta\, V\) | `Vbi` (`cells.volumes.bile`) |
| hepatocytes | \(V_{\mathrm{li}} = (1 - \phi - \beta)\, \theta\, V\) | `Vli` (`cells.volumes.cells`) |
| lumen of the trees | \((1 - \theta)\, V\), B's share of it the bile's, the rest the blood's | none: the vessel nodes' own |

In litres these are the volumes in um^3 times \(10^{-15}\) L per um^3
(`voxel::cells::LITRES_PER_UM3`, the one conversion of the engine): at \(h = 100\) um and \(\theta =
0.8\), \(1.2 \times 10^{-10}\) L of blood, \(6.76 \times 10^{-10}\) L of hepatocytes and \(4 \times
10^{-12}\) L of bile. The engine gives the model its compartments in units of the voxel's volume,
the shares \(\phi\, \theta\), \(\beta\, \theta\) and \((1 - \phi - \beta)\, \theta\), which give
the concentrations of these litres because every rate of the model is proportional to `Vli`: the
load of a cell model checks from the form of its math that each rate is homogeneous of degree 1 in
its compartments' sizes and amounts, and refuses one that is not, naming it ([Cell
models](cells.md#the-ode-per-voxel)). A model amount times \(V \cdot 10^{-15}\) is in mmol, and
an amount of the engine in mM um^3 times \(10^{-15}\) too. In the plain model the bile and the
intestinal lumen keep their default litres in every voxel; with `cells.volumes.bile` the bile is
the voxel's \(\beta\, \theta\, V\).

**The tolerance as a concentration.** `cells.atol` is a concentration in mM. The integrator's
absolute tolerance, one number for every state of every voxel, is `cells.atol` times
\(\min(\phi, 1 - \phi - \beta)\), the same in every voxel, so the error control of the blood's,
the hepatocytes' and the bile's states does not depend on the voxel's size (that of a
compartment of a fixed size does: [Cell models](cells.md#the-ode-per-voxel)). The bile's share
is left out of the minimum: \(\beta\) is 30 times below \(\phi\) at the defaults and would
tighten every state by that much, while the bile's
concentrations are already controlled to about \(3 \times 10^{-8}\) mM at the shipped studies'
`cells.atol` of \(10^{-9}\) mM in a voxel all tissue ([Cell models](cells.md#the-ode-per-voxel)).

## The trees and the flows of fluid and agent

<figure class="vx-figure">
--8<-- "methods/voxel/fluid-and-agent.svg"
<figcaption>Where fluid and agent enter and leave. Blood with the agent enters at the A and P
roots and reaches the tissue's blood through the wells of the terminals; it leaves through the V
wells and the V root. The hepatocytes take the agent up (OATP1B1, OATP1B3), return some to the
blood (MRP3) and excrete it into the bile (MRP2). They secrete agent-free water from the blood into
the bile, which carries the agent through the B wells and the B tree to the B root, where it
leaves as the excreted amount. The B tree is a graph of its own with its lumen carved; the bile's
flow, the secretion, the hepatocytes' hand-over of the agent and the agent in the bile are
solved.</figcaption>
</figure>

The vessel sets hold four trees: the arterial A and the portal P bring the blood, the venous V takes
it away, and the biliary B takes the bile away. The blood's perfusion ([Perfusion](perfusion.md))
runs through A, P and V; the bile's runs through B alone. In the trees mode each phase has a
graph of the vessel pieces of its trees, drawn by the same rules: the blood's of A, P and V, the
bile's of B with the bile's viscosity for its conductances ([Grid and
geometry](geometry.md#the-vessel-trees-as-graphs-of-pieces)); the lumen of all four trees is
carved from the tissue (in set 10 at 400 um, B adds 9.7 mm^3 to the blood's 12.2 cm^3: [Volume
fractions](geometry.md#volume-fractions)). Each tree meets the tissue at its terminals,
through a well per terminal in the trees mode, and the outside at its root, a Dirichlet point at
the root's pressure: `A_root` and `P_root` (from the vessel set unless the study gives them),
`V_root` and `B_root` (`bile.root_pressure_pa`).

| Tree | Phase | Fluid | Agent |
| --- | --- | --- | --- |
| A, P | blood | enters at the root, leaves at the terminals' wells | the inflow concentration at the root |
| V | blood | enters at the wells, leaves at the root | the venous outflow |
| B | bile | enters at the wells, leaves at the root | the excreted amount |

The agent passes from one phase to the other only through the hepatocytes: in from the blood by
OATP1B1 and OATP1B3, back by MRP3, on into the bile by MRP2. Water passes from the blood into the
bile by secretion, without the agent.

## The bile phase

The hepatocytes secrete bile fluid into the canaliculi at a constant rate \(s\) per volume of
tissue (`bile.secretion_per_s`). The bile flows through the bile phase by Darcy's law, with the
conductivity \(\sigma_b = k / \mu_b\) of the bile's permeability \(k\) (`bile.k`, um^2) and
viscosity \(\mu_b\) (`bile.viscosity`), to the terminals of B, and B carries it to its root. Its
pressure \(p_b\) solves

\[
-\nabla \cdot \left( \sigma_b\, \theta\, \nabla p_b \right) = s\, \theta
\]

in the tissue voxels, with B's nodes and Poiseuille edges at the bile's viscosity, wells at B's
terminals (the perfusion's well conductance with \(\sigma_b\), in series with B's share of
`bile.terminal_conductance_total_um3_per_s_pa` if the study gives it) and the root at `B_root`: the
perfusion's problem ([Perfusion](perfusion.md#the-model)) with a volume source in its right-hand
side, solved by the same conjugate gradient and preconditioner ([Linear solver](solver.md)). The
secreted water leaves the blood where it is secreted, so the blood's problem takes the matching
sink, \(-\nabla \cdot (\sigma\, \theta\, \nabla p) = q - s\, \theta\). The two solves are
independent given \(s\) and run one after the other, the blood's first; on a CUDA device the
blood's transport flows are built before the bile's solve, which frees the blood's solve's arrays
for it ([Perfusion](perfusion.md#the-bile-phase)).

A voxel secretes where the bile can leave and the blood brings the water: in every tissue voxel
of a connected component of the tissue that holds both the ball of a B terminal and the ball of a
terminal of A, P or V. A component without both secretes nothing: its bile would have no outlet,
or its blood's sink no inlet. Its voxels are no unknowns of the bile's solve but at the balls of B
(elsewhere their bile pressure is NaN), and its blood loses no water. The summary reports the
tissue volume left without secretion (`perfusion.bile.dry_tissue_um3`).

**Parameters.** The defaults and where they come from:

| Key | Default | Derivation |
| --- | --- | --- |
| `bile.fraction`, \(\beta\) | 0.005 | the canalicular volume, about 0.4 % of the parenchyma in rat liver stereology ([Blouin et al. 1977](#references)), rounded up for the smallest ductules the tree does not resolve |
| `bile.secretion_per_s`, \(s\) | 4.8e-6 1/s | the bile flow of 0.43 ± 0.12 mL/min (0.27 ± 0.16 of it canalicular, by the clearance of mannitol) in fasting patients with a T-tube after cholecystectomy ([Boyer and Bloomer 1974](#references)) over a liver of about 1.5 kg (1561 g on average in adult men, [Molina and DiMaio 2012](#references)), a gram taken as a mL: 0.43 / 1500 per min, 4.8e-6 per s, about 0.3 uL/min per mL of tissue |
| `bile.viscosity`, \(\mu_b\) | 0.001 Pa s | hepatic bile from T-tubes, 0.92 ± 0.06 mPa s ([Jüngst et al. 2001](#references)) |
| `bile.root_pressure_pa` | 400 Pa | the pressure in the common bile duct of healthy volunteers, 3.0 ± 2.5 mmHg relative to the duodenum by endoscopic manometry ([Carr-Locke and Gregg 1981](#references)), held fixed at the outlet of the tree; see below |
| `bile.terminal_conductance_total_um3_per_s_pa` | none, the wells alone | the total conductance of the ductules below B's terminals that the tree does not resolve, by the rule of the blood's trees ([Trees mode](perfusion.md#trees-mode-terminals-as-wells)): each of B's \(T_B\) terminals takes the total over \(T_B\), in series with its well, so one total holds for vessel sets of any density; a total on a vessel set without a terminal of B is refused |
| `bile.k`, \(k\) | 0.0609 um^2 | calibrated so that the highest bile pressure of set 10 is the maximal secretory pressure of bile, 21.8 ± 1.1 cmH2O (2.1 kPa) in rats ([Cotting and Reichen 1989](#references)), rounded to 2 kPa (20 cmH2O), at the other defaults (the root at 400 Pa): 0.060932 um^2 at 100 um, 0.060937 at 200 um and 0.060941 at 400 um; in effect it sets the resistance of the openings of B's terminals, across which most of the drop to the root sits ([The bile's permeability](perfusion.md#the-biles-permeability)); one value for every set |

The secretion takes the whole bile flow, the ductules' share included, as the tissue's: the tree
resolves no ductules of its own. The root's 400 Pa is the 3.0 ± 2.5 mmHg that endoscopic
manometry measured in the common bile duct of healthy volunteers, relative to the duodenum
([Carr-Locke and Gregg 1981](#references)). The bile's problem has no other pressure boundary, so
the root's pressure shifts every bile pressure by the same amount and changes no flow. It does
set what `k` is calibrated for: the target of 2 kPa leaves a drop of 1.6 kPa from the highest bile
pressure to the root: 33 Pa of it in the tissue, which is close to one pressure, 1227 Pa across
the well of B's terminal nearest the highest pressure, from its ball to its node, and 340 Pa along
B's edges, which do not scale with \(k\) (they move a little as the flows among the terminals
shift: 328 Pa at \(k\) = 0.108). With the root at 1000 Pa the same target took \(k\) = 0.108
um^2.

The permeability is calibrated once on set 10 and used for every set. Since the drop sits across
the openings of B's terminals (the well conductance, [The bile's
permeability](perfusion.md#the-biles-permeability)), what it fixes is their resistance, and it
does not change with the voxel size: a set with more terminals of B puts less bile through each
and has lower bile pressures at the same \(k\), by the well model.
The bile's mean residence time in the tissue is \(\beta / s\), about 1040 s, which is why the
studies of the hepatobiliary phase run 1800 s. The shipped one,
`vessels_10_ged_trees_bile.study.json` ([Example
studies](../../examples.md#gadoxetate-on-the-voxel-grid)), keeps the cell studies' inflow, ged at
0.5 mM at A's and P's roots for the whole 1800 s: its aim is to show how ged distributes
in the tissue, between the blood, the hepatocytes and the bile, under a constant supply, not the
signal of a bolus as the plasma clears it. The secretion is small against the blood: 0.29
uL/min per mL of tissue against a perfusion of about 1 mL/min per mL, about \(3 \times 10^{-4}\)
of it (the finite element study puts 0.20 L/min through set 10's block of 200 cm^3, [Example
studies](../../examples.md#gadoxetate-through-the-tissue); the voxel engine's trees perfusion is
calibrated to about 1 mL/min per mL, [Calibration](perfusion.md#calibration)).

**The bile field.** A field of the bile phase (`phase` `bile`, such as `ged_bile`) is a transport
field on the bile: its storage \(\beta\, \theta\, V\), the bile solve's face flows and B's edge and
root flows, diffusion in the bile phase, the implicit upwind sweep of the blood's fields in the
order of the bile's flows, B's lumen as its nodes, and one boundary, the outflow at `B_root`,
which is the excreted amount. The secreted water carries no agent: it dilutes the bile, and the
blood it leaves concentrates by its share of the flow. The transport's conservative form with
volume sources, implemented, does both: a cell loses \(q_{\text{out}}\, u'\) with
\(q_{\text{out}} = q_{\text{in}} + Q_c\), \(Q_c = s\, \theta\, V\) in the bile and \(-s\, \theta\,
V\) in the blood, and without a source it is the step of before, bit for bit ([The implicit
step](transport.md#the-implicit-step)).

### The hepatobiliary runs

The shipped study of the hepatobiliary phase, gadoxetate at 0.5 mM at A's and P's roots for the
whole 1800 s, ran on vessel sets 10, 100 and 1000 in single precision (measured on 2026-12-08): set
10 at 200 um on an RTX 4090 of hu-gpu, beside the same study without the bile phase (no `bile`, no
`ged_bile` and the model `gdeobdtpa_liver.xml`), and sets 10, 100 and 1000 at 100 um on an A100
80 GB each through Slurm (`scripts/slurm/bile.list`, [On a Slurm
cluster](../../slurm.md#the-hepatobiliary-runs)), each set on its own trees with the calibrated
perfusion and the bile's defaults (one \(k\) for every set). Set 10000 ran at 100 um on 2026-12-10
with the shipped study's own images on two cards: an A100 80 GB (commit 59358bed, tag
`measured/set10000-a100`), every phase reading its well links from their compact table, on a node
whose CPUs other jobs oversubscribed, so its transport and total times do not compare with the other
rows (set 1000 took 3732 s in its transport on such a node that day, against 2077 s on 2026-12-08);
and an L40S of 48 GB (commit 2ff17baf, tag `measured/set10000-l40s`), on a node no other job used,
where the table would leave less than a tenth of the card free in the blood's solve and in the
steps, so those walked the bins of the wells' balls and the bile's solve read its table
([Transport](transport.md#on-the-gpu)). Both runs give the same results to the bit; the bins took
2.6 times the table's transport, the bile's sweep 3.1 times (19552 s against 6337 s), the blood's
1.6 times (5516 s against 3444 s). The other 100 um runs write fewer images than the shipped study
(`scripts/slurm/bile_100um.study.json`, [Store](store.md#the-pyramids)). Times in seconds, from
`summary.json`; the device's peak is the run's `the steps' peak on the device`; the store is `du -sb
result.zarr`:

| Run | Voxels | Device peak per voxel | Blood solve | Bile solve | Transport | Cells | Output | Total | Bile pressure | Excreted at 1800 s, of the net uptake | of the inflow | Store |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| set 10, 200 um | 2.5e7 | 185.3 B | 0.55 | 0.56 | 354.7 | 2.8 | 38.1 | 413.6 | 400 to 2001 Pa | 4.52 % | 0.750 % | 8.98 GB |
| set 10, 200 um, without bile | 2.5e7 | 100.8 B | 1.64 | | 173.2 | 2.8 | 14.2 | 201.6 | | | | 6.98 GB |
| set 10, 100 um | 2.0e8 | 184.8 B | 4.77 | 4.02 | 1517.8 | 23.5 | 405.4 | 2033.2 | 400 to 2001 Pa | 4.52 % | 0.749 % | 19.73 GB |
| set 100, 100 um | 2.0e8 | 185.5 B | 10.32 | 9.61 | 1530.4 | 24.0 | 527.5 | 2267.2 | 400 to 1002 Pa | 4.47 % | 0.715 % | 20.00 GB |
| set 1000, 100 um | 2.0e8 | 218.1 B | 5.28 | 4.92 | 2076.6 | 22.6 | 519.3 | 2699.0 | 400 to 819 Pa | 4.42 % | 0.715 % | 20.04 GB |
| set 10000, 100 um, A100 | 2.0e8 | 346.9 B | 26.04 | 14.89 | 9823.1 | 15.9 | 203.2 | 10357.7 | 400 to 804 Pa | 4.36 % | 0.705 % | 74.15 GB |
| set 10000, 100 um, L40S, the bins | 2.0e8 | 155.5 B | 38.62 | 20.92 | 25105.8 | 22.6 | 130.9 | 25613.8 | 400 to 804 Pa | 4.36 % | 0.705 % | 74.15 GB |

The excreted amount is `ged_bile.outflow.B_root`; the inflow is what entered through A's and P's
roots, the net uptake that less what left through A, P and V. At 1800 s the net uptake of set 10
at 100 um is where the agent went:

| Cells | Bile | Blood | Blood's lumen | B's lumen | Excreted |
| --- | --- | --- | --- | --- | --- |
| 86.0 % | 5.3 % | 2.7 % | 1.5 % | 0.1 % | 4.5 % |

Sets 100 and 1000 hold the same shares within a point (their blood's lumen 2.0 and 2.5 %, as
their trees have more vessels). The hepatocytes take up 86 % of what the liver keeps and pass it
on slowly: the excreted amount grows from 0.19 % of the inflow at 600 s to 0.48 % at 1200 s and
0.75 % at 1800 s, and the bile itself holds more than has left it, as its residence time
(\(\beta / s\), about 1040 s) says. The bile pressure falls with the number of B's terminals at
the one \(k\): its highest is 2001 Pa on set 10, at both voxel sizes, 1002 Pa on set 100, 819
Pa on set 1000 and 804 Pa on set 10000, the root at 400 Pa.

The gates of the runs:

- **Balance.** The fluid's balance \(Q_A + Q_P = Q_V + Q_B\) within the two solves' tolerances
  on every run (at most 2.0e-7 against 4.6e-7, on set 10000), and every field's balance residual
  at most 8.4e-11 in single precision.
- **Time.** The bile's solve takes at most the blood's: 0.56 against 0.55 s at 200 um, within the
  timings' noise (the run without bile took 1.64 s for the blood's), and 4.0 against 4.8 s, 9.6
  against 10.3 s, 4.9 against 5.3 s and 14.9 against 26.0 s at 100 um. The bile field takes about
  one more advected field: the bile run's transport is 181.5 s longer than that of the run without
  bile at 200 um, whose one field takes 172.65 s (the two fields step in one loop on the device, so
  each field's `timings.steps`, 176.90 and 176.89 s, splits their shared time and does not tell them
  apart).
- **Store.** At 100 um 19.7 to 20.0 GB per run with the images of `bile_100um.study.json`, within
  the 30 GB the long runs aim for; 74.15 GB for set 10000 with the shipped study's images.
- **Device memory.** Some 185 bytes per voxel on sets 10 and 100 (the spec's estimate was about
  180) and 218 on set 1000, 43.6 GB against the estimated 36 GB: set 1000's well links
  ([Transport](transport.md#in-a-run)). Set 10000 held 69.4 GB (346.9 bytes per voxel) with the
  compact tables of its 6.7e9 and 2.2e9 well links, 18 % of the card free.

## The coupling over a split step

<figure class="vx-figure">
--8<-- "methods/voxel/coupling-split-step.svg"
<figcaption>One split step from t to t + τ with both fields. The blood field ged (1) and the bile
field ged_bile (2) are transported over the first half step; the cell models then run over the
whole step in every voxel, closed, from the blood and the bile the transport left (3); the blood
field takes the rest of the conservation law's total and the bile field the model's ged_bi
exactly, and both finish the step (4, 5). Without a bile link the blood takes part alone (1, 3
and 4).</figcaption>
</figure>

The cells and the transport are coupled by Strang splitting over a split step \(\tau\)
(`cells.split_step`, 5 s in the shipped studies; [Cell
models](cells.md#coupling-strang-splitting)): half a step of transport, the whole step of the
cell models, half a step of transport. With the blood alone one link couples the model's
`ged_ext` to the blood field `ged`. With the bile phase two links do: `ged_ext` to the blood field
`ged` and `ged_bi` to the bile field `ged_bile` (`cells.species`, the field's phase deciding the
compartment of its species, `cells.volumes.blood` or `cells.volumes.bile`); the two fields
exchange nothing during transport, so the split step transports each over its half step in
turn.

During the cell step each voxel is closed: the model's linked species start from the fields'
amounts in the voxel, the other states where the voxel's last step left them, and the total of the
conservation law is taken in double before the step. After the integration and the projection
onto the law ([Conservation](cells.md#coupling-strang-splitting)) the two links take back
differently:

- **The bile species exactly.** The bile field's amount in the voxel becomes the model's `ged_bi`
  amount as it is, \(A_{\mathrm{bile}}' = H\, y_{\mathrm{ged\_bi}}\) (not below 0, the species set
  to 0 there before the projection, which leaves the linked species alone): what MRP2 excreted
  over the step is what the bile field receives.
- **The blood species by the residual.** The blood takes the rest of the law's total, the total
  less the hepatocytes' and the bile's amounts, as with one link today: the projection's
  residual lands in the blood, and the voxel's sum of blood, hepatocytes and bile is the total
  before the step to the rounding of double.

So a voxel changes its amount of agent only by transport. The two links must lie in one
conservation law, which the variant's do (`ged_ext`, `ged`, `ged_bi`); the load of the cells
refuses links in different laws, naming both species. On a CUDA device the kernel holds, per
voxel of the blood's field, the slot of the bile's field of the same voxel (4 bytes per voxel
more); in double it follows the CPU within 1e-10 (the test
`gpu_double_two_links_equal_the_cpu_to_1e_10`), and in `float` each voxel's pool of the law, its
blood and its bile with their registers and the hepatocytes' agent, moves by at most the rounding
of double over an hour (`two_links_in_float_drift_less_than_1e_6_per_hour`).

## Balances

**Fluid.** The blood enters at A and P and leaves at V and, as secretion, into the bile, which
leaves at B:

\[
Q_A + Q_P = Q_V + Q_B, \qquad Q_B = \sum_v s\, \theta_v\, V,
\]

the sum over the secreting voxels. Both hold to the solves' tolerances: the first, relative to
\(Q_A + Q_P\), within the sum of the blood's and the bile's imbalance tolerances (4.2e-9 in set 10
at 1000 um and 2.5e-8 at 400 um, growing with the voxels by the rounding of the blood's), the
second within the bile's. The summary reports the four root flows, the secretion,
\((Q_A + Q_P - Q_V - Q_B) / (Q_A + Q_P)\) and its bound (`perfusion.fluid`;
[Usage](../../usage.md)): in set 10 the secretion is 9.01e8 um^3/s, about 3e-4 of \(Q_A +
Q_P\), and the residual -6.4e-10 at 1000 um and 7.7e-9 at 400 um, the blood's own imbalance, at
any \(k\) (the bile's flows do not depend on it).

**Agent.** The agent that entered at A and P since the start is in the blood, in the lumen of A,
P and V, in the hepatocytes, in the bile and in B's lumen, or has left at V or, as the excreted
amount, at B. With \(M = M_{\mathrm{blood}} + M_{\mathrm{lumen}} + M_{\mathrm{cells}} +
M_{\mathrm{bile}} + M_{\mathrm{B}}\) the amount in all of them, \(J\) the agent's flow at each
root and \(C\) the continuity amounts of the two fields
([Conservation](transport.md#conservation)),

\[
M(t) - M(0) = \int_0^t (J_A + J_P)\, dt' - \int_0^t (J_V + J_B)\, dt' + C,
\]

to \(10^{-12}\) relative in double, as the balance of a blood field alone. The blood field's
`<id>.residual` is this balance with the cells linked to both fields (the bile field's amounts
counted in the units of the blood's by the law's coefficients, 1 for the variant's); the bile field
has no residual of its own, the cells moving agent into it, and its summary reports the blood
field's. The secretion books no amount, its water carrying no agent. No concentration in any phase
is negative. In set 10 with trees at 1000 um, `bile.k` 1e-3, the bolus and the variant over 300 s
in double the residual stays at 3.7e-16; the bile then holds 4.8e11 mM um^3 of the agent and
6.8e10 have left at B (the test `a_bile_study_with_cells_balances_to_1e_12`).

**Observation.** The MRI counts the agent wherever it is ([Observation](observation.md)): in the
blood, the lumen of A, P and V and the hepatocytes, whose share is \((1 - \phi - \beta)\, \theta\)
with the bile, and in the bile, \(\beta\, \theta\), and B's lumen, each at its own concentration and
with its own \(r_1\) (`r1.bile` and `r1.lumen` of the bile field's agent, by default gadoxetate's
\(r_1\) measured ex vivo in rat bile at 37 °C, 5.6 1/(mM s) at 1.41, 1.5 and 3 T and 4.3 at 7 T,
[Ziemian et al. 2021](#references); no \(r_1\) in human bile is measured). Bile is nearly free of
protein, so gadoxetate relaxes less in it than in blood (6.4 in rat blood at 3 T, 5.5 in human
whole blood, [Shen et al. 2015](#references)).
B's lumen is the bile's lumen map's, never the blood's, so a bile duct beside a portal vein shows
the bile's agent, not the blood's. A field of the bile phase has its region curves
(`region.<r>.<id>.amount.bile`, `.amount.lumen` and their means) and its images, which average a
block by the voxels' bile volume; the CT counts the fields of the blood alone. Of 2 mM in the bile
of a voxel of tissue 0.9, \(1/T_1\) gains \(5.6 \cdot 0.005 \cdot 0.9 \cdot 2 = 0.050\) 1/s at 3 T,
2.8 % of the tissue's own \(1/T_1\) (1.8 1/s).

## References

- Blouin A, Bolender RP, Weibel ER (1977). Distribution of organelles and membranes between
  hepatocytes and nonhepatocytes in the rat liver parenchyma: a stereological study. *J. Cell
  Biol.* 72(2):441-455. [doi:10.1083/jcb.72.2.441](https://doi.org/10.1083/jcb.72.2.441)
- Boyer JL, Bloomer JR (1974). Canalicular bile secretion in man: studies utilizing the biliary
  clearance of [14C]mannitol. *J. Clin. Invest.* 54(4):773-781.
  [doi:10.1172/JCI107817](https://doi.org/10.1172/JCI107817)
- Carr-Locke DL, Gregg JA (1981). Endoscopic manometry of pancreatic and biliary sphincter zones in
  man: basal results in healthy volunteers. *Dig. Dis. Sci.* 26(1):7-15.
  [doi:10.1007/BF01307970](https://doi.org/10.1007/BF01307970)
- Cotting J, Reichen J (1989). Bile salts and hydrodynamics of bile formation. *J. Hepatol.*
  8(1):13-21. [doi:10.1016/0168-8278(89)90156-6](https://doi.org/10.1016/0168-8278(89)90156-6)
- Jüngst D, Niemeyer A, Müller I, Zündt B, Meyer G, Wilhelmi M, del Pozo R (2001). Mucin and
  phospholipids determine viscosity of gallbladder bile in patients with gallstones. *World J.
  Gastroenterol.* 7(2):203-207. [doi:10.3748/wjg.v7.i2.203](https://doi.org/10.3748/wjg.v7.i2.203)
- Molina DK, DiMaio VJM (2012). Normal organ weights in men: part II, the brain, lungs, liver,
  spleen, and kidneys. *Am. J. Forensic Med. Pathol.* 33(4):368-372.
  [doi:10.1097/PAF.0b013e31823d29ad](https://doi.org/10.1097/PAF.0b013e31823d29ad)
- Shen Y, Goerner FL, Snyder C, Morelli JN, Hao D, Hu D, Li X, Runge VM (2015). T1 relaxivities
  of gadolinium-based magnetic resonance contrast agents in human whole blood at 1.5, 3, and 7 T.
  *Invest. Radiol.* 50(5):330-338.
  [doi:10.1097/RLI.0000000000000132](https://doi.org/10.1097/RLI.0000000000000132)
- Ziemian S, Green C, Sourbron S, Jost G, Schütz G, Hines C (2021). Ex vivo gadoxetate
  relaxivities in rat liver tissue and blood at five magnetic field strengths from 1.41 to 7 T.
  *NMR Biomed.* 34(1):e4401. [doi:10.1002/nbm.4401](https://doi.org/10.1002/nbm.4401)
