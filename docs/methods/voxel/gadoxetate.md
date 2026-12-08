# The gadoxetate model

!!! info "Partly implemented"

    Implemented: the liver model of gadoxetate and its variant for the bile phase, the
    compartments of every voxel in litres from its size and its fractions, the cells' tolerance as
    a concentration ([Cell models](cells.md)), the contract of the bile phase (`study.bile`, the
    `phase` of a field, a cell link per phase, `cells.volumes.bile`; [The bile
    phase](../../contracts.md#the-bile-phase)) with its checks, and the transport in the
    conservative form with volume sources on the CPU and the GPU ([The implicit
    step](transport.md#the-implicit-step)). A run refuses a study with `bile` or a field of the
    bile phase, naming the missing step. To come, as designed on this page in the sections marked
    so: the biliary tree B in the graph with its lumen carved, the bile's pressure solve with the
    blood's matching sink, the fields of the bile phase with the excreted amount and the fluid
    balance, the cells coupled to the blood and the bile, the MRI and CT of the agent in bile, and
    the bile's permeability `k`, calibrated in Task 14 of the biliary phase's plan, which fills in
    its value.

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
did at the start and the excreted agent ends in the intestinal lumen, a compartment of no place.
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
<figcaption>The compartments of one voxel. The voxel's volume V = h³ holds the lumen of the
trees, (1 − θ) V, and the tissue, θ V; the tissue splits into the blood φ θ V, the hepatocytes
(1 − φ − β) θ V and the bile β θ V, which the model's Vext, Vli and Vbi are. The transporters
(indigo) move the agent between them. The litres are those of a voxel of h = 100 µm with
θ = 0.8 at φ = 0.15 and β = 0.005; the bile is drawn far wider than its share. Its field
ged_bile is to come.</figcaption>
</figure>

A voxel of edge \(h\) has the volume \(V = h^3\). Its tissue fraction \(\theta\) is the share
outside the lumen of the trees ([Volume fractions](geometry.md#volume-fractions)); the tissue holds
three phases, the blood of the sinusoids (the field's `porosity` \(\phi\), 0.15 in the gadoxetate
studies), the bile of the canaliculi (`bile.fraction` \(\beta\), 0.005 by default, 0 without bile)
and the hepatocytes, the rest:

| Phase | Volume (um^3) | Compartment of the model |
| --- | --- | --- |
| blood | \(V_{\mathrm{ext}} = \phi\, \theta\, V\) | `Vext` (`cells.volumes.blood`) |
| bile | \(V_{\mathrm{bi}} = \beta\, \theta\, V\) | `Vbi` (`cells.volumes.bile`) |
| hepatocytes | \(V_{\mathrm{li}} = (1 - \phi - \beta)\, \theta\, V\) | `Vli` (`cells.volumes.cells`) |
| lumen of the trees | \((1 - \theta)\, V\) | none: the vessel nodes' own |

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
\(\min(\phi, 1 - \phi - \beta)\), the same in every voxel, so the error control does not depend
on the voxel's size. The bile's share is left out of the minimum: \(\beta\) is 30 times below
\(\phi\) at the defaults and would tighten every state by that much, while the bile's
concentrations are already controlled to about \(3 \times 10^{-8}\) mM ([Cell
models](cells.md#the-ode-per-voxel)).

## The trees and the flows of fluid and agent

<figure class="vx-figure">
--8<-- "methods/voxel/fluid-and-agent.svg"
<figcaption>Where fluid and agent enter and leave. Blood with the agent enters at the A and P
roots and reaches the tissue's blood through the wells of the terminals; it leaves through the V
wells and the V root. The hepatocytes take the agent up (OATP1B1, OATP1B3), return some to the
blood (MRP3) and excrete it into the bile (MRP2). They secrete agent-free water from the blood into
the bile, which carries the agent through the B wells and the B tree to the B root, where it
leaves as the excreted amount. Dashed: to come.</figcaption>
</figure>

The vessel sets hold four trees: the arterial A and the portal P bring the blood, the venous V takes
it away, and the biliary B takes the bile away. The blood's perfusion ([Perfusion](perfusion.md))
runs through A, P and V; the bile's runs through B alone. Each tree meets the tissue at its
terminals, through a well per terminal in the trees mode, and the outside at its root, a
Dirichlet point at the root's pressure: `A_root` and `P_root` (from the vessel set unless the
study gives them), `V_root` and, to come, `B_root` (`bile.root_pressure_pa`).

| Tree | Phase | Fluid | Agent |
| --- | --- | --- | --- |
| A, P | blood | enters at the root, leaves at the terminals' wells | the inflow concentration at the root |
| V | blood | enters at the wells, leaves at the root | the venous outflow |
| B (to come) | bile | enters at the wells, leaves at the root | the excreted amount |

The agent passes from one phase to the other only through the hepatocytes: in from the blood by
OATP1B1 and OATP1B3, back by MRP3, on into the bile by MRP2. Water passes from the blood into the
bile by secretion, without the agent.

## The bile phase

!!! info "To come"

    The bile solve, the bile field and the blood's sink follow this design; the contract of
    `study.bile` and the transport with volume sources they build on are implemented.

The hepatocytes secrete bile fluid into the canaliculi at a constant rate \(s\) per volume of
tissue (`bile.secretion_per_s`). The bile flows through the bile phase by Darcy's law, with the
conductivity \(\sigma_b = k / \mu_b\) of the bile's permeability \(k\) (`bile.k`, um^2) and
viscosity \(\mu_b\) (`bile.viscosity`), to the terminals of B, and B carries it to its root. Its
pressure \(p_b\) solves

\[
-\nabla \cdot \left( \sigma_b\, \theta\, \nabla p_b \right) = s\, \theta
\]

in the tissue voxels, with B's nodes and Poiseuille edges at the bile's viscosity, wells at B's
terminals (the perfusion's well conductance with \(\sigma_b\)) and the root at `B_root`: the
perfusion's problem ([Perfusion](perfusion.md#the-model)) with a volume source in its right-hand
side, solved by the same conjugate gradient and preconditioner ([Linear solver](solver.md)). The
secreted water leaves the blood where it is secreted, so the blood's problem takes the matching
sink, \(-\nabla \cdot (\sigma\, \theta\, \nabla p) = q - s\, \theta\). The two solves are
independent given \(s\) and run one after the other.

A voxel secretes where the bile can leave: in every tissue voxel of a connected component of the
tissue that holds the ball of a B terminal. A component without one secretes nothing, its bile
problem would have no outlet; the summary reports the tissue volume left without secretion.

**Parameters.** The defaults and where they come from:

| Parameter | Key | Default | Derivation |
| --- | --- | --- | --- |
| bile fraction \(\beta\) | `bile.fraction` | 0.005 | the canalicular volume, about 0.4 % of the parenchyma in rat liver stereology ([Blouin et al. 1977](#references)), rounded up for the smallest ductules the tree does not resolve |
| secretion \(s\) | `bile.secretion_per_s` | 4.8e-6 1/s | 0.43 mL/min of bile (of which 0.27 canalicular) in fasting patients over a liver of about 1.5 kg: 0.43 / 1500 per min, about 0.3 uL/min per mL of tissue |
| viscosity \(\mu_b\) | `bile.viscosity` | 0.001 Pa s | about that of water |
| root pressure | `bile.root_pressure_pa` | 1000 Pa | about 10 cmH2O, held fixed at the outlet of the tree |
| permeability \(k\) | `bile.k` | calibrated in Task 14 | the highest bile pressure in set 10 near the canalicular secretory pressure, about 2 kPa (20 cmH2O), at the default secretion; one value for every set |

Until Task 14 makes the calibrated value the default, a study gives `k`. It is a property of the
tissue, calibrated once on set 10: a denser B tree then gives lower bile pressures, as it should.
The bile's mean residence time in the tissue is \(\beta / s\), about 1040 s, which is why the
studies of the hepatobiliary phase run 1800 s. The secretion is small against the blood: set 10's
block of about 200 cm^3 secretes at most 0.06 mL/min against its 0.20 L/min of blood, about
\(3 \times 10^{-4}\) of it.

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

## The coupling over a split step

<figure class="vx-figure">
--8<-- "methods/voxel/coupling-split-step.svg"
<figcaption>One split step from t to t + τ with both fields. The blood field ged (1) and the bile
field ged_bile (2) are transported over the first half step; the cell models then run over the
whole step in every voxel, closed, from the blood and the bile the transport left (3); the blood
field takes the rest of the conservation law's total and the bile field the model's ged_bi
exactly, and both finish the step (4, 5). Implemented today: the blood alone (1, 3, 4). Dashed:
to come.</figcaption>
</figure>

The cells and the transport are coupled by Strang splitting over a split step \(\tau\)
(`cells.split_step`, 5 s in the shipped studies; [Cell
models](cells.md#coupling-strang-splitting)): half a step of transport, the whole step of the
cell models, half a step of transport. Today one link couples the model's `ged_ext` to the
blood field `ged`. With the bile phase two links do: `ged_ext` to the blood field `ged` and
`ged_bi` to the bile field `ged_bile`; the two fields exchange nothing during transport, so the
split step transports each over its half step in turn.

During the cell step each voxel is closed: the model's linked species start from the fields'
amounts in the voxel, the other states where the voxel's last step left them, and the total of the
conservation law is taken in double before the step. After the integration and the projection
onto the law ([Conservation](cells.md#coupling-strang-splitting)) the two links take back
differently:

- **The bile species exactly.** The bile field's amount in the voxel becomes the model's `ged_bi`
  amount as it is: what MRP2 excreted over the step is what the bile field receives.
- **The blood species by the residual.** The blood takes the rest of the law's total, the total
  less the hepatocytes' and the bile's amounts, as with one link today: the projection's
  residual lands in the blood, and the voxel's sum of blood, hepatocytes and bile is the total
  before the step to the rounding of double.

So a voxel changes its amount of agent only by transport. The two links must lie in one
conservation law, which the variant's do (`ged_ext`, `ged`, `ged_bi`); the load of the cells will
refuse links in different laws.

## Balances

!!! info "To come"

    The summary's fluid balance and the agent balance over both phases come with the bile solve
    and field; today's balance of a blood field ([Conservation](transport.md#conservation)) is
    implemented.

**Fluid.** The blood enters at A and P and leaves at V and, as secretion, into the bile, which
leaves at B:

\[
Q_A + Q_P = Q_V + Q_B, \qquad Q_B = \sum_v s\, \theta_v\, V,
\]

the sum over the secreting voxels. Both hold to the solves' tolerance, relative \(10^{-9}\); the
summary reports the four root flows, the secretion and \((Q_A + Q_P - Q_V - Q_B) / (Q_A + Q_P)\).

**Agent.** The agent that entered at A and P since the start is in the blood, in the lumen of A,
P and V, in the hepatocytes, in the bile and in B's lumen, or has left at V or, as the excreted
amount, at B. With \(M = M_{\mathrm{blood}} + M_{\mathrm{lumen}} + M_{\mathrm{cells}} +
M_{\mathrm{bile}} + M_{\mathrm{B}}\) the amount in all of them, \(J\) the agent's flow at each
root and \(C\) the continuity amounts of the two fields
([Conservation](transport.md#conservation)),

\[
M(t) - M(0) = \int_0^t (J_A + J_P)\, dt' - \int_0^t (J_V + J_B)\, dt' + C,
\]

to \(10^{-12}\) relative in double, as today's balance of a blood field. The secretion books no
amount, its water carrying no agent. No concentration in any phase is negative.

## References

- Blouin A, Bolender RP, Weibel ER (1977). Distribution of organelles and membranes between
  hepatocytes and nonhepatocytes in the rat liver parenchyma: a stereological study. *J. Cell
  Biol.* 72(2):441-455. [doi:10.1083/jcb.72.2.441](https://doi.org/10.1083/jcb.72.2.441)
