# Voxel biliary phase: bile secretion, bile flow and biliary excretion

Status: draft for the user's review, 2026-12-07. A project design. It extends the voxel engine
after scale-up B (cells, MRI and regions, PRs #46 to #52) and runs beside scale-up A (several
cards), whose partition-independent sums it keeps.

## Intent

The gadoxetate model moves the agent from blood into the hepatocytes and exports it into bile
(MRP2). Today the export goes nowhere in space: the model's bile and intestinal lumen are fixed
internal compartments of every voxel, so biliary excretion has no geometry, no delay and no
signal. The user wants the bile as a phase of the tissue: a small fraction of every tissue
voxel, into which the hepatocytes secrete bile fluid and the agent, which flows through the
canalicular network to the biliary tree, and which the tree carries out of the liver. Bile is
where most of the hepatocytes' gadoxetate goes, so the late phase of the MRI and the excretion
curves depend on it. The same work makes the model's compartment volumes physical (litres from
the voxel's size and fractions) and documents the gadoxetate model's coupling in one page with
figures.

## Goals

1. **The bile phase.** A volume fraction `beta` of every voxel's tissue (default 0.005, about the
   canalicular volume of 0.4 % of the parenchyma in rat liver stereology, Blouin, Bolender and
   Weibel 1977, rounded up for the smallest ductules the tree does not resolve). The voxel's
   tissue `theta V` splits into blood `phi theta V`, bile `beta theta V` and hepatocytes
   `(1 - phi - beta) theta V`.
2. **Bile secretion and flow.** The hepatocytes secrete bile fluid at a constant rate `s` per
   volume of tissue (default 4.8e-6 per s, about 0.3 uL/min per mL: 0.43 mL/min of bile, of
   which 0.27 canalicular, in fasting patients with a T-tube, Boyer and Bloomer 1974, over a
   liver of about 1.5 kg, 1561 g on average in adult men, Molina and DiMaio 2012; a gram taken
   as a mL). The fluid flows by Darcy's law (bile viscosity 0.001 Pa s; hepatic bile 0.92 mPa s,
   Jüngst et al. 2001) through the bile phase to the biliary tree B, which drains it at its
   root's fixed pressure (default 400 Pa: the common bile duct of healthy volunteers measures
   3.0 mmHg, about 400 Pa, above the duodenum, Carr-Locke and Gregg 1981; the user decided on
   2026-12-08 to take this measured value in place of the 1000 Pa first chosen, and the root's
   value shifts every bile pressure without changing a flow). The bile's
   pressure field is a second solve of the perfusion's kind: wells at B's terminals, Poiseuille
   edges in B, one Dirichlet root.
3. **Fluid balance.** The secreted water leaves the blood where it is secreted (a sink of equal
   volume in the blood phase's solve), so arterial plus portal inflow equals venous plus biliary
   outflow. The summary reports the four flows and the balance's residual.
4. **Agent in bile.** Every field may live in the blood phase (as today) or in the bile phase.
   The gadoxetate in bile is a field `ged_bile` of the bile phase: advected with the bile flow,
   diffusing in the bile phase, carried through B's lumen to its root, where it leaves as the
   excreted amount (a curve in the summary and the store).
5. **Cells with two coupled species.** The cell model's blood species (`ged_ext`) stays coupled to
   the blood field, and its bile species (`ged_bi`) couples to the bile field the same way: the
   bile field's local concentration is the model's bile concentration each split step, and the
   model's export over the split step is what the bile field receives. The coupling keeps every
   voxel closed: blood + hepatocytes + bile amounts change only by transport.
6. **Physical volumes.** The model's compartments take absolute volumes in its units (litres):
   `Vext = phi theta V`, `Vbi = beta theta V`, `Vli = (1 - phi - beta) theta V`, with `V = h^3`
   converted from um^3 (1 um^3 = 1e-15 L). Today they are dimensionless shares and `Vbi`,
   `Vlumen` keep the model's fixed 1 L and 0.1 L in every voxel. Amounts stay mM um^3 in the
   engine; the conversion sits in one place, the cells' initialization and the per-voxel
   parameters, and the methods page states it.
7. **Observation.** The bile field's images and region curves; the MRI counts the agent in bile
   with its share (`beta`), as it counts blood and hepatocytes; the excreted amount over time.
8. **The gadoxetate model page.** `docs/methods/voxel/gadoxetate.md`: the model's states,
   reactions and parameters; the voxel's three compartments and their volumes; the coupling of
   the blood field, the cells and the bile field over one split step; the trees A, P, V and B and
   where fluid and agent enter and leave; the balances. With SVG figures: the voxel's
   compartments, the coupling scheme, and the flow of fluid and agent from the A and P roots to
   the V and B roots.
9. **Runs.** Sets 10, 100 and 1000 at 100 um on one A100 80 GB and set 10 at 200 um on one
   RTX 4090, 1800 s (the hepatobiliary phase: the bile's mean residence time `beta / s` is about
   1040 s), outputs every 10 s (181 output times), single precision, with cells, MRI, regions and
   bile. Targets: the bile solve costs at most the blood solve's time, the bile field at most one
   more advected field's.
10. **Dense outputs that fit.** 181 output times at 100 um would take about 430 GB per run with
   today's store (every image at every level at every output time, about 2.4 GB per output
   time). The study chooses per output which images are written and from which level: for
   example every 10 s the blood and bile fields, the hepatocytes' agent and the MRI from level 1
   (a video at 200 um), and full resolution at a few chosen times. The target is at most about
   30 GB per run at 100 um. This lands before the long runs and serves every study, not only
   bile.

## Non-goals

- Secretion driven by the model (bile-acid-dependent flow, a secretion rate per hepatocyte from a
  model state): later; the rate is a constant of the study.
- Gallbladder, intestine, enterohepatic recirculation: the excreted amount leaves the model.
- Reabsorption from bile into hepatocytes or blood (cholehepatic shunt): not in the model.
- Several cards for the bile: scale-up A partitions the bile solve and field like the blood's
  once both exist; this design keeps their sums in A's brick and segment shape.

## Approaches

Three ways to take bile away were laid out to the user on 2026-12-07:

1. **A fixed concentration of 0 at B's terminals, diffusion only.** Simplest, no new solve. With
   11 B terminals in set 10 the agent must diffuse centimetres to a terminal: removal is limited
   by geometry the real liver does not have.
2. **A removal rate along the whole B tree, diffusion only.** Every voxel B passes through and its
   terminals' balls drain the bile with one transfer coefficient. No flow solve; no fluid
   balance for bile.
3. **Bile flow (chosen by the user).** The hepatocytes secrete fluid, Darcy flow in the bile
   phase carries it and the agent to B, B carries both to its root. A second pressure solve and an
   advected field in the bile phase; the fluid balance closes over all four trees.

The user chose 3: it is the physical picture (canalicular bile is driven by secretion), it gives a
bile fluid balance, and the engine already has every piece (the perfusion solve, wells, tree
lumens, advected fields), so the cost is a second instance of each, not a new method.

## Design

### Contracts

- `study.bile` (new, voxel engine only): `fraction` (beta, in (0, 1), default 0.005),
  `secretion_per_s` (s, > 0, default 4.8e-6), `viscosity` (Pa s, default 0.001), `k` (the bile
  phase's permeability, um^2, a calibrated default, below), `root_pressure_pa` (default 400, the measured value, the user's decision of 2026-12-08),
  `terminal_ball_um` (default the scene's), `terminal_conductance_total_um3_per_s_pa` (optional, a
  total over B's terminals as the blood's per-tree totals). Refused when the scene's vessel set
  has no B tree, with `terminals: beads`, or when `phi + beta >= 1`.
- `FieldSpec.phase`: `blood` (default) or `bile`. A bile field's `porosity` is the bile fraction
  (the field may not set its own); its `boundaries` take no Dirichlet inflow (bile has no
  inflow; the outflow is B's root, tag `B_root`).
- `cells.species`: one link per phase at most, `{species, field}`; the field's phase decides the
  model compartment it couples (`cells.volumes.blood`, `cells.volumes.bile`).
- `cells.volumes.bile`: the model's bile compartment (`Vbi`).
- The shipped gadoxetate model for spatial runs drops the pass-through `GEDBIEX` (bile to
  intestinal lumen at the MRP2 rate) and the lumen: a model variant
  `testdata/models/gdeobdtpa_liver_bile.xml`, documented on the model page, so no reaction is
  switched off by the study.
- Summary: `perfusion.roots` gains `B_root`; a `bile` section with the solve's iterations,
  residual, imbalance, the secretion total and the B root's outflow; the fluid balance
  `A + P - V - B - secretion-sink` and its relative residual. The transport totals gain
  `<field>.outflow.B_root` and the excreted amount.

### The bile solve

The bile pressure `p_b` solves `div(-sigma_b theta grad p_b) = s theta` in the tissue voxels
(`sigma_b = k / viscosity`), with the B tree's nodes and edges (Poiseuille with the bile's
viscosity), wells at B's terminals (the perfusion's well conductance with `sigma_b`), and the
root at `root_pressure_pa`. It is the perfusion's problem with a volume source in the right-hand
side: the solve (CG, the block Gauss-Seidel preconditioner with the exact tree solve and the
multigrid V-cycle) is reused, parametrised by the phase (conductivity, trees, roots, source). The
blood solve gets the matching sink `-s theta` per voxel. The two solves are independent given
`s` and run one after the other; each frees its solver's buffers before the next.

The permeability `k` is calibrated so the highest bile pressure in set 10 stays near the
canalicular secretory pressure (about 2 kPa, 20 cmH2O; the maximal secretory pressure of bile
in rats is 21.8 cmH2O, 2.1 kPa, Cotting and Reichen 1989) with the default secretion: a calibration
run per set is part of the work, and the default is the set 10 value with its derivation in the
contract docs, as the perfusion's `k_across` and terminal conductance totals have theirs.
With `B_root` at 400 Pa (the user's decision of 2026-12-08) the calibration on set 10 gives
`k` = 0.0609 um^2 (0.060932 at 100 um, 0.060937 at 200 um, 0.060941 at 400 um and 0.060934 at
1000 um, the table of perfusion.md); with
the 1000 Pa first chosen it gave 0.108.

### The bile field

A bile field is a transport field on the bile phase: storage `beta theta V`, the bile solve's
face flows and B's edge and root flows, diffusion `D beta h hmean(theta)` (the field's `diffusion`
coefficient, default the blood field's), the implicit upwind sweep of the blood fields, its own
sweep order from the bile flows. B's lumen is a part of the bile field's graph as A, P and V's are
of the blood field's. The outflow at `B_root` is booked as today's venous outflow is.

### Cells

The model's compartments get absolute volumes in litres from the voxel; the coupling keeps two
linked states: the blood species from the blood field (as today) and the bile species from the
bile field (the same rule: its amount is the bile field's amount in the voxel; after the cells'
split step the field takes what the model's export changed). The conservation laws of the model
must hold with both links (checked at load, as one link is today). The cells' memory per voxel
grows by the second link's register (4 bytes in single).

### Memory and time

The bile solve needs the perfusion solve's arrays again (about 92 bytes per voxel in single) but
not at the same time as the blood solve: the peak of the solves does not grow. The bile field
keeps its own flows and sweep order (about 44 bytes per cell) and its values, diffusive
conductances and register (28): about 72 bytes per voxel more in the steps. Set 1000 trees at 100
um with cells then needs about 180 bytes per voxel, 36 GB: one A100 80 GB at 100 um, one RTX 4090
at 200 um; scale-up A's cards take it to 100 um and below on the 4090s. Both numbers are
estimates; the build measures them and records them in the transport and usage pages.

### Balances and checks

- Fluid: `A + P = V + B`, reported: `|A + P - V - B| / (A + P)` within the sum of the blood's
  and the bile's imbalance tolerances, both relative to `A + P` (the bile's, relative to the
  secretion, times `secretion / (A + P)`; ruling R24, 2026-12-08:
  the blood's tolerance has the rounding floor `eps * S / inflow`, 4.1e-9 at 1000 um and growing
  with the voxels, so a fixed 1e-9 would hold by measurement, not by construction).
- Agent: blood + lumen + hepatocytes + bile + B lumen + excreted + venous outflow = inflow, to
  1e-12 relative in double, as today's balance.
- No negative concentration in any phase; double equals the CPU bit for bit; two runs give the
  same bits; every new sum over voxels is a brick sum (Task 5 of B) or a ball segment sum (A).

## Constraints

- Plain English in docs, comments and commits; never the em dash; no agent attribution.
- No backwards compatibility: `cells.species` and the volume link move, every consumer moves; the
  schemas regenerate through `cargo run -p contracts --example write-schemas`.
- Kernels plain CUDA C through NVRTC with `--fmad=false`; no float atomics.
- Our own libraries at their latest release (sbmlsim-core).

## Decided by the user

- Bile flow with secretion (approach 3), 2026-12-07.
- Bile runs of 1800 s with outputs every 10 s, 2026-12-07. Dense outputs stored efficiently
  (goal 10), asked for the same day for the comparison videos of the trees.
- Scale the arterial terminal conductance with the number of terminals (`5.45e7 * 11 / T_A`),
  2026-12-07. Superseded by the perfusion calibration (#57): a study gives each tree A, P, V
  and B one total conductance (`perfusion.terminal_conductance_total_um3_per_s_pa`,
  `bile.terminal_conductance_total_um3_per_s_pa`), which the engine divides by the tree's
  terminal count, so the same totals serve sets 10 to 10000; the bile studies take the
  calibrated totals.

## Calls made in this design (the user may correct)

- `beta` default 0.005; `s` default 4.8e-6 per s; `B_root` 1000 Pa, corrected by the user on
  2026-12-08 to 400 Pa, the measured value; bile viscosity 0.001 Pa s; `k` calibrated for a
  highest bile pressure of about 2 kPa, 0.0609 um^2 with the root at 400 Pa.
- Secreted water taken from the blood where it is secreted, so the fluid balance closes.
- A model variant without the bile-to-lumen pass-through, not a study switch.
- One coupled species per phase.
- The MRI counts the agent in bile.

## Settled after the builder check

- **The root's pressure and the shipped study's inflow (the user, 2026-12-08).** `B_root` is
  400 Pa, the pressure measured in the common bile duct of healthy volunteers (Carr-Locke and
  Gregg 1981), and `k` is calibrated against it: 0.0609 um^2. The shipped bile study keeps the
  cell studies' constant inflow, ged at 0.5 mM at A's and P's roots for the whole 1800 s, not a
  bolus: its aim is to show how ged distributes in the tissue, between the blood, the
  hepatocytes and the bile, under a constant supply.
- **The bile's r1 (the user, 2026-12-09).** The MRI's r1 of gadoxetate in the bile defaults to
  its r1 measured ex vivo in rat bile at 37 C (Ziemian et al. 2021, Table 2): 5.6 L/(mmol s) at
  1.41, 1.5 and 3 T, 4.3 at 7 T, the strengths of the protocol's `field_t`. It was the blood's
  table at `field_t` before (6.4 at 3 T). At 4.7 T, where it is not measured, the study gives
  `r1.bile`; a study's own `r1.bile` always wins. Bile is nearly free of protein, so gadoxetate is
  unbound in it: its r1 equals the urine's and the water's. No r1 in human bile is measured; its
  plausible range is 4.5 to 6. Human whole blood has 7.2 at 1.5 T and 5.5 at 3 T (Shen et al.
  2015).

- **Transport with volume sources (both phases).** The implicit upwind step today assumes each
  cell's outflow equals its inflow. With secretion that no longer holds: a bile voxel's outflow
  exceeds its inflow by the secreted volume, a blood voxel's falls short of it. The transport
  moves to the conservative form with sources: a cell loses `q_out u'` and gains `sum q_in
  u_up'`, with `q_out = q_in + Q_source` per cell. The secreted water is agent-free: it dilutes
  the bile, and the agent stays in the blood when the water leaves (the blood concentrates by
  about 3e-4 of the perfusion over a voxel). With no sources (`s = 0`, or a study without bile)
  the step reduces to today's bit for bit, so existing studies keep their results. The kernel
  change is on CPU and GPU and is the plan's first transport task.
- **Two links in one conservation law.** The bile species is linked exactly (the bile field's
  amount is the model's bile amount; after the split step the field takes the model's change);
  the blood keeps the projection's residual as today. A voxel closes as today.
- **Tolerances with physical volumes.** `cells.atol` becomes a concentration (mM): the engine
  scales it by each state's compartment volume, so the error control does not depend on the
  resolution.
- **B's lumen is carved** from the tissue as A, P and V's are, so `theta` excludes it. This
  changes the tissue fraction, and so every result, by the B lumen's volume; the goldens and
  pinned values are re-recorded in the task that carves it.
- **Where secretion happens.** In every tissue voxel of a connected tissue component that holds a
  B terminal's ball and a ball of a terminal of A, P or V (reached through the bile's and the
  blood's open faces, 2026-12-08: the water comes from the blood). A component without both
  secretes nothing (its bile problem would have no outlet, or its blood's sink no inlet); the
  summary reports the tissue volume left without secretion.
- **One permeability for all sets.** `k` is a tissue property: calibrated once on set 10, used
  for every set; denser B trees then give lower bile pressures, which is the expected outcome.
  The terminal conductances are per-tree totals, divided by each set's terminal count (#57); set
  10000 is in scope
  as far as the perfusion solver allows it (its single-precision stall is being fixed
  separately).
- **Order against scale-up A.** The contract, the model variant, the physical volumes, the
  transport's source form and the model page start on main now; the bile solve and the bile field,
  which touch the perfusion and the sweep that A partitions, start after A's PR 1 merges (the ball
  segment sums on main), so A's partitioned code is the one parametrised by phase.

## Left to the builder

- How the perfusion code is parametrised by phase (a `Phase` value, a trait, or two problem
  instances); how the bile field's sweep order is built; the calibration runs' exact protocol;
  the figures' drawing tool (hand SVG as `run-pipeline.svg`, or generated).

## References

- Blouin A, Bolender RP, Weibel ER (1977). Distribution of organelles and membranes between
  hepatocytes and nonhepatocytes in the rat liver parenchyma: a stereological study. J. Cell
  Biol. 72(2):441-455. doi:10.1083/jcb.72.2.441 (bile canaliculi 0.4 % of the parenchyma)
- Boyer JL, Bloomer JR (1974). Canalicular bile secretion in man: studies utilizing the biliary
  clearance of [14C]mannitol. J. Clin. Invest. 54(4):773-781. doi:10.1172/JCI107817 (bile flow
  0.43 +/- 0.12 mL/min, canalicular 0.27 +/- 0.16 mL/min, fasting)
- Carr-Locke DL, Gregg JA (1981). Endoscopic manometry of pancreatic and biliary sphincter zones
  in man: basal results in healthy volunteers. Dig. Dis. Sci. 26(1):7-15. doi:10.1007/BF01307970
  (common bile duct pressure 3.0 +/- 2.5 mmHg above the duodenum)
- Cotting J, Reichen J (1989). Bile salts and hydrodynamics of bile formation. J. Hepatol.
  8(1):13-21. doi:10.1016/0168-8278(89)90156-6 (maximal bile secretory pressure 21.8 +/- 1.1
  cmH2O in rats)
- Jüngst D, Niemeyer A, Müller I, Zündt B, Meyer G, Wilhelmi M, del Pozo R (2001). Mucin and
  phospholipids determine viscosity of gallbladder bile in patients with gallstones. World J.
  Gastroenterol. 7(2):203-207. doi:10.3748/wjg.v7.i2.203 (hepatic bile 0.92 +/- 0.06 mPa s)
- Molina DK, DiMaio VJM (2012). Normal organ weights in men: part II, the brain, lungs, liver,
  spleen, and kidneys. Am. J. Forensic Med. Pathol. 33(4):368-372.
  doi:10.1097/PAF.0b013e31823d29ad (liver 1561 g on average)
- Shen Y, Goerner FL, Snyder C, Morelli JN, Hao D, Hu D, Li X, Runge VM (2015). T1 relaxivities
  of gadolinium-based magnetic resonance contrast agents in human whole blood at 1.5, 3, and 7 T.
  Invest. Radiol. 50(5):330-338. doi:10.1097/RLI.0000000000000132 (gadoxetate in human whole
  blood at 37 C: 7.2 at 1.5 T, 5.5 at 3 T)
- Ziemian S, Green C, Sourbron S, Jost G, Schütz G, Hines C (2021). Ex vivo gadoxetate
  relaxivities in rat liver tissue and blood at five magnetic field strengths from 1.41 to 7 T.
  NMR Biomed. 34(1):e4401. doi:10.1002/nbm.4401 (Table 2: gadoxetate in rat bile at 37 C, 5.6 at
  1.41 to 3 T, 4.3 at 7 T)
