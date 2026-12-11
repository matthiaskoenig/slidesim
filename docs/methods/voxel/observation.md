# Observation: MRI and CT

!!! success "Implemented on the CPU and on the GPU"

    A voxel run computes an MRI signal and a CT attenuation for every voxel, writes them as
    images of `result/3`, and reports the amounts, the mean concentrations and the signals over
    the regions of the study as time courses (`crates/voxel/src/observe/`, on a GPU
    `crates/voxel/kernels/observe.cu`). The study asks for them with `voxel.regions`,
    `voxel.mri` and `voxel.ct` ([the contracts](../../contracts.md#the-voxel-engine)).

The outputs that compare with imaging are computed from the concentrations of every voxel of the
grid at every curve and output time: an MRI signal and a CT attenuation per voxel, averaged over
the blocks of voxels that make an imaging voxel (\(2^m\) voxels on a side: an MRI voxel of 80 or
160 um holds 4^3 or 8^3 voxels of 20 um), and summed over named regions as time courses.

## The compartments of a voxel

A voxel \(v\) of tissue fraction \(\theta_v\) holds the compartments \(\chi\) of two phases, each a
share \(\epsilon_\chi\) of the voxel's volume: the blood's, through the trees A, P and V, and in a
study with the bile phase ([The gadoxetate model](gadoxetate.md#the-bile-phase)) the bile's,
through the biliary tree B. A field's phase decides its compartments:

| Phase | Compartment | Share \(\epsilon_\chi\) | Concentration \(u_\chi\) |
| --- | --- | --- | --- |
| blood | blood of the tissue | \(\phi\, \theta_v\) for a field of porosity \(\phi\) | the transport's concentration of the voxel |
| blood | lumen of A, P and V | \(\lambda_v^{\text{blood}}\) in the trees mode, 0 with beads | the storage-weighted mean of the voxel's group of pieces of A, P and V |
| blood | hepatocytes | \((1 - \phi - \beta)\, \theta_v\) | the cell model's `cell_species` of the agent, its amount over the cells' volume |
| bile | bile of the tissue | \(\beta\, \theta_v\), \(\beta\) the study's `bile.fraction` | the transport's concentration of the voxel |
| bile | lumen of B | \(\lambda_v^{\text{bile}}\) in the trees mode | the storage-weighted mean of the voxel's group of pieces of B |

Without the study's `bile`, \(\beta = 0\) and the voxel holds the blood's compartments alone. A
voxel's lumen \(1 - \theta_v\) is that of all four trees ([Volume
fractions](geometry.md#volume-fractions)): \(\lambda_v^{\text{bile}}\) is the share of its samples
inside a capsule of B, \(\lambda_v^{\text{blood}} = 1 - \theta_v - \lambda_v^{\text{bile}}\) the
rest, so the two add up to the voxel's lumen exactly (a sample inside both B's and another tree's
capsule is B's). B's lumen holds bile, never blood: in a study without a field of the bile phase it
holds no agent and counts in no term. A held voxel (a bead's, or a lobule's vein's) holds none of
the compartments: its signal and its attenuation are NaN, and every mean below leaves it out. A
field the cells do not take up, or a run without cells, has no concentration in the hepatocytes.
The beads mode does not transport the trees, so its voxels have no lumen. A lobule's grid holds no
vessels either: a voxel without tissue (in a vein's lumen but not held, or past the lobules' outer
border) shows the baseline signal, of no agent. The agent in the veins themselves is not
transported, so a lobule's MRI never shows it there: its veins read as unobserved (NaN) or
baseline, not as free of agent.

**The lumen map.** Each phase has its lumen map, of the pieces of its trees. The vessel pieces of
a phase's graph lie each in the voxel of its midpoint ([Grid and geometry](geometry.md)), and a
voxel holding pieces makes a group of them; its lumen concentration is the mean of the pieces'
concentrations weighted by their lumen volumes. A wide vessel crosses many voxels whose lumen
fraction is high while the pieces lie along its axis, so every voxel with lumen of the phase (its
share \(\lambda_v\) of the phase above 0) takes the group of the voxel holding pieces nearest it
through voxels with lumen of the phase: its own where it holds some, else the one a breadth-first
search over the 26 neighbours reaches first, started from every voxel holding pieces at once, a
level per step. Of the groups that reach a voxel in the same step it takes the one whose voxel is
nearest by the distance of the voxels' centres, of equals the lowest voxel. A wall voxel of a wide
vessel so takes the pieces of the middle voxel of its own cross-section, rather than those of a
voxel along the vessel's axis that the search reaches in as many steps. A voxel with lumen that the
search does not reach (its lumen touches no voxel holding pieces of the phase) counts with
concentration 0; the summary counts per map the voxels with lumen reached and those not reached
([voxel-summary/2](../../contracts.md#voxel-summary2)). A bile duct beside a portal vein
so takes B's pieces for its lumen and the vein's voxels the portal pieces, even where the two
touch: each phase's lumen counts at its own concentration. The maps are built once per run on the
host, in parallel, the same on any number of threads; the bile's where a field is of the bile
phase.

## MRI: spoiled gradient echo

**Relaxation.** A contrast agent shortens the longitudinal and transverse relaxation times of
the water around it: it adds to the relaxation rates \(1/T_1\) and \(1/T_2^*\) in proportion to its
concentration, by its relaxivities \(r_1\) and \(r_2^*\) (1/(mM s)). The compartments of a voxel
hold different concentrations, and the agent's relaxivity differs between them. With fast
exchange of water between the compartments, that is exchange faster than the differences of their
relaxation rates ([Donahue et al. 1997](#references)), the voxel relaxes with a single rate, the
volume-weighted sum

\[
\frac{1}{T_1} = \frac{1}{T_{1,0}} + \sum_\chi r_{1,\chi}\, \epsilon_\chi\, u_\chi, \qquad
\frac{1}{T_2^*} = \frac{1}{T_{2,0}^*} + \sum_\chi r_{2,\chi}^*\, \epsilon_\chi\, u_\chi,
\]

over the agents and their compartments \(\chi\), with the relaxation times \(T_{1,0}\),
\(T_{2,0}^*\) of the tissue without agent. The terms of each agent are added in the order of its
field's phase, in double precision: of a field of the blood its blood, its lumen and its cells, of a
field of the bile its bile and its lumen. The agent in bile shortens \(T_1\) as in blood: with 2 mM
in the bile of a voxel of tissue 0.9 and nothing elsewhere, its \(1/T_1\) gains \(r_{1,\text{bile}}
\cdot 0.005 \cdot 0.9 \cdot 2\), 0.058 1/s at 3 T.

**Signal.** For a spoiled gradient echo sequence of repetition time \(T_R\), echo time \(T_E\)
and flip angle \(\alpha\), the steady-state signal is ([Ernst and Anderson 1966](#references))

\[
\mathcal{S} = \mathcal{S}_0\, \sin\alpha\, \frac{1 - E_1}{1 - \cos\alpha\; E_1}\,
e^{-T_E / T_2^*}, \qquad E_1 = e^{-T_R / T_1},
\]

with \(\mathcal{S}_0\) the signal of the equilibrium magnetization (`m0`).

**The MRI volume.** The signal is computed per voxel of the grid and written as the image `mri`
of the [result store](store.md), whose coarse levels take the plain mean of the finite signals of
their blocks. Level \(m\) of the image, the protocol's `level`, is the MRI volume: each of its
voxels is \(2^m\) voxels of the grid on a side and holds the mean of their signals. Signal, not
concentration, is averaged: \(\mathcal{S}\) is not linear in the concentrations, so a voxel that
mixes enhancing hepatocytes and dark vessels gives another signal than its mean concentration
would, as a scanner sees it. The levels from \(m\) on are written at every output time, so the
MRI volume is there whenever `mri` is, whatever finer level `voxel.images` leaves out.
The level is at most the grid's coarsest: set 10 at 1000 um has levels 0 and 1, at 400 um levels
0 to 2. An MRI voxel is a power of two of the grid's voxels on a side, so it never cuts a voxel of
the grid.

**Protocol and defaults.** The field strength, \(T_R\), \(T_E\), \(\alpha\), \(\mathcal{S}_0\),
the relaxation times without agent and the relaxivities of each agent per compartment are inputs
of the study (`voxel.mri`). The defaults follow the gadoxetate model (`gdeobdtpa_liver.xml`:
\(T_{1,0} = 0.55\) s, \(T_{2,0}^* = 0.045\) s, \(T_R = 0.1\) s, \(T_E = 0.005\) s, \(\alpha =
80°\), \(\mathcal{S}_0 = 1\), and in the hepatocytes the model's \(r_1 = 14.6\) 1/(mM s)). The
\(r_1\) of the blood and of the bile default to gadoxetate's \(r_1\) in rat blood and rat bile at
37 °C at the protocol's field strength `field_t`, from Table 2 of [Ziemian et al.
(2021)](#references), who measured it ex vivo at five field strengths (n.d.: not determined):

| Field strength (T) | 1.41 | 1.5 | 3 | 4.7 | 7 |
| --- | --- | --- | --- | --- | --- |
| \(r_1\) in blood (1/(mM s)) | 7.5 | 8.1 | 6.4 | 6.4 | 6.2 |
| \(r_1\) in bile (1/(mM s)) | 5.6 | 5.6 | 5.6 | n.d. | 4.3 |

The lumen of A, P and V takes the blood's \(r_1\), B's lumen the bile's. Ziemian et al. find
gadoxetate's \(r_1\) in bile equal to its \(r_1\) in urine and in water: bile is nearly free of
protein, so the agent is unbound in it and relaxes less than in blood. No \(r_1\) in human bile is
measured; the rat's 5.6 is the default, with a plausible range of 4.5 to 6. Human whole blood at
37 °C has 7.2 at 1.5 T and 5.5 at 3 T ([Shen et al. 2015](#references)). The defaults are
gadoxetate's for every agent: a study of another agent gives its own as `r1.blood` and
`r1.lumen` of the agent of a field of the blood phase and as `r1.bile` and `r1.lumen` of the agent
of a field of the bile phase. Every \(r_2^*\) defaults to 0: the model fixes \(T_2^*\). A
`field_t` other than these strengths is refused, a study that leaves the \(r_1\) of an agent's own
phase (the blood's or the bile's) to the table must give one, and one that leaves the bile's to it
at 4.7 T, where it is not measured, is refused. [Rohrer et al. (2005)](#references) compare the
relaxivities of the commercial agents in water and plasma from 0.47 to 4.7 T, and show why the
solvent and the field strength of a relaxivity must match the protocol: protein binding, which
gadoxetate shows, changes both dependencies.

**Where the signal comes from.** The image `mri` says it in its description
([The description of an image](store.md#the-description-of-an-image)), made from the agents as the
observation resolves them, the values the signal takes: per agent and compartment the
concentration it reads (`ged` in `blood`, in `lumen of A`, `lumen of P` and `lumen of V` where the
run has those trees, its cell species' image `cells.ged` in `cells`; a field of the bile in `bile`
and `lumen of B`), \(T_R\), \(T_E\), \(\alpha\), \(\mathcal{S}_0\), \(T_{1,0}\),
\(T_{2,0}^*\) and the field strength, and each \(r_1\) and \(r_2^*\) with its source: a value of
the tables above cites Ziemian et al. (2021) with its DOI, the hepatocytes' default the parameter
`r1_ged` of the loaded cell model by its id where the model has it at 14.6, a value the study's file
gives `the study`. A value of the sequence or the tissue the file leaves out cites the default of
the study contract: the gadoxetate model's protocol, or for \(T_{1,0}\) and \(T_{2,0}^*\) the
liver tissue's without agent. The level is the protocol's. The
description of `ct` names the agents' concentrations and their attenuations per mM likewise. A
study without MRI has no image `mri` and no description of one.

## CT: linear Hounsfield units

An iodinated or gadolinium agent raises the attenuation of a voxel in proportion to its
concentration, so CT is a generic linear output:

\[
\text{HU} = \text{HU}_0 + \sum_\chi \eta_\chi\, \epsilon_\chi\, u_\chi ,
\]

with a coefficient \(\eta_\chi\) (HU per mM, `k`) per agent and compartment of the blood from the
study (`voxel.ct`), all required: a CT agent is of a field of the blood phase, its hepatocytes'
share \((1 - \phi - \beta)\, \theta_v\) as the MRI's. Linear in the concentrations, the HU of a
coarse voxel, the plain mean of its voxels', is the HU of its mean concentrations. The image `ct` is
written at the levels of the image `mri`, so the CT at the MRI's resolution has every output time
too; without MRI at the levels of a field.

## Region curves

A region is a box of the study, `[min_um, max_um)` on every axis: the voxels whose centres it
holds, at most 1000 regions, and the whole grid `all` besides them. At every curve time (every
`voxel.curve_dt`, by default the split step with cells) and every output time the run reports per
region and per field:

- the amounts in the compartments of the field's phase: of a field of the blood in the blood and in
  the lumen of A, P and V, and for each field of the blood whose link closes a law of the cell model
  its amount in the hepatocytes (`region.<r>.<id>.amount.cells`): the species of that law in the
  cells, each weighted by its coefficient over the closing species', so in the closing field's
  units; with the SPT model `region.<r>.S.amount.cells` holds `S` and `P` in the hepatocytes, not
  `S` alone, and `P`, which does not close the law, has none; of a field of the bile in the bile
  and in the lumen of B (`region.<r>.<id>.amount.bile` and `.amount.lumen`). The MRI and the CT
  see the agent's `cell_species` alone in the cells (the table above); the two coincide where the
  law has one species in the cells, as gadoxetate's has (`ged`), and differ for a model whose law
  holds several there;
- the mean concentrations, each amount over the volume of its compartment in the region (NaN
  where that volume is 0);
- the mean MRI signal and the mean attenuation over the region's voxels with a finite signal.

The lumen of a region is that of the pieces of the field's phase lying in its voxels; `all` adds the
pieces outside the box, which lie in no region. These are the totals `region.<r>.*` of `result/3`
([the contracts](../../contracts.md#result3)).

**Reduction.** Every sum over voxels runs per fixed brick of \(16^3\) voxels, the voxels of a
brick dealt to 32 lanes in a fixed order, with compensated (Neumaier) sums in double, and the
bricks combined in a fixed tree (`crates/voxel/src/reduce.rs`). A brick that no region meets is
skipped, and the quantities of a voxel are computed once for every region that holds it. The sum
does not depend on how the voxels are split over threads, slabs or devices, so the curves are the
same bits on any number of threads. A
CUDA device reduces in the same shape without atomics (`kernels/reduce.cuh`): in double its
amounts, volumes, means and CT are the CPU's bits and its MRI signals within 1e-13 of the CPU's,
where the device's `exp` differs from the host's; in either precision two runs give the same
bits. Each field's transport is on the flows of its phase, the blood's or the bile's, and the
device takes each phase's lumen map. `all`'s amounts in the blood (or the bile) and in the lumen
are the field's totals to 1e-12.

**The shipped studies.** The cell studies of set 10, `vessels_10_ged_beads_cells.study.json` and
`vessels_10_ged_trees_cells.study.json` of `testdata/studies/voxels`, observe the MRI at 3 T and two
regions: `periportal`, the box of 8 x 8 x 8 mm from (16, 6, 6) to (24, 14, 14) mm around the
arterial terminal of row 0 of the set's `T.arrow` at (20, 10, 10) mm, whose nearest venous terminal
lies 14 mm away; and `pericentral`, the box of 7 x 8 x 8 mm (cut at x = 0) from (0, 32.5, 8) to (7,
40.5, 16) mm around the venous terminal of row 0 at (2.8, 36.5, 11.8) mm, whose nearest arterial or
portal terminal lies 22 mm away. The beads mode puts a bead on each of these terminals, the trees
mode the well of a terminal, a ball of 4 mm radius which the periportal box circumscribes. The
periportal box stands for zone 1, where the inflow reaches the hepatocytes at once and their uptake
alone shows, in either mode. At 1000 um over the first 30 s of the constant infusion, the periportal
signal rises at once, from 0.171 to 0.291 with beads and to 0.329 with trees, and the pericentral
one only once the blood has crossed the tissue, to 0.194 and 0.241 (the test
`the_shipped_cell_studies_run_on_the_cpu_at_1000_um`).

## References

- Donahue KM, Weisskoff RM, Burstein D (1997). Water diffusion and exchange as they influence
  contrast enhancement. *J. Magn. Reson. Imaging* 7(1):102-110.
  [doi:10.1002/jmri.1880070114](https://doi.org/10.1002/jmri.1880070114)
- Ernst RR, Anderson WA (1966). Application of Fourier transform spectroscopy to magnetic
  resonance. *Rev. Sci. Instrum.* 37(1):93-102.
  [doi:10.1063/1.1719961](https://doi.org/10.1063/1.1719961)
- Rohrer M, Bauer H, Mintorovitch J, Requardt M, Weinmann H-J (2005). Comparison of magnetic
  properties of MRI contrast media solutions at different magnetic field strengths. *Invest.
  Radiol.* 40(11):715-724.
  [doi:10.1097/01.rli.0000184756.66360.d3](https://doi.org/10.1097/01.rli.0000184756.66360.d3)
- Shen Y, Goerner FL, Snyder C, Morelli JN, Hao D, Hu D, Li X, Runge VM (2015). T1 relaxivities
  of gadolinium-based magnetic resonance contrast agents in human whole blood at 1.5, 3, and 7 T.
  *Invest. Radiol.* 50(5):330-338.
  [doi:10.1097/RLI.0000000000000132](https://doi.org/10.1097/RLI.0000000000000132)
- Ziemian S, Green C, Sourbron S, Jost G, Schütz G, Hines C (2021). Ex vivo gadoxetate
  relaxivities in rat liver tissue and blood at five magnetic field strengths from 1.41 to 7 T.
  *NMR Biomed.* 34(1):e4401. [doi:10.1002/nbm.4401](https://doi.org/10.1002/nbm.4401)
