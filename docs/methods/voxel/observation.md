# Observation: MRI and CT

!!! info "Planned"

    The observation operators are planned together with the coupling of the cell models. This
    page describes how they are designed.

The outputs that compare with imaging are computed from the concentrations of every fine voxel
at every curve and output time: an MRI signal and a CT contrast per voxel, averaged over the
blocks of fine voxels that make an imaging voxel (an MRI or CT voxel of 100 to 200 um holds 5^3
to 10^3 voxels of 20 um), and summed over named regions as time courses.

## MRI: spoiled gradient echo

**Relaxation.** A contrast agent shortens the longitudinal and transverse relaxation times of
the water around it: it adds to the relaxation rates \(1/T_1\) and \(1/T_2^*\) in proportion to its
concentration, by its relaxivities \(r_1\) and \(r_2^*\) (1/(mM s)). The compartments \(\chi\) of a
voxel (blood in the sinusoids, the vessels' lumen, the hepatocytes) hold different
concentrations, and the agent's relaxivity differs between them. With fast exchange of water
between the compartments, that is exchange faster than the differences of their relaxation rates
([Donahue et al. 1997](#references)), the voxel relaxes with a single rate, the volume-weighted
sum

\[
\frac{1}{T_1} = \frac{1}{T_{1,0}} + \sum_\chi r_{1,\chi}\, \epsilon_\chi\, u_\chi, \qquad
\frac{1}{T_2^*} = \frac{1}{T_{2,0}^*} + \sum_\chi r_{2,\chi}^*\, \epsilon_\chi\, u_\chi,
\]

over the compartments \(\chi\) with volume share \(\epsilon_\chi\) and concentration \(u_\chi\),
with the relaxation times \(T_{1,0}\), \(T_{2,0}^*\) of the tissue without agent.

**Signal.** For a spoiled gradient echo sequence of repetition time \(T_R\), echo time \(T_E\)
and flip angle \(\alpha\), the steady-state signal is ([Ernst and Anderson 1966](#references))

\[
\mathcal{S} = \mathcal{S}_0\, \sin\alpha\, \frac{1 - E_1}{1 - \cos\alpha\; E_1}\,
e^{-T_E / T_2^*}, \qquad E_1 = e^{-T_R / T_1},
\]

with \(\mathcal{S}_0\) the signal of the equilibrium magnetization. The MRI voxel's signal is the
mean of the signals of its fine voxels. Signal, not concentration, is averaged: \(\mathcal{S}\) is
not linear in the concentrations, so a voxel that mixes enhancing hepatocytes and dark vessels
gives another signal than its mean concentration would, as a scanner sees it.

**Protocol.** The field strength, \(T_R\), \(T_E\), \(\alpha\), the relaxation times without agent
and the relaxivities per compartment are inputs of the study. The defaults follow the gadoxetate
model (`gdeobdtpa_liver.xml`: \(r_1 = 14.6\) 1/(mM s), \(T_{1,0} = 0.55\) s, \(T_{2,0}^* = 0.045\)
s, \(T_R = 0.1\) s, \(T_E = 0.005\) s, \(\alpha = 80°\)), and for blood the relaxivities measured
in rat blood and liver tissue at 1.41 to 7 T by [Ziemian et al. (2021)](#references), at the
chosen field strength. [Rohrer et al. (2005)](#references) compare the relaxivities of the
commercial agents in water and plasma from 0.47 to 4.7 T, and show why the solvent and the field
strength of a relaxivity must match the protocol: protein binding, which gadoxetate shows,
changes both dependencies.

## CT: linear Hounsfield units

An iodinated or gadolinium agent raises the attenuation of a voxel in proportion to its
concentration, so CT is a generic linear output:

\[
\text{HU} = \text{HU}_0 + \sum_\chi \eta_\chi\, \epsilon_\chi\, u_\chi ,
\]

with a coefficient \(\eta_\chi\) (HU per mM) per agent and compartment from the study. Linear in the
concentrations, the HU of an imaging voxel is the mean of its fine voxels.

## Region curves and volumes

At a dense curve step (default 1 s) the engine reports, per named region (boxes in the study,
and the whole domain): the amounts per compartment, the mean concentrations, the MRI signal and
the HU, reduced on the GPU in a fixed order so that a run gives the same bits. At every output
time it writes MRI and CT volumes at the imaging resolution (a multiple of the voxel size) to the
[result store](store.md). The totals of the whole domain at the curve step (the amounts in the
blood and in the lumen, the inflow and outflow per tag, the balance) are written today
([Transport](transport.md#in-a-run)); the regions, the signals and the volumes come with the
observation operators.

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
- Ziemian S, Green C, Sourbron S, Jost G, Schütz G, Hines C (2021). Ex vivo gadoxetate
  relaxivities in rat liver tissue and blood at five magnetic field strengths from 1.41 to 7 T.
  *NMR Biomed.* 34(1):e4401. [doi:10.1002/nbm.4401](https://doi.org/10.1002/nbm.4401)
