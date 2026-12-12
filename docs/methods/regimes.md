# Regimes of uptake

A substance which the cells take up from the blood can be limited by the cells or by the blood
flow. Hepatic clearance is classically split by the extraction ratio of the organ,
\(E = (C_\mathrm{in} - C_\mathrm{out}) / C_\mathrm{in}\) (Wilkinson and Shand 1975; Rowland,
Benet and Graham 1973):

- **Capacity-limited** (low extraction, \(E < 0.3\)): the cells take up slowly against the
  supply, the blood concentration falls little along a sinusoid, and the clearance is about
  \(f_u\, CL_\mathrm{int}\), set by the enzymes (and their saturation) and sensitive to them.
- **Flow-limited** (high extraction, \(E > 0.7\)): the cells take up faster than the blood brings
  the substance; it is cleared within the first part of the sinusoid, the clearance is about the
  blood flow \(Q\), insensitive to \(CL_\mathrm{int}\), and the concentration has a steep front
  zone near the portal veins.

The organ models relate \(E\) to \(CL_\mathrm{int} / Q\): well-stirred
\(E = CL_\mathrm{int} / (Q + CL_\mathrm{int})\), parallel-tube
\(E = 1 - \exp(-CL_\mathrm{int} / Q)\), and the dispersion model between them (Pang and Rowland
1977; Roberts and Rowland 1986); they agree for low and intermediate extraction and differ for
high extraction. voxstrata resolves the sinusoidal path in space, so the extraction of a lobule
emerges from the flow and the cells (close to parallel-tube, with the dispersion of the mesh and
the diffusion).

## The numbers that matter for the numerics

- Per coarse element, the Damkoehler number \(Da_e = k / \rho\): the first-order uptake rate
  \(k\) of the blood by the cells against the refill rate \(\rho\) of the element by the flow
  (about 1 to 10 per s on the lobules). \(Da_e \ll 1\) lets the blood of an element stay near its
  supply; \(Da_e \ge 1\) depletes it along the element.
- Per lobule, \(k \tau\) (\(\tau\) the transit time, 3 to 15 s): extraction about
  \(1 - \exp(-k \tau)\).
- The penetration length \(v / k\) (\(v\) the speed of the blood) against the size of the mesh:
  a front zone shorter than an element is not resolved.

## The three examples

`f_metabolism` of the SPT model scales all four of its reactions (`SIM`, `PEX`, `S2PT`, `TDETOX`),
so the same model gives substances of increasing extraction (the names say what the plan
expected; the measured regimes are below):

| Study | `f_metabolism` | Regime |
| --- | --- | --- |
| `testdata/studies/lobules/spt_capacity.study.json` | 1 (the model as published) | capacity-limited (but for the first seconds) |
| `testdata/studies/lobules/spt_intermediate.study.json` | 10 | flow-limited while the cells fill, capacity-limited after |
| `testdata/studies/lobules/spt_flow.study.json` | 100 | flow-limited while the cells fill, intermediate after, until they die |

Measured on the generated lobule (one refinement, the fields on triangles of about 4 um, the
cells on those of about 8 um), with the inflow held at 5 mM of `S` at the portal walls and the
flow \(Q\) = 5931 um^2/s (per um of depth) through the lobule, by the driven coupling at split
steps of 5 s ([results](../results/2026-11-driven-coupling.md), `scripts/bench/split_step.sh`):
\(E\) from the advective flows of `S` through the walls, \(CL\) the sum over the cells of their
uptake of `S` over the blood concentration (the import `SIM` of the model), against the
parallel tube and the well-stirred model at \(CL / Q\), and the penetration length \(v / k\)
(\(v\) the speed of the blood, \(k = CL_i / V_i\) the rate of uptake of a cell):

| `f_metabolism` | while the cells fill (0 to 30 s): \(E\) | then (quasi-steady): \(E\) | \(1 - e^{-CL/Q}\) | \(CL / (Q + CL)\) | \(v / k\), 10th percentile | necrotic at 1 h |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.47 | 0.0024 (from 20 min) | 0.0024 | 0.0024 | 7,400 um | none |
| 10 | 0.81 | 0.024 (from 3 min) | 0.024 | 0.024 | 7,400 um | 85 % |
| 100 | 0.91 | 0.25 (1.5 to 2 min, then the cells die) | 0.24 | 0.21 | 650 um | 99 % |

What the numbers say:

- **The SPT model is capacity-limited once its cells are filled, even at `f_metabolism` 100.**
  The import `SIM` is reversible and saturable (`SIM_Km_S` 0.5 mM against 5 mM in the blood): a
  cell takes up only what it converts, and the clearance is that of the conversion. At
  `f_metabolism` 1 and 10 the quasi-steady extraction is 0.24 % and 2.4 %; at 100 it is 25 % (an
  intermediate extraction) for about a minute, until the toxic product kills the cells (73 % of
  the area necrotic at 5 min, 93 % at 10 min), after which the uptake stops.
- **High extraction comes only while the cells fill**: in the first 30 s the cells take up
  against empty stores, and the lobule extracts 47 to 91 % of what flows in. That is the
  flow-limited phase of these examples; it lasts seconds to a minute. A sustained flow-limited
  regime needs a model whose uptake does not saturate (the first-order uptake of the channel,
  `testdata/studies/channel`, whose outlet the parallel tube gives within 1 % for `k L / v` up to
  10, [cells](cells.md#verification)).
- Where the extraction is low or intermediate, the lobule follows the parallel tube and the
  well-stirred model alike (they agree there); at 25 % the measured 0.25 is the parallel tube
  (0.24), not the well-stirred model (0.21), as the resolved sinusoidal path suggests. During the
  filling the extraction of an interval and the clearance at its end differ (the uptake changes
  within the interval), so the organ models are not compared there.
- The penetration length is far above the mesh size in every regime (no cell where it is below
  the size of the field's triangles; its 10th percentile is 229 um even in the first 30 s at
  `f_metabolism` 100): the front zones are resolved. That percentile follows the solves, as the
  split steps of the filling end unconverged: 229 um with the P1 zonation of the generated lobule
  and the solver settings of [the parallel plan](../results/2026-11-parallel.md) together, 230 um
  with that zonation before those settings; on the zonation before it 221 um with the settings and
  247 to 252 um without them (the runs of the parallel plan). The spec's estimate of 40 um at
  `f_metabolism` 100 assumed a linear uptake at the rate of the filling; the saturation keeps
  \(k\) below 0.1 per s.

## What the coupling does in each

The coupling iterates on a per-element clearance coefficient, not on amounts
([cells](cells.md#driven-coupling)): for an uptake linear in the blood the coefficient does not
depend on the concentration, so a pass at the right coefficient is at the fixed point whatever
\(k / \rho\) (an iteration on amounts would contract only by \(k / (k + \rho)\), near 1 where the
uptake is flow-limited). The field stays non-negative where the sink is stiff (\(k\, \Delta t\)
far above 1 at `f_metabolism` 100): the transport is positivity preserving
([transport](transport.md)), the sink implicit, and the remainder of a step never takes more than
its element holds.

In these examples the numerics see the regimes as follows
([results](../results/2026-11-driven-coupling.md)):

- capacity-limited (`f_metabolism` 1): 1.5 passes per split step, every goal of the coupling met
  at split steps of 120 s (the example's split step) with 2 or 3 passes;
- `f_metabolism` 10, its cells filling within minutes and dying from 20 min on: about 3 passes
  per split step, every goal met at 120 s (with thin margins in the P given back and the Dice of
  the necrosis front);
- `f_metabolism` 100, its cells filling within seconds and dying within 10 min: about 3 passes
  per split step; the output states of the product miss at 120 and 60 s (the cells die at a time
  the split step moves), meet at 30 s at the edge and at 15 s (the example's split step) with a
  margin.

## References

- Wilkinson GR, Shand DG (1975). A physiological approach to hepatic drug clearance. Clin
  Pharmacol Ther 18(4):377-390.
- Rowland M, Benet LZ, Graham GG (1973). Clearance concepts in pharmacokinetics. J Pharmacokinet
  Biopharm 1(2):123-136.
- Pang KS, Rowland M (1977). Hepatic clearance of drugs. I. Theoretical considerations of a
  "well-stirred" model and a "parallel tube" model. J Pharmacokinet Biopharm 5(6):625-653.
- Roberts MS, Rowland M (1986). A dispersion model of hepatic elimination. J Pharmacokinet
  Biopharm 14(3):227-260.
