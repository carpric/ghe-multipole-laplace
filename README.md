# Laplace-domain multipole method for the transient and periodic response of ground heat exchangers with groundwater flow

This repository contains the implementation and verification data for the [preprint by Carlos Prieto (2026, PDF)](manuscript/Prieto-2026-Laplace-Multipoles.pdf). The manuscript is under peer review.

For a prescribed groundwater velocity, the solver couples the grout multipoles to the temperature-to-flux map of the unbounded ground. Evaluation at an imaginary frequency gives the amplitude and phase of the fluid and borehole-wall temperatures under harmonic forcing. Numerical inversion gives the response to a step in heat injection, including the temperature fields in the grout and ground.

## Installation and first case

From the repository root, using Python 3.11:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python run_case.py examples/single-u.json --out results/my-exchanger
python reproduce.py check
```

The [parallel verification case](examples/parallel-verification.json) has unequal pipes, a 35/65 mass-flow split and Pe = 2. To compute the common supply and both returns without an FE calculation, run

```sh
python run_case.py examples/parallel-verification.json --out results/parallel-case
```

In the resulting unit-step file, `fluid_0` and `fluid_1` share the supply temperature. The two returns are `fluid_2` and `fluid_3`. The [45/55 example](examples/parallel-u.json) illustrates a different geometry with oblique flow and two ground probes.

Edit a copy of the JSON file to specify a new exchanger. Each pipe row contains the Cartesian center coordinates, outer radius and Robin length β, with lengths expressed in borehole radii. Each zero-based pair lists a supply leg followed by its return. The positive flow fractions sum to one. The bearing is measured counterclockwise from the positive x-axis. Use Pe = 0 for conduction. The solver accepts 0 ≤ Pe ≤ 10. Response accuracy for a new geometry should be checked under refinement, particularly for pipes close to each other or to the wall.

The conductivity ratio is grout/ground, the diffusivity ratio is ground/grout, and the circuit parameter is C = 2π k_g H/(ṁ c_p). The Robin length is β_j = 2π k_g E_j R_j/R_b for per-length pipe resistance E_j. Times and periods are in units of R_b²/α_s. The temperature rise for a unit line load is normalized by H/(ṁ c_p). Multiply the step output by q′ H/(ṁ c_p) for a constant heat injection q′ in W/m. The dimensional reference exchanger and the conversion from Darcy flux to Pe are in [ref.py](studies/ref.py).

The case command writes `unit-step.csv` (per-leg, mean borehole-wall and solid-probe temperatures) and `impedance.csv` (real and imaginary parts for each leg and the mean wall). Probe coordinates use the input Cartesian frame. Spatial snapshots are supported through dimensionless time 100. The study of longer-period loads uses the complex-frequency response directly.

## Verification from physical inputs

```sh
python reproduce.py verification
```

The command runs `response`, `translation`, `heat-transfer` and `parallel`. The multipole and finite-element (FE) calculations use the same physical inputs. The FE solver assembles its own mesh and circuit balances and integrates the heat equation in time. The verification compares the outputs in `results/` with the [numerical references](reference/README.md).

- The [four-pipe check](reference/parallel-errors.csv) compares the common supply and each return at ten times from τ = 0.25 to 100. The maximum relative differences from the finer FE solution are 0.0113%, 0.0230% and 0.0183%, respectively. Across those three temperatures the largest absolute difference is 0.000474 in dimensionless units. The largest difference between FE discretizations is 0.000582.
- The [heat balance](reference/heat-transfer.csv) distinguishes the instantaneous rate crossing the borehole wall from the energy transferred since startup. After one hour 63.7–63.8% of the imposed rate crosses the wall, while 41.6–41.8% of the injected energy has entered the ground. Both estimates are checked against storage in the FE grout.
- The [periodic comparison](reference/periodic.csv) evaluates the 24 h response directly and locates the largest relative increase in mean fluid amplitude between 12 and 28 h. The [inversion check](reference/contours.csv) compares two contours for the same spatial solution. The [translation check](reference/translation.csv) evaluates a displaced multipole both directly and as a series about the borehole center.

## Reproduce the calculations

`python reproduce.py all` runs the studies below and writes into `results/`. Each study can also run by name. The independent FE calculations assemble their own fitted triangular meshes and advance the physical heat equation. They are the expensive part of a full reproduction.

| Calculation | Command following `python reproduce.py` | Main outputs under `results/` |
|---|---|---|
| Unit-step and harmonic response for conduction and two Darcy fluxes | `response` | `step_*.dat`, `imp_*.dat`, `imp_table.json`, `summary_freq.json`, `periodic.csv`, `contours.csv` |
| Four unequal pipes in two parallel branches, with two FE discretizations | `parallel` | `parallel.csv`, `parallel-errors.csv` |
| Wall flux and time integral compared with FE grout storage | `heat-transfer` | `heat-transfer.csv` |
| Graf translation with real and complex arguments | `translation` | `translation.csv` |
| Daily temperature swing and its fundamental over four weeks | `operating-cycle` | `operating.dat`, `summary_operating.json`, `harmonics.csv` |
| Grout and ground temperature at three times | `ground-fields` | `field_*.dat` |
| Angular wall temperature under constant injection, with FE | `wall-temperature` | `wallprofile_lap.dat`, `wallprofile_fe.dat` |
| Steady exterior correction and U-tube response at four bearings | `steady-wall` | `steady_factor.dat`, `steady_utube.dat`, `bearings.dat` |
| Pipe, wall and radial resolution | `refinement` | `trunc.json` |
| Step and daily-period FE comparisons | `finite-elements` | `response-errors.csv`, `verif_summary.json`, `fe_step_*.dat` |
| FE startup at two time steps, with and without damping | `startup` | `startup.csv` |
| FE outer-radius sensitivity and single-thread timings | `domain-check` | `domain.csv`, `timings.csv` |
| Radial impedance and exterior profiles by Bessel products, integration and collocation | `radial-impedance` | `radial_modes/wall.csv`, `radial_modes/profiles.csv` |
| Moving cylindrical source, disturbed flow and steady wall map | `moving-cylinder` | `moving_cylinder/flux.csv`, `effects.csv`, `flux_*.dat` and `wall-flux-benchmark.pdf` in that directory |

[Reference data](reference/) contain the reported curve coordinates and reference values. The fast `check` recalculates step and harmonic values, tests the translation identity and exercises the four-pipe case runner without assembling FE meshes. The longer studies regenerate numerical outputs from physical inputs. The step solve uses 24 fixed Talbot terms and the response study also evaluates an Euler inversion check. The cylinder benchmark evaluates the cylindrical-source series and compares angular as well as mean flux.

### Interpreting the comparisons

- `steady-wall` holds the pipes fixed and rotates the flow through 0°, 45°, 90° and 180° for eight Darcy fluxes. Each deviation uses the centered-source solution evaluated at that same Péclet number.
- `response` uses direct complex-frequency solves for tabulated periods. At 1 m/day the daily amplitude increases by 3.864% relative to conduction, reaching a maximum increase of 4.054% at a period of 20.345 h. The 91-point sweep is used for the plotted curves. In `summary_freq.json`, `refined_peak_B` gives the continuous search result and `sampled_peak_period_h` identifies the largest sampled value on the plotting grid.
- `operating-cycle` evaluates heat injection at 60 W/m from 08:00 to 20:00. The complete day-28 swing uses the two samples immediately before switching. For a half-duty square wave, the fundamental contributes −4A Im(Z_f)/π to the difference between the endpoints. The 24 h terms are 3.783 K in conduction and 3.210 K at 1 m/day. The impedance magnitude alone does not determine the swing.
- `startup` compares the mean fluid response at dimensionless time 0.1. CN uses Crank–Nicolson throughout. BE2 replaces its first step with two backward-Euler half steps. The main FE comparisons retain CN.
- `domain-check` extends the ground from 60 to approximately 129 borehole radii at the same near-wall resolution. The maximum changes through dimensionless time 100 are evaluated at the legs and mean wall only. Elapsed times include setup for 91 frequencies, 69 step-response times with 24 contour nodes each, and each 10,000-step FE history. The FE histories also advance the entire field.

## Citation and license

Please cite the preprint when referring to the method. [CITATION.cff](CITATION.cff) provides the citation details for the software.

The [MIT license](LICENSE) applies only to the software and its documentation.
