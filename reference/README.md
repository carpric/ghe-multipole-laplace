# Numerical references

The whitespace-delimited DAT files have a column header. The step-response files give elapsed hours and temperature rise per unit line load in m·K/W. The impedance files give the period in hours, impedance amplitude in m·K/W, and phase lag in degrees. The field files give Cartesian locations in borehole radii and temperature rise in K under 40 W/m. The operating-cycle temperatures are absolute temperatures in °C.

The radial CSV files contain independent evaluations at the same transform frequencies. The moving-cylinder CSV files contain complex fluxes, evaluations at the wall and differences between the disturbed-flow, uniform-flow and steady-exterior solutions. All three receive the same prescribed wall-temperature amplitude. The daily flux DAT profiles run from upstream (0°) to downstream (180°) in W/m² for a 1 K oscillation. The mean marker at 245 is a plotting position. Its magnitude and phase are computed from the complex circumferential average. The archived flux CSV values are dimensionless. Multiplication by the ground conductivity divided by the borehole radius converts them to W/m² for a 1 K amplitude.

In `bearings.dat`, `fc` is the centered-source factor calculated at the specified Pe. Each angular group gives the wall impedance `zw` (m·K/W), the ratio `f` to the moving infinite line-source resistance and the relative deviation `dev` from `fc` in percent. The separate `steady_utube.dat` file includes a coarse interpolation of the centered curve for plotting.

`harmonics.csv` reports impedance magnitudes (m·K/W) and lags (degrees). The borehole term is the complex fluid impedance minus the wall impedance. Percentage changes use unrounded values. Endpoint swings in K use a square wave of the indicated period. `startup.csv` reports mean temperatures per unit line load (m·K/W) and 100 × (FE / multipole − 1). The domain test checks the maximum absolute change against 1e−10 m·K/W because individual differences are near floating-point precision.

## Coupled verification

`response-errors.csv` compares mean fluid and wall rises on the single U-tube. The step columns are maximum absolute differences in m·K/W. The fluid columns cover 0.1 ≤ τ ≤ 1 and 1 ≤ τ ≤ 100, the wall column covers both intervals and the refinement column compares the two finest FE solutions on the later interval. The last two columns give the absolute relative amplitude difference in percent and the absolute phase difference in degrees for the daily oscillation.

`parallel.csv` contains dimensionless temperatures for a [35/65 circuit](../examples/parallel-verification.json). The first index in each pair is a supply pipe. Branch A connects pipes 0 and 2, branch B connects 1 and 3. The two FE meshes have 35,908 and 79,755 nodes and outer radii 180 and 240 times the borehole radius. The time steps grow from 1/64 to 1 in the coarse calculation and are halved at each stage in the fine calculation. Two backward-Euler half steps start each history.

`parallel-errors.csv` reports 100 × max (|T − T_fine| / |T_fine|), where each ratio uses the fine FE rise at the same observation time and the maximum is taken over the ten ratios. The next columns give the maximum absolute discrepancies from fine FE and between the two meshes. The last column converts the multipole–FE difference to K for 40 W/m and ground conductivity 2.4 W/(m K). The FE temperature scale is q′/k_s. Multiplication by χ = C/(2πλ) converts the dimensionless multipole result to this scale.

`heat-transfer.csv` contains the instantaneous heat rate across the wall divided by the input rate and the accumulated heat divided by the energy injected. The FE columns use one minus the corresponding storage fraction in the grout. The final two columns are absolute changes when the Talbot term count is reduced from 24 to 20. Rates and energies are fractions, with dimensionless times 0.64 and 1 corresponding to 1 h and 1.5625 h.

## Complex-frequency checks

`periodic.csv` compares conduction (C0) with 1 m/day (B). The two amplitude columns are in m·K/W. The two fundamental contributions are in K for a 60 W/m square wave with a 50% duty cycle. The first row uses 24 h and the second maximizes the percentage increase in amplitude over 12–28 h.

`contours.csv` gives dimensionless supply, return and mean wall responses from 24-term Talbot and 41-term Euler-accelerated inversions. The last column is the largest absolute difference across these three temperatures at the stated time.

`translation.csv` reports relative Euclidean errors at 96 angles on the borehole wall, for source orders −4 through 4. The displacement has radius 0.42 and angle 0.73 rad. The translated series retains orders −70 through 70. The check uses an absolute tolerance on the error because its value is near machine precision.

Reproduction commands write into the separate `results/` directory. Timings from a new FE calculation depend on hardware and are not numerical regression targets.
