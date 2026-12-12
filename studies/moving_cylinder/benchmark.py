"""Matched conductive wall flux for a harmonic, isothermal circular boundary."""

import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import brentq
from scipy.special import iv, kve

HERE = Path.cwd()
from model.boundary import Exterior

RADIUS, K_GROUND, ALPHA, C_WATER = 0.075, 2.4, 1e-6, 4.18e6
DIFFUSION_H = RADIUS**2 / ALPHA / 3600
VELOCITIES = {"A": 0.1, "B": 1.0}  # Darcy flux, m/day
PERIODS = np.unique(np.r_[np.geomspace(0.5, 17520, 81), 1, 6, 24, 168, 720, 8760])
ANGLES = 2 * np.pi * np.arange(256) / 256
LOCATIONS = ("mean", "upstream", "downstream", "upstream_minus_downstream")


def peclet(velocity):
    return C_WATER * velocity / 86400 * RADIUS / K_GROUND


def observations(q):
    up, down = q[len(q)//2], q[0]
    return np.array([q.mean(), up, down, up - down])


def cylindrical_flux(pe, s, order):
    """Differentiate the published Dirichlet series, reflected to flow toward +x."""
    k = pe / 2
    p = np.sqrt(k*k + s)
    n = np.arange(order + 1)
    b = (2 - (n == 0).astype(int)) * (-1.0)**n * iv(n, k)
    # -p K'_n(p) / K_n(p). Exponential scaling cancels in the ratio.
    derivative = p * kve(n + 1, p) / kve(n, p) - n
    cosine = np.cos(ANGLES[:, None] * n)
    return np.exp(k * np.cos(ANGLES)) * (cosine @ (b * derivative)) - k * np.cos(ANGLES)


class DisturbedWall:
    def __init__(self, pe, order, radial, padding):
        modes = np.arange(-order, order + 1)
        self.exterior = Exterior(pe, modes, radial, padding)
        self.reconstruct = np.exp(1j * ANGLES[:, None] * modes)
        self.constant = order

    def flux(self, s):
        matrix, _ = self.exterior.response(s, need_field=False)
        return self.reconstruct @ matrix[:, self.constant]


def independent_flux(pe, s, disturbed, radial, order, outer):
    """Finite differences in log radius and Fourier modes of physical temperature.

    Spatial discretization of the advection–diffusion equation in physical
    temperature provides an independent check of both wall maps.
    """
    from scipy.sparse import diags, eye, kron
    from scipy.sparse.linalg import spsolve

    z = np.linspace(0, np.log(outer), radial + 1)
    r = np.exp(z[1:-1])
    h = z[1] - z[0]
    modes = np.arange(-order, order+1)
    size = len(modes)
    ident = eye(size)
    cosine = diags([0.5, 0.5], [-1, 1], shape=(size, size))
    sin_dtheta = diags([modes[:-1]/2, -modes[1:]/2], [-1, 1])
    dr = diags([-0.5/h, 0.5/h], [-1, 1], shape=(len(r), len(r)))
    drr = diags([1/h**2, -2/h**2, 1/h**2], [-1, 0, 1], shape=dr.shape, dtype=complex)
    drift = r - int(disturbed)/r
    operator = (kron(drr - diags(s*r**2), ident) - kron(eye(len(r)), diags(modes**2, dtype=float))
                - pe*kron(diags(drift) @ dr, cosine)
                + pe*kron(diags(r + int(disturbed)/r), sin_dtheta))
    wall = np.zeros(size)
    wall[order] = 1
    rhs = np.zeros((len(r), size), complex)
    rhs[0] = -wall/h**2 - pe*drift[0]/(2*h) * (cosine @ wall)
    field = spsolve(operator.tocsc(), rhs.ravel()).reshape(rhs.shape)
    flux = (3*wall - 4*field[0] + field[1])/(2*h)
    return np.exp(1j * ANGLES[:, None] * modes) @ flux


def save_csv(name, rows):
    with (HERE / name).open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def export_daily(case, disturbed, uniform, steady):
    """Flux magnitudes in W/m² for a unit wall oscillation, with phase leads."""
    half = len(ANGLES)//2
    arc = np.arange(half, -1, -1)
    # 245 is the plotting position for the circumferential mean, not an angle.
    columns = [np.r_[180-np.degrees(ANGLES[arc]), 245.]]
    labels = ["angle"]
    for name, flux in (("disturbed", disturbed), ("uniform", uniform),
                       ("steady_disturbed", steady)):
        z = np.r_[flux[arc], flux.mean()]
        columns.extend([abs(z)*K_GROUND/RADIUS, np.angle(z, deg=True)])
        labels.extend([name+"_amp", name+"_phase"])
    table = np.column_stack(columns)
    for label, rows in (("wall", table[:-1]), ("mean", table[-1:])):
        np.savetxt(HERE/f"flux_{case}_{label}.dat", rows, header=" ".join(labels),
                   fmt="%.10g", comments="")


def main():
    rows, effects, steady_rows, profiles, crossings, checks = [], [], [], [], [], {}
    conduction = DisturbedWall(0.0, 20, 40, 12)
    zero_error = 0.0
    for period in PERIODS:
        s = 2j*np.pi*DIFFUSION_H/period
        p = np.sqrt(s)
        exact = p*kve(1, p)/kve(0, p)
        for q in (conduction.flux(s), cylindrical_flux(0, s, 28)):
            zero_error = max(zero_error, float(np.max(abs(q-exact))/abs(exact)))
    checks["zero_flow_max_relative_error_against_Bessel"] = zero_error

    for case, velocity in VELOCITIES.items():
        pe = peclet(velocity)
        base = DisturbedWall(pe, 16, 32, 12)
        fine = DisturbedWall(pe, 24, 64, 16)
        finer = DisturbedWall(pe, 30, 88, 18)
        steady_q = fine.flux(0j)
        steady = observations(steady_q)
        changes = {"base_to_fine": 0.0, "fine_to_finer": 0.0,
                   "uniform_order_16_to_32": 0.0}
        for model, q0 in (("disturbed", steady), ("uniform", observations(cylindrical_flux(pe, 0j, 32)))):
            for loc, val in zip(LOCATIONS, q0):
                steady_rows.append(dict(case=case, pe=pe, model=model, location=loc,
                                        real=val.real, imag=val.imag))
        for period in [np.inf, *PERIODS]:
            s = 2j*np.pi*DIFFUSION_H/period
            q = fine.flux(s)
            uniform_q = cylindrical_flux(pe, s, 32)
            # Use the largest local error normalized by the local flux magnitude.
            for key, actual, ref in (("base_to_fine", base.flux(s), q),
                                     ("fine_to_finer", q, finer.flux(s)),
                                     ("uniform_order_16_to_32", cylindrical_flux(pe, s, 16), uniform_q)):
                changes[key] = max(changes[key], float(np.max(abs(actual-ref)/abs(ref))))
            if np.isinf(period):
                continue
            if period == 24:
                export_daily(case, q, uniform_q, steady_q)
                # Symmetric about the flow axis. The plotted arc starts upstream.
                for model, profile in (("disturbed", q), ("uniform", uniform_q), ("steady_disturbed", steady_q)):
                    for j in range(len(ANGLES)//2, -1, -1):
                        profiles.append(dict(case=case, model=model, angle_from_upstream_deg=180-np.degrees(ANGLES[j]),
                                             real=profile[j].real, imag=profile[j].imag))
            disturbed, uniform = observations(q), observations(uniform_q)
            for model, values in (("disturbed", disturbed), ("uniform", uniform), ("steady_disturbed", steady)):
                for loc, val in zip(LOCATIONS, values):
                    rows.append(dict(case=case, pe=pe, period_h=period, location=loc, model=model,
                                     real=val.real, imag=val.imag, amplitude=abs(val),
                                     phase_lead_deg=np.angle(val, deg=True)))
            for alternative, values in (("uniform", uniform), ("steady_disturbed", steady)):
                for loc, ref, alt in zip(LOCATIONS, disturbed, values):
                    effects.append(dict(case=case, period_h=period, location=loc, alternative=alternative,
                                        signed_amplitude_change_pct=100*(abs(alt)/abs(ref)-1),
                                        phase_change_deg=np.angle(alt/ref, deg=True),
                                        complex_difference_pct=100*abs(alt-ref)/abs(ref)))
        checks[case] = changes
        # Last crossing over the sampled period range. Refine in log(period).
        for i, loc in enumerate(LOCATIONS[:3]):
            subset = [e for e in effects if e["case"] == case and e["location"] == loc
                      and e["alternative"] == "steady_disturbed"]
            above = [j for j, e in enumerate(subset) if e["complex_difference_pct"] > 1]
            crossing = None
            if above and above[-1] + 1 < len(subset):
                j = above[-1]
                def residual(log_period):
                    q = observations(fine.flux(2j*np.pi*DIFFUSION_H/np.exp(log_period)))[i]
                    return abs(steady[i]/q - 1) - 0.01
                crossing = np.exp(brentq(residual, np.log(subset[j]["period_h"]),
                                         np.log(subset[j+1]["period_h"])))
            crossings.append(dict(case=case, location=loc, last_one_percent_period_h=crossing,
                                  last_sample_h=subset[-1]["period_h"],
                                  last_sample_complex_difference_pct=subset[-1]["complex_difference_pct"]))
        # A second implementation checks sign, angles, normalization and gauge.
        s = 2j*np.pi*DIFFUSION_H/24
        for label, disturbed, ref in (("uniform", False, cylindrical_flux(pe, s, 32)),
                                      ("disturbed", True, fine.flux(s))):
            err = {}
            for name, radial, order, outer in (("coarse", 350, 12, 64), ("fine", 800, 18, 128)):
                fd = independent_flux(pe, s, disturbed, radial, order, outer)
                err[name] = float(np.max(abs(fd-ref)/abs(ref)))
            checks[case]["physical_PDE_24h_" + label] = err
            assert err["fine"] < err["coarse"] and err["fine"] < 8e-5, err
        assert changes["fine_to_finer"] < 1e-6 and changes["uniform_order_16_to_32"] < 1e-10
    assert zero_error < 1e-10
    save_csv("flux.csv", rows)
    save_csv("effects.csv", effects)
    save_csv("steady.csv", steady_rows)
    save_csv("daily_wall.csv", profiles)
    save_csv("steady_periods.csv", crossings)
    (HERE / "checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
