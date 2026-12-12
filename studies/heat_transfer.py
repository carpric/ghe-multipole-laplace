"""Wall heat rate and cumulative heat from Laplace flux and an FE grout balance."""

import csv

import numpy as np
from scipy.sparse.linalg import splu

import ref
from fe_checks import mesh
from lapmodel import build
from model.response import talbot_rule
from prod import FLOWS


def flux_laplace(speed, t, count):
    op = build(ref.pe_of(speed))
    flux = energy = 0.0
    nodes, weights = talbot_rule(count)
    for z, w in zip(nodes, weights):
        s = z / t
        _, state = op.frequency(s, True)
        # Mean conductive wall flux times the circumference, normalized by total input.
        wall_map, _ = op.exterior.response(s, False)
        q = (wall_map[op.m == 0] @ state[3])[0] * ref.C / ref.lam
        flux += (w * q).real
        energy += (w * q / z).real  # additional 1/s followed by division by elapsed time
    return np.array([flux, energy])


def flux_fe(speed):
    """Compute the outward heat rate and cumulative heat by a grout energy balance."""
    dt = 0.005
    samples = {round(t / dt): t for t in (0.64, 1.0)}
    fe = mesh()
    triangles = fe.connectivity[: -len(fe.ground_triangles)]
    points = fe.coordinates[triangles]
    area = 0.5 * abs(np.linalg.det(points[:, 1:] - points[:, 0, None]))
    # The integral of a linear shape function over a triangle is its area / 3.
    weights = np.bincount(
        triangles.ravel(), np.repeat(area * ref.lam * ref.gamma / 3, 3), minlength=fe.free
    )
    K = fe.base + ref.pe_of(speed) * fe.advection[0]
    lu = splu((fe.mass + 0.5 * dt * K).tocsc())
    mass = splu(fe.mass.tocsc())
    right = fe.mass - 0.5 * dt * K
    state = np.zeros(fe.free)
    result = {}
    for j in range(1, max(samples) + 1):
        if j == 1:
            for _ in range(2):
                state = lu.solve(fe.mass @ state + 0.5 * dt * fe.force)
        else:
            state = lu.solve(right @ state + dt * fe.force)
        if j in samples:
            t = samples[j]
            rate = mass.solve(fe.force - K @ state)
            result[t] = (1 - weights @ rate, 1 - weights @ state / t)
    return result


if __name__ == "__main__":
    with open("heat-transfer.csv", "w", newline="") as file:
        out = csv.writer(file, lineterminator="\n")
        out.writerow(
            [
                "darcy_m_day",
                "tau",
                "rate",
                "energy",
                "rate_FE",
                "energy_FE",
                "rate_change",
                "energy_change",
            ]
        )
        for speed in FLOWS.values():
            for t, fe in flux_fe(speed).items():
                f = flux_laplace(speed, t, 24)
                change = abs(f - flux_laplace(speed, t, 20))
                out.writerow([speed, t, *f, *fe, *change])
                print(f"{speed:g} m/day at tau={t:g}    rate {f[0]:.3%}    energy {f[1]:.3%}")
