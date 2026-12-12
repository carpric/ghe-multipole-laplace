"""A common supply and two branch returns under a unit heat load."""

import csv
import json
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from fem import FiniteElements
from lapmodel import step_talbot
from run_case import build_operator

CASE = Path(__file__).resolve().parents[1] / "examples" / "parallel-verification.json"


def parallel_fe(case, spacing, wall, rings, radius, rate):
    """Eliminate the inlet independently using FE boundary conductances."""
    pipes = np.asarray(case["pipes"])
    lam = case["conductivity_ratio"]
    chi = case["coupling"] / (2 * np.pi * lam)
    fe = FiniteElements(
        pipes[:, :3],
        lam,
        1 / case["diffusivity_ratio"],
        pipes[:, 3],
        None,
        spacing=spacing,
        nwall=wall,
        nr=rings,
        outer=radius,
    )
    s, r = np.asarray(case["pairs"]).T
    frac = np.asarray(case["fractions"])
    h = fe.conductances
    g = h[s] + h[r]
    conductance = g / (1 + chi * h[r] / frac)

    def temperatures(means, load):
        # A branch exchanges G_b times the supply minus its weighted wall mean.
        wall = (h[s] * means[s] + h[r] * means[r]) / g
        supply = (load + conductance @ wall) / conductance.sum()
        power = conductance * (supply - wall)
        fluid = np.empty_like(h)
        fluid[s], fluid[r] = supply, supply - chi * power / frac
        return fluid

    feedback = np.column_stack([temperatures(e, 0.0) for e in np.eye(len(h))])
    ports = sparse.csr_matrix(fe.port_columns)
    means = sparse.csr_matrix(fe.pipe_means)
    K = fe.prescribed_stiffness - ports @ sparse.csr_matrix(feedback) @ means
    angle = np.deg2rad(case["bearing_deg"])
    K += case["peclet"] * (np.cos(angle) * fe.advection[0] + np.sin(angle) * fe.advection[1])
    force = ports @ temperatures(np.zeros_like(h), 1.0)
    state = np.zeros(fe.free)
    rows = []
    for a, b, multiplier in [(0, 4, 1), (4, 6, 4), (6, 10, 8), (10, 20, 16), (20, 100, 64)]:
        dt = multiplier / rate
        mass = fe.mass / dt
        lu = splu((mass + 0.5 * K).tocsc())
        right = mass - 0.5 * K
        for i in range(round((b - a) / dt)):
            if a == i == 0:
                for _ in range(2):
                    state = lu.solve(mass @ state + 0.5 * force)
            else:
                state = lu.solve(right @ state + force)
            t = a + (i + 1) * dt
            if t in case["times"]:
                rows.append(np.r_[t, temperatures(means @ state, 1.0)])
    np.testing.assert_array_equal(np.array(rows)[:, 0], case["times"])
    # Convert q'/k_s to q'H/(mass flow times specific heat).
    return fe.nodes, np.array(rows)[:, 1:] / chi


def compare():
    case = json.loads(CASE.read_text())
    obs = case["times"]
    lap = step_talbot(build_operator(case), obs)
    nc, coarse = parallel_fe(case, 0.033, 144, 228, 180.0, 64)
    nf, fine = parallel_fe(case, 0.024, 224, 330, 240.0, 128)
    s, r = np.asarray(case["pairs"]).T
    for f in (lap, coarse, fine):
        np.testing.assert_allclose(f[:, s[0]], f[:, s[1]], rtol=0, atol=1e-10)
        drop = f[:, s[0]] - f[:, r] @ case["fractions"]
        np.testing.assert_allclose(drop, 1.0, rtol=0, atol=1e-10)

    idx = [s[0], *r]
    labels = ["supply", "return_A", "return_B"]
    with open("parallel.csv", "w", newline="") as file:
        out = csv.writer(file, lineterminator="\n")
        out.writerow(
            ["tau", *(m + "_" + j for m in ("Laplace", "FE_coarse", "FE_fine") for j in labels)]
        )
        out.writerows(np.column_stack((obs, lap[:, idx], coarse[:, idx], fine[:, idx])))

    chi = case["coupling"] / (2 * np.pi * case["conductivity_ratio"])
    with open("parallel-errors.csv", "w", newline="") as file:
        out = csv.writer(file, lineterminator="\n")
        out.writerow(
            [
                "observable",
                "coarse_nodes",
                "fine_nodes",
                "max_relative_pct",
                "max_abs",
                "max_refinement_abs",
                "max_abs_K_at_40_W_per_m",
            ]
        )
        for name, j in zip(labels, idx):
            delta = abs(lap[:, j] - fine[:, j])
            percent = 100 * max(delta / abs(fine[:, j]))
            out.writerow(
                [
                    name,
                    nc,
                    nf,
                    percent,
                    max(delta),
                    max(abs(coarse[:, j] - fine[:, j])),
                    max(delta) * 40 * chi / 2.4,
                ]
            )
            print(f"{name} maximum relative difference from fine FE = {percent:.4f}%")


if __name__ == "__main__":
    compare()
