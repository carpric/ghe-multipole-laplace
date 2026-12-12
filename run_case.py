"""Evaluate a specified exchanger under a unit step and periodic forcing."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from model.response import Circuit, MultiPipeResponse


def build_operator(case):
    """Construct a multipole solution for a parallel circuit in the input frame."""
    pipes = np.asarray(case["pipes"], dtype=float)
    if pipes.ndim != 2 or pipes.shape[1] != 4:
        raise ValueError("Each pipe requires x, y, radius and beta.")
    circuit = Circuit.parallel_utubes(case["pairs"], case["fractions"])
    return MultiPipeResponse(
        pipes[:, :2], pipes[:, 2], pipes[:, 3], case["coupling"],
        case["conductivity_ratio"], case["diffusivity_ratio"],
        case["peclet"], np.deg2rad(case["bearing_deg"]), circuit,
    )


def solve(case, destination):
    op = build_operator(case)
    times, periods = [np.asarray(case[key], dtype=float) for key in ("times", "periods")]
    if any(v.ndim != 1 or not len(v) or not np.isfinite(v).all() or np.any(v <= 0)
           for v in (times, periods)):
        raise ValueError("Use finite positive dimensionless times and periods.")
    points = np.asarray(case.get("probes", []), dtype=float).reshape(-1, 2)
    centers = np.asarray(case["pipes"], dtype=float)[:, :2]
    distances = np.linalg.norm(points[:, None, :] - centers, axis=2)
    if not np.isfinite(points).all() or np.any(distances < op.radii):
        raise ValueError("Field probes must lie in the grout or ground.")
    destination.mkdir(parents=True, exist_ok=True)
    names = [f"fluid_{i}" for i in range(op.count)] + ["mean_wall"]

    def response(s):
        inc, state = op.frequency(s, True)
        return np.r_[op.right + inc, state[3][len(op.m)//2]]

    with (destination / "unit-step.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["tau", *names, *[f"probe_{i}" for i in range(len(points))]])
        for t in times:
            temperature = sum((w * response(z/t)).real for z, w in zip(op.poles, op.weights))
            field = op.fields(t, points) if len(points) else []
            writer.writerow([t, *temperature, *field])
    with (destination / "impedance.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["period", *[name + suffix for name in names for suffix in ("_real", "_imag")]])
        for period in periods:
            impedance = response(2j*np.pi/period)
            writer.writerow([period, *np.column_stack((impedance.real, impedance.imag)).ravel()])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results/case"))
    args = parser.parse_args()
    solve(json.loads(args.case.read_text()), args.out)
