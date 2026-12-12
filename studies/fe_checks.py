"""Separate startup damping from far-boundary sensitivity on the fine FE mesh."""
import csv
from time import perf_counter

import numpy as np

import ref
from fem import FiniteElements
from lapmodel import build
from prod import FLOWS, talbot, tf


def mesh(rings=192):
    # The spacing of the near-field rings is independent of the outer radius.
    pipes = [(x, 0., ref.rp) for x in (-ref.xc, ref.xc)]
    return FiniteElements(pipes, ref.lam, 1/ref.gamma, [ref.beta]*2,
                          ref.C/(2*np.pi*ref.lam), outer=60.**(rings/192),
                          spacing=.024, nwall=192, nr=rings)


def startup():
    with open("startup.csv", "w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["case", "darcy_m_day", "dt", "first_step", "mean_fe",
                         "mean_multipole", "signed_error_percent"])
        for name, flow in FLOWS.items():
            pe = ref.pe_of(flow)
            fe = mesh()
            mean = talbot(build(pe), .1)[:2].mean()*ref.H/ref.MCP
            for dt in (.01, .005):
                n = round(.1/dt)
                for damp in (False, True):
                    result = fe.run(dt, np.ones(n), np.tile([pe, 0.], (n, 1)), damp_start=damp)
                    value = result[-1, 1:3].mean()/ref.KS
                    writer.writerow([name, flow, dt, "BE2" if damp else "CN", value,
                                     mean, 100*(value/mean-1)])


def domain():
    pe = ref.pe_of(FLOWS["B"])
    omega = 2*np.pi*ref.T0S/np.geomspace(600, 2*365*86400, 91)
    times = .1*np.unique(np.rint(np.geomspace(1, 1000, 90)))
    timings = []
    for name, solve, grid in (("frequency", tf, 1j*omega), ("step", talbot, times)):
        start = perf_counter()
        op = build(pe)
        values = np.array([solve(op, t) for t in grid])
        timings.append([name, len(grid), perf_counter()-start])
        np.testing.assert_equal(np.isfinite(values).all(), True)

    histories = []
    for rings in (192, 228):
        start = perf_counter()
        fe = mesh(rings)
        values = fe.run(.01, np.ones(10000), np.tile([pe, 0.], (10000, 1)))
        timings.append([f"FE_{rings}", len(values), perf_counter()-start])
        histories.append(values[:, 1:4]/ref.KS)
        print(rings, "rings,", fe.free+192, "nodes", flush=True)
        del fe
    delta = np.max(abs(histories[1]-histories[0]), axis=0)
    with open("domain.csv", "w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["radius_base", "radius_extended", "max_supply", "max_return", "max_wall"])
        writer.writerow([60., 60.**(228/192), *delta])
    with open("timings.csv", "w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["calculation", "samples", "seconds"])
        writer.writerows(timings)
    print("Maximum difference at the exchanger (m K/W):", delta)
    if not np.all(delta < 1.e-10):
        raise ValueError("Domain sensitivity exceeds the reported bound. Inspect domain.csv.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("startup", "domain"))
    {"startup": startup, "domain": domain}[parser.parse_args().study]()
