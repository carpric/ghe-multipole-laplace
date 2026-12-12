"""Compare the mean-fluid, wall and borehole impedances and the daily endpoints."""
import csv
import numpy as np
from scipy.optimize import minimize_scalar

import ref
from lapmodel import build
from prod import FLOWS, tf


def compute():
    base = {}
    with open("harmonics.csv", "w", newline="") as file:
        table = csv.writer(file, lineterminator="\n")
        table.writerow(["case", "darcy_m_day", "period_h", "fluid", "lag_fluid_deg",
                        "wall", "lag_wall_deg", "borehole", "lag_borehole_deg",
                        "fluid_change_percent", "fundamental_swing_K", "swing_reduction_K"])
        for name, flow in FLOWS.items():
            op = build(ref.pe_of(flow))
            for hours in (1, 24):
                s = 2j*np.pi*ref.T0S/(3600*hours)
                supply, ret, wall = tf(op, s)*ref.H/ref.MCP
                fluid = (supply+ret)/2
                components = [v for z in (fluid, wall, fluid-wall)
                              for v in (abs(z), -np.angle(z, deg=True))]
                # Contribution of the fundamental to end minus start of injection.
                swing = -4*60*fluid.imag/np.pi
                if flow == 0:
                    base[hours] = abs(fluid), swing
                amp0, swing0 = base[hours]
                table.writerow([name, flow, hours, *components, 100*(abs(fluid)/amp0-1),
                                swing, swing0-swing])


def frequency():
    """Evaluate the diurnal period and refine the maximum using complex solves."""
    op0, op1 = [build(ref.pe_of(FLOWS[k])) for k in ("C0", "B")]

    def z(op, h):
        return tf(op, 2j * np.pi * ref.T0S / (h * 3600))[:2].mean() * ref.H / ref.MCP

    def increase(h):
        return 100 * (abs(z(op1, h)) / abs(z(op0, h)) - 1)

    peak = minimize_scalar(lambda h: -increase(h), bounds=(12, 28), method="bounded")
    if not peak.success:
        raise ArithmeticError(peak.message)
    rows = []
    for h in (24.0, peak.x):
        z0, z1 = z(op0, h), z(op1, h)
        gain = 100 * (abs(z1) / abs(z0) - 1)
        rows.append([h, abs(z0), abs(z1), gain, -240 * z0.imag / np.pi, -240 * z1.imag / np.pi])
    with open("periodic.csv", "w", newline="") as file:
        out = csv.writer(file, lineterminator="\n")
        out.writerow(["period_h", "amplitude_C0", "amplitude_B", "increase_pct",
                      "fundamental_C0_K", "fundamental_B_K"])
        out.writerows(rows)
    print(f"Fluid amplitude increase at 24 h = {rows[0][3]:.4f}%")
    print(f"Maximum over 12-28 h = {rows[1][3]:.4f}% at {peak.x:.3f} h")


if __name__ == "__main__":
    compute()
    frequency()
