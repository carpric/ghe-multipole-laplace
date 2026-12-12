"""Check Graf translation on the wall for real and complex radial arguments."""

import csv

import numpy as np
from scipy.special import iv, kv


def translations():
    phi, rho = 0.73, 0.42
    angle = np.arange(96) * np.pi / 48
    z = np.exp(1j * angle) - rho * np.exp(1j * phi)
    m = np.arange(-70, 71)
    rows = []
    for g in (1.8, 1.4 + 0.7j):
        for n in range(-4, 5):
            exact = kv(abs(n), g * abs(z)) * np.exp(1j * n * np.angle(z))
            coeff = iv(abs(m - n), g * rho) * np.exp(-1j * (m - n) * phi)
            series = np.exp(1j * angle[:, None] * m) @ (coeff * kv(abs(m), g))
            rows.append([g.real, g.imag, n, np.linalg.norm(series - exact) / np.linalg.norm(exact)])
    with open("translation.csv", "w", newline="") as file:
        out = csv.writer(file, lineterminator="\n")
        out.writerow(["real_g", "imag_g", "source_order", "relative_error"])
        out.writerows(rows)
    errors = np.array(rows)[:, -1]
    if not np.all(errors < 1e-11):
        raise ArithmeticError("Wall translation failed. Inspect translation.csv.")
    print(f"Maximum relative translation error = {errors.max():.3g}")


if __name__ == "__main__":
    translations()
