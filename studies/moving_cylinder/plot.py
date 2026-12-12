"""Render the two-page benchmark figure from saved numerical results."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd

HERE = Path.cwd()
plt.rcParams.update({
    "text.usetex": False, "font.family": "serif", "font.size": 10,
    "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": 0.6,
    "axes.edgecolor": "#627381", "xtick.color": "#344858", "ytick.color": "#344858",
    "lines.linewidth": 1.9, "legend.frameon": False,
})

MODELS = {
    "disturbed": ("Disturbed flow", "#006785", "-"),
    "uniform": ("Moving cylinder", "#ab501e", "--"),
    "steady_disturbed": (r"Steady disturbed flow, $\Lambda_0$", "#635375", "-."),
}
PLACES = {
    "mean": ("Circumferential mean", "#233c50", "-"),
    "upstream": ("Upstream point", "#bd5a20", "--"),
    "downstream": ("Downstream point", "#007e82", "-."),
}
CASES = {"A": "0.151", "B": "1.512"}


def header(fig, title, subtitle):
    fig.text(0.10, 0.957, title, fontsize=19, color="#173443", va="top")
    fig.text(0.10, 0.899, subtitle, fontsize=10.8, color="#344858", va="top")


def style(ax):
    ax.grid(axis="y", which="major", color="#dce4e7", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=3)


def daily_page():
    detailed = pd.read_csv(HERE / "daily_wall.csv")
    all_flux = pd.read_csv(HERE / "flux.csv")
    means = all_flux.query("period_h == 24 and location == 'mean'").set_index(["case", "model"])
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.9))
    fig.subplots_adjust(left=.10, right=.97, top=.746, bottom=.14, hspace=.32, wspace=.27)
    header(fig, "Wall heat flux over a daily cycle",
           r"Uniform sinusoidal wall temperature, amplitude $1$ K. Groundwater flows from upstream to downstream.")
    for column, (case, pe) in enumerate(CASES.items()):
        top, bottom = axes[:, column]
        top.set_title(rf"Case {case}\quad $\mathrm{{Pe}}={pe}$", loc="left", fontsize=12)
        for key, (label, color, ls) in MODELS.items():
            data = detailed[(detailed.case == case) & (detailed.model == key)]
            q = np.array(data.real + 1j*data.imag)
            avg = means.loc[(case, key)]
            # k_s/R_0 = 2.4/0.075 = 32 W m^-2 K^-1.
            top.plot(data.angle_from_upstream_deg, 32*abs(q), color=color, ls=ls, label=label)
            bottom.plot(data.angle_from_upstream_deg, np.angle(q, deg=True), color=color, ls=ls)
            for ax, val in ((top, 32*avg.amplitude), (bottom, avg.phase_lead_deg)):
                ax.plot(228, val, "o", ms=6 if key == "disturbed" else 4.5, mec=color,
                        mfc="white" if key == "disturbed" else color, mew=1.2)
        for ax in (top, bottom):
            style(ax)
            ax.set_xlim(-4, 242)
            ax.set_xticks([0, 90, 180, 228], ["Upstream", r"$90^\circ$", "Downstream", "Mean"])
            ax.axvline(206, color="#c2ced3", lw=.7)
        top.set_ylim(0, 75)
        bottom.set_ylim(-3, 65)
        top.tick_params(labelbottom=False)
        bottom.tick_params(axis="x", labelsize=8.5)
    axes[0, 0].set_ylabel(r"Flux amplitude (W\,m$^{-2}$)")
    axes[1, 0].set_ylabel(r"Phase lead ($^\circ$)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3,
               bbox_to_anchor=(.53, .852), handlelength=2.9, columnspacing=2.0)
    fig.text(.10, .047, "Mean denotes the complex flux averaged around the wall before computing amplitude and phase.",
             fontsize=9.2, color="#344858")
    return fig


def periods_page():
    data = pd.read_csv(HERE / "effects.csv")
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.9), sharex=True, sharey=True)
    fig.subplots_adjust(left=.12, right=.97, top=.735, bottom=.16, hspace=.24, wspace=.15)
    header(fig, "Flow deflection and exterior heat storage",
           r"Relative complex-flux difference $100\,|q_{\rm alternative}-q_{\rm disturbed}|/|q_{\rm disturbed}|$ captures amplitude and phase.")
    for row, (case, pe) in enumerate(CASES.items()):
        for col, alternative in enumerate(("uniform", "steady_disturbed")):
            ax = axes[row, col]
            for key, (label, color, ls) in PLACES.items():
                series = data[(data.case == case) & (data.alternative == alternative) & (data.location == key)]
                ax.loglog(series.period_h, series.complex_difference_pct, color=color, ls=ls, label=label)
                day = series[series.period_h == 24]
                ax.scatter(day.period_h, day.complex_difference_pct, color=color, s=16, zorder=4)
            style(ax)
            ax.set_ylim(.003, 160)
            ax.set_xlim(.5, 17520)
            ax.set_yticks([.01, .1, 1, 10, 100], ["0.01", "0.1", "1", "10", "100"])
            ax.set_xticks([1, 24, 168, 720, 8760], ["1 h", "1 d", "1 wk", "30 d", "1 yr"])
            ax.minorticks_off()
            if not col:
                ax.set_ylabel(rf"Case {case}, $\mathrm{{Pe}}={pe}$" + "\n" + r"Difference (\%)")
            if row:
                ax.set_xlabel("Wall-temperature period")
    axes[0, 0].set_title("Uniform flow in place of disturbed flow", fontsize=11, loc="left")
    axes[0, 1].set_title(r"Steady $\Lambda_0$ in place of transient $\Lambda_{i\omega}$", fontsize=11, loc="left")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3,
               bbox_to_anchor=(.53, .85), handlelength=3)
    fig.text(.12, .04, "Dots mark the 24-hour cycle. Both alternatives use the same radius, far-field flow and wall temperature.",
             fontsize=9.2, color="#344858")
    return fig


if __name__ == "__main__":
    with PdfPages(HERE / "wall-flux-benchmark.pdf") as pdf:
        for make_page in (daily_page, periods_page):
            fig = make_page()
            pdf.savefig(fig)
            plt.close(fig)
