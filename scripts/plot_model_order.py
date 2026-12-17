"""Recovered SNR fraction and model order against injected SNR (paper Fig. order).

Left: rho_rec / rho_inj, median and central 90% over posterior draws. Right: the
cold-chain model order D after the run's burn-in (``discard``), the median of D with
68% and 90% intervals of the jittered D + U(-1/2, 1/2) (continuity correction), with the
eta = 0.9 occupancy A of each family (``occupancy_table.py``) as a dotted line.
Filled markers: runs that met the stopping rule; open: runs that hit the step cap.

A needs the injected waveforms, generated through ml4gw: run with the ml4gw
version the injections used on PYTHONPATH (see ``occupancy_table.py``), or pass
``--occupancy sg=2.5,gaussian=3.5,cs=5.5,wnb=10`` to skip regenerating them.

Usage::

    python scripts/plot_model_order.py --root .../HyperWave-outdir --out family_snr_model_order.png
"""

from __future__ import annotations

import argparse
import glob
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

# family -> (sweep folder, label, colour, marker, x offset); matches the paper's figures
FAMILIES = {
    "cs": ("cs_snr_sweep", "Cosmic string", "#7A68A6", "o", -1.0),
    "gaussian": ("gaussian_snr_sweep", "Gaussian", "#A60628", "s", -0.33),
    "sg": ("sg_snr_sweep", "Sine-Gaussian", "#348ABD", "D", 0.33),
    "wnb": ("wnb_snr_sweep", "White-noise burst", "#467821", "^", 1.0),
}


def load(root, folder, fam, rng):
    rows = []
    for path in sorted(glob.glob(os.path.join(root, folder, fam, "run_*.npz"))):
        z = np.load(path, allow_pickle=True)
        rho = float(z["inj_snr"])
        frac = np.asarray(z["rec_snr"]) / rho
        D = np.asarray(z["nleaves"])[int(z["discard"]):].ravel().astype(float)
        Dj = D + rng.uniform(-0.5, 0.5, D.size)
        q = np.percentile(Dj, [5, 16, 50, 84, 95])
        q[2] = np.median(D)                 # integer median of D; intervals jittered
        rows.append(dict(rho=rho, converged=bool(z["converged"]),
                         f=np.percentile(frac, [5, 50, 95]), D=q))
    return sorted(rows, key=lambda r: r["rho"])


def occupancies(spec):
    if spec:
        return {k: float(v) for k, v in (kv.split("=") for kv in spec.split(","))}
    import occupancy_table as ot
    out = {}
    for fam in FAMILIES:
        x, _ = ot.whitened_signal(fam, 4.0, 2048.0, 20.0, 1000.0, 0)
        out[fam] = ot.OccupancyCurve(x).area(0.9)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--root", required=True)
    p.add_argument("--out", default="family_snr_model_order.png")
    p.add_argument("--occupancy", default=None, help="e.g. sg=2.5,gaussian=3.5,cs=5.5,wnb=10")
    p.add_argument("--seed", type=int, default=0, help="seed of the continuity-correction jitter")
    args = p.parse_args()

    occ = occupancies(args.occupancy)
    rng = np.random.default_rng(args.seed)
    plt.style.use("bmh")
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "dejavuserif"})
    fig, (axl, axr) = plt.subplots(1, 2, figsize=(13, 4.5), dpi=300)

    for fam, (folder, label, color, marker, dx) in FAMILIES.items():
        rows = load(args.root, folder, fam, rng)
        x = np.array([r["rho"] for r in rows]) + dx
        for ax, key, mid in ((axl, "f", 1), (axr, "D", 2)):
            ax.plot(x, [r[key][mid] for r in rows], color=color, lw=1.6, zorder=3)
        for xi, r in zip(x, rows):
            mfc = color if r["converged"] else "white"
            axl.vlines(xi, r["f"][0], r["f"][2], color=color, lw=1.5, alpha=0.6, zorder=2)
            axr.vlines(xi, r["D"][0], r["D"][4], color=color, lw=1.0, alpha=0.6, zorder=2)
            axr.vlines(xi, r["D"][1], r["D"][3], color=color, lw=3.5, alpha=0.8, zorder=2)
            for ax, key, mid in ((axl, "f", 1), (axr, "D", 2)):
                ax.plot(xi, r[key][mid], marker=marker, ms=7, color=color, mec=color,
                        mfc=mfc, mew=1.5, ls="none", zorder=4)
        axr.axhline(occ[fam], color=color, ls=":", lw=1.6, zorder=1)
        print(f"{fam:>8s} A={occ[fam]:g}  D medians: "
              + " ".join(f"{r['rho']:.0f}:{r['D'][2]:.1f}" for r in rows))

    axl.axhline(1.0, color="0.3", ls="--", lw=0.8, zorder=1)
    axl.set_ylabel(r"$\rho_{\rm rec}/\rho_{\rm inj}$ (median, 90%)", fontsize=13)
    axr.set_ylabel("Model order (median, 68% / 90%)", fontsize=13)
    axr.set_ylim(0, 21)
    axr.set_yticks(np.arange(0, 21, 2))
    for ax in (axl, axr):
        ax.set_xlabel("Injected network SNR", fontsize=14)

    handles = [Line2D([], [], color=c, marker=m, lw=1.6, ms=7, label=l)
               for (_, l, c, m, _) in FAMILIES.values()]
    handles += [Line2D([], [], color="0.3", marker="o", ls="none", label="converged"),
                Line2D([], [], color="0.3", marker="o", mfc="white", ls="none",
                       label="hit step cap"),
                Line2D([], [], color="0.3", ls=":", lw=1.6,
                       label=r"occupancy $\mathcal{A}$ ($\eta = 0.9$)")]
    axr.legend(handles=handles, loc="upper left", fontsize=10)
    fig.tight_layout()
    fig.savefig(args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
