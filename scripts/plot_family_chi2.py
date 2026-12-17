"""Median residual chi^2 per degree of freedom against injected SNR, per family.

Reads the ``run_*.npz`` of ``wavelet_param_sweep.py`` SNR sweeps and plots, for
each posterior draw h, ``chi2_nu = <d - h | d - h> / N_data`` with ``N_data`` the
number of real data points (2 per complex bin, over both detectors and the
analysis band). This is the right normalisation for *posterior draws*:
``d - h = n - (h - s)`` and ``h - s`` carries the ``5D + 4`` fitted directions
twice (ML error + posterior scatter), so ``E<d-h|d-h> = N_data``. The
``N_data - (5D + 4)`` that ``wavelet_reconstruction.py`` saves as ``chi2_ndof``
applies to the maximum-likelihood residual only; the raw ``<d-h|d-h>`` is
recovered here as ``chi2_dof * chi2_ndof``, so no rerun is needed.

The polarized white-noise-burst control (``wnb_polarized_snr_sweep``) is drawn
dashed in the burst's colour. The grey dashed line is the same statistic for ``d - s`` (the noise realisation alone),
which every amplitude of a family shares.

Usage::

    python scripts/plot_family_chi2.py --root .../HyperWave-outdir --out family_chi2_dof.png
"""

from __future__ import annotations

import argparse
import glob
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

# series -> (sweep folder, waveform subfolder, label, colour, marker, line style);
# colours match the paper's other figures. The polarized control shares the
# burst's green, dashed, so it reads as a variant of the white noise burst.
FAMILIES = {
    "cs": ("cs_snr_sweep", "cs", "Cosmic string", "#7A68A6", "o", "-"),
    "gaussian": ("gaussian_snr_sweep", "gaussian", "Gaussian", "#A60628", "s", "-"),
    "sg": ("sg_snr_sweep", "sg", "Sine-Gaussian", "#348ABD", "D", "-"),
    "wnb": ("wnb_snr_sweep", "wnb", "White-noise burst", "#467821", "^", "-"),
    "wnb_pol": ("wnb_polarized_snr_sweep", "wnb", "White-noise burst, polarized control",
                "#467821", "v", "--"),
}


def load_family(root, folder, sub):
    rows = []
    for path in sorted(glob.glob(os.path.join(root, folder, sub, "run_*.npz"))):
        z = np.load(path, allow_pickle=True)
        n_ifo = z["chi2_dof_ifo"].shape[1]
        n_data = 2 * n_ifo * len(z["freqs"])
        resid = z["chi2_dof"] * z["chi2_ndof"]            # <d - h | d - h> per draw
        rows.append(dict(rho=float(z["inj_snr"]), converged=bool(z["converged"]),
                         chi2=float(np.median(resid / n_data)),
                         chi2_old=float(np.median(z["chi2_dof"])),
                         noise=float(z["chi2_dof_noise"]), n_data=n_data))
    return sorted(rows, key=lambda r: r["rho"])


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--root", required=True, help="folder holding the *_snr_sweep runs")
    p.add_argument("--out", default="family_chi2_dof.png")
    args = p.parse_args()

    plt.style.use("bmh")
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "dejavuserif"})
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=300)

    noise_levels, n_data = set(), set()
    print(f"{'family':>8s} {'rho':>5s} {'conv':>5s} {'old':>8s} {'N_data':>8s}")
    for fam, (folder, sub, label, color, marker, ls) in FAMILIES.items():
        rows = load_family(args.root, folder, sub)
        if not rows:
            raise SystemExit(f"no runs found for {fam} under {args.root}/{folder}")
        rho = [r["rho"] for r in rows]
        chi = [r["chi2"] for r in rows]
        ax.plot(rho, chi, color=color, lw=1.6, ls=ls, zorder=2)
        for r in rows:
            ax.plot(r["rho"], r["chi2"], marker=marker, ms=7, color=color, mec=color,
                    mfc=color if r["converged"] else "white", mew=1.5, ls="none", zorder=3)
            print(f"{fam:>8s} {r['rho']:5.0f} {str(r['converged']):>5s} "
                  f"{r['chi2_old']:8.4f} -> {r['chi2']:.4f}  noise {r['noise']:.4f}")
        noise_levels.add(round(rows[0]["noise"], 6))
        n_data |= {r["n_data"] for r in rows}

    if len(n_data) != 1:
        raise SystemExit(f"runs disagree on N_data: {sorted(n_data)}")
    for lvl in sorted(noise_levels):
        ax.axhline(lvl, color="0.35", ls="--", lw=1.0, zorder=1)
    print(f"N_data = {n_data.pop()}; noise-only chi2_nu = {sorted(noise_levels)}")

    handles = [Line2D([], [], color=c, marker=m, lw=1.6, ls=ls, ms=7, label=l)
               for (_, _, l, c, m, ls) in FAMILIES.values()]
    handles += [Line2D([], [], color="0.3", marker="o", ls="none", label="converged"),
                Line2D([], [], color="0.3", marker="o", mfc="white", ls="none",
                       label="hit step cap"),
                Line2D([], [], color="0.35", ls="--", lw=1.0, label=r"noise only ($d - s$)")]
    ax.legend(handles=handles, loc="upper left", fontsize=10)
    ax.set_xlabel("Injected network SNR", fontsize=13)
    ax.set_ylabel(r"$\chi^2_\nu = \langle d-h|d-h\rangle / N_{\rm data}$ (median)", fontsize=12)
    fig.tight_layout()
    fig.savefig(args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
