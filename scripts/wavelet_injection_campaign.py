"""Injection campaign: waveform-agnostic wavelet reconstruction of many signals.

Where ``wavelet_reconstruction.py`` injects *one* hand-picked signal, this script
draws the source parameters of ``N`` signals from a prior and reconstructs each:

1. draw the parameters of injection ``i`` from the family's prior (bilby
   ``PriorDict``; defaults in ``wavelet_families.py``, override any of them with
   ``--prior-file``), optionally rescaling the amplitude to a network SNR drawn
   from ``--snr-range``,
2. generate an independent detector-noise realisation and inject the signal,
3. reconstruct it (same sampler/proposal options as ``wavelet_reconstruction.py``,
   shared via ``wavelet_sampling.py``), and
4. save ``inj_XXXX.npz`` per injection plus a campaign summary
   (``campaign_summary.json`` and an overlap-vs-SNR plot) in ``--outdir``.

Injection ``i`` uses its own child seed stream (``SeedSequence(seed).spawn(N)[i]``)
for the parameter draw, the noise, torch and the sampler, so any subset of indices
can be run independently (e.g. one per SLURM array task) with identical results.
Finished injections are skipped on re-runs (``--no-resume`` to redo them).

Run::

    # look at the drawn parameters/SNRs without sampling
    python scripts/wavelet_injection_campaign.py --waveform sg --n-injections 20 --dry-run
    # full campaign on the GPU
    python scripts/wavelet_injection_campaign.py --waveform sg --n-injections 20 \\
        --device gpu --proposal flowfisher --outdir results/sg_campaign
    # one injection per SLURM array task, then aggregate
    python scripts/wavelet_injection_campaign.py ... --indices $SLURM_ARRAY_TASK_ID
    python scripts/wavelet_injection_campaign.py ... --summarize-only
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import time

import numpy as np

import wavelet_sampling as ws
from wavelet_families import FAMILIES, build_prior, draw_parameters


def draw_injection(args, prior, seed_seq):
    """Parameters, integer seed and target SNR (or None) of one injection."""
    rng = np.random.default_rng(seed_seq)
    params = draw_parameters(prior, args.waveform, rng)
    seed = int(rng.integers(0, 2**31 - 1))
    target_snr = float(rng.uniform(*args.snr_range)) if args.snr_range is not None else None
    return params, seed, target_snr


def summarize(outdir):
    """Aggregate every ``inj_*.npz`` in ``outdir`` into a JSON table + plot."""
    rows = []
    for path in sorted(glob.glob(os.path.join(outdir, "inj_*.npz"))):
        r = np.load(path, allow_pickle=False)
        vals, counts = np.unique(r["nleaves"], return_counts=True)
        q = lambda a: [float(np.percentile(a, p)) for p in (5, 50, 95)] if a.size else [np.nan] * 3  # noqa: E731
        rows.append(dict(
            index=int(r["index"]), seed=int(r["seed"]), waveform=str(r["waveform"]),
            injection=json.loads(str(r["injection"])), inj_snr=float(r["inj_snr"]),
            overlap_5_50_95=q(r["overlap"]), rec_snr_5_50_95=q(r["rec_snr"]),
            nwavelets_mode=int(vals[np.argmax(counts)]), converged=bool(r["converged"]),
            sampled_steps=int(r["sampled_steps"]), sample_seconds=float(r["sample_seconds"]),
            im_acc=float(r["im_acc"]), rj_acc=float(r["rj_acc"]), file=os.path.basename(path)))
    if not rows:
        print(f"[summary] no inj_*.npz in {outdir}")
        return rows
    with open(os.path.join(outdir, "campaign_summary.json"), "w") as fh:
        json.dump(rows, fh, indent=1)

    snr = np.array([r["inj_snr"] for r in rows])
    ov = np.array([r["overlap_5_50_95"] for r in rows])
    print(f"\n========== CAMPAIGN ({len(rows)} injections) ==========")
    print(f"{'idx':>5} {'inj SNR':>8} {'overlap med [90%]':>24} {'rec SNR':>8} {'D':>3} "
          f"{'conv':>5} {'min':>6}")
    for r in rows:
        o = r["overlap_5_50_95"]
        print(f"{r['index']:5d} {r['inj_snr']:8.1f} {o[1]:8.3f} [{o[0]:.3f}, {o[2]:.3f}] "
              f"{r['rec_snr_5_50_95'][1]:8.1f} {r['nwavelets_mode']:3d} "
              f"{'yes' if r['converged'] else 'no':>5} {r['sample_seconds'] / 60:6.1f}")
    print(f"median overlap over injections: {np.nanmedian(ov[:, 1]):.3f}   "
          f"converged: {sum(r['converged'] for r in rows)}/{len(rows)}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.errorbar(snr, ov[:, 1], yerr=[ov[:, 1] - ov[:, 0], ov[:, 2] - ov[:, 1]],
                fmt="o", ms=4, capsize=2)
    ax.set_xlabel("injected network SNR")
    ax.set_ylabel("network overlap (median, 90% CI)")
    ax.set_ylim(min(0.0, float(np.nanmin(ov[:, 0]))), 1.02)
    ax.set_title(f"{rows[0]['waveform']} wavelet reconstruction, {len(rows)} injections")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "campaign_overlap_vs_snr.png"), dpi=150)
    plt.close(fig)
    print(f"summary -> {os.path.join(outdir, 'campaign_summary.json')} "
          f"(+ campaign_overlap_vs_snr.png)")
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_argument_group("campaign")
    g.add_argument("--waveform", choices=sorted(FAMILIES), required=True,
                   help="source family to inject")
    g.add_argument("--n-injections", type=int, default=10)
    g.add_argument("--indices", type=int, nargs="+", default=None,
                   help="run only these injection indices (e.g. $SLURM_ARRAY_TASK_ID); "
                        "default: all of range(n-injections)")
    g.add_argument("--prior-file", type=str, default=None,
                   help="bilby .prior file; its entries replace the family defaults")
    g.add_argument("--snr-range", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                   help="rescale each injection's amplitude parameter so its network "
                        "optimal SNR is uniform in [LO, HI] (default: use the drawn amplitude)")
    g.add_argument("--outdir", type=str, default="results/injection_campaign")
    g.add_argument("--no-resume", dest="resume", action="store_false", default=True,
                   help="re-run injections whose inj_XXXX.npz already exists")
    g.add_argument("--dry-run", action="store_true",
                   help="draw and inject only: print the parameters and SNRs, no sampling")
    g.add_argument("--summarize-only", action="store_true",
                   help="only aggregate existing inj_*.npz in --outdir")
    g.add_argument("--recon-plots", action="store_true",
                   help="save per-injection FD/TD reconstruction plots")
    g.add_argument("--hdf-backend", action="store_true",
                   help="stream each chain to <outdir>/inj_XXXX_chain.h5 (Eryn HDFBackend) "
                        "instead of RAM -- use for long, high-nleaves runs")
    g.add_argument("--progress", action="store_true", help="show Eryn's progress bar")
    ws.add_sampler_arguments(p)
    args = p.parse_args()
    ws.check_sampler_args(p, args, [args.waveform])
    os.makedirs(args.outdir, exist_ok=True)
    if args.summarize_only:
        summarize(args.outdir)
        return

    prior = build_prior(args.waveform, args.prior_file)
    fam = FAMILIES[args.waveform]
    print(f"[prior] {args.waveform}:")
    for k in fam["parameters"]:
        print(f"    {k:>20s}: {prior[k]}")
    if args.snr_range is not None:
        print(f"    amplitude '{fam['amplitude']}' rescaled to SNR ~ U{tuple(args.snr_range)}")

    seed_seqs = np.random.SeedSequence(args.seed).spawn(args.n_injections)
    indices = args.indices if args.indices is not None else range(args.n_injections)
    bad = [i for i in indices if not 0 <= i < args.n_injections]
    if bad:
        p.error(f"injection indices {bad} outside range({args.n_injections})")
    checked_gpu = False
    for i in indices:
        path = os.path.join(args.outdir, f"inj_{i:04d}.npz")
        if args.resume and os.path.exists(path) and not args.dry_run:
            print(f"[inj {i}] exists, skipping ({path})")
            continue

        params, seed, target_snr = draw_injection(args, prior, seed_seqs[i])
        t0 = time.perf_counter()
        prob = ws.build_problem(args, args.waveform, params, noise_seed=seed, torch_seed=seed,
                                target_snr=target_snr)
        pstr = "  ".join(f"{k}={v:.4g}" for k, v in prob["params"].items())
        print(f"\n[inj {i}] seed={seed} injected_network_SNR={prob['inj_snr']:.1f}"
              + (f" (target {target_snr:.1f})" if target_snr is not None else "")
              + f" ({time.perf_counter() - t0:.2f}s)\n    {pstr}")
        if args.dry_run:
            continue

        if not checked_gpu:
            ws.gpu_check(args, prob)
            checked_gpu = True
        backend_file = (os.path.join(args.outdir, f"inj_{i:04d}_chain.h5")
                        if args.hdf_backend else None)
        res = ws.run_sampler(args, prob, seed=seed, backend_file=backend_file,
                             progress=args.progress)
        ws.print_report(args, prob, res)
        ws.save_run(path, args, prob, res, index=i)
        if args.recon_plots:
            ws.save_recon_plots(os.path.join(args.outdir, f"inj_{i:04d}.png"), prob, res["summ"])
        del res, prob
        ws.free_device_memory()

    if not args.dry_run:
        summarize(args.outdir)


if __name__ == "__main__":
    main()
