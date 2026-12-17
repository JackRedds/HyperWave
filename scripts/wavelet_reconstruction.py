"""Single injection + waveform-agnostic wavelet reconstruction (CPU/GPU).

1. generate detector noise (analytic design PSD) for H1/L1,
2. inject one hand-picked signal, chosen with ``--waveform``:

   ============  ====================================================
   ``bbh``       CBC, IMRPhenomPv2 via the LAL backend (default)
   ``sg``        sine-Gaussian (ml4gw)
   ``cs``        cosmic-string cusp (ml4gw)
   ``gaussian``  Gaussian burst (ml4gw)
   ``wnb``       white-noise burst (ml4gw)
   ============  ====================================================

3. reconstruct it with a variable number of Morlet-Gabor wavelets (Eryn
   reversible-jump MCMC, induced-SNR prior), and
4. report timing and the reconstruction-vs-injection overlap.

The default injections live in ``wavelet_families.py``; the sampler, proposals
and outputs are shared with the other run scripts via ``wavelet_sampling.py``.

Run::

    python scripts/wavelet_reconstruction.py --waveform bbh --device gpu --nsteps 2000
    python scripts/wavelet_reconstruction.py --waveform wnb --device cpu --nsteps 500
    # change the injected signal (any family parameter; repeatable)
    python scripts/wavelet_reconstruction.py --waveform bbh \\
        --inj-param luminosity_distance=400 --inj-param mass_1=50 --inj-param mass_2=40
    # rescale the injection to a target network SNR
    python scripts/wavelet_reconstruction.py --waveform cs --inj-snr 20

To run a grid of injected values use ``wavelet_param_sweep.py``; for injections
drawn from a prior use ``wavelet_injection_campaign.py``.
"""

from __future__ import annotations

import argparse
import time

import wavelet_sampling as ws
from wavelet_families import FAMILIES, injection_parameters, parse_param_overrides


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_argument_group("injection")
    g.add_argument("--waveform", choices=sorted(FAMILIES), default="bbh",
                   help="injected signal family (see the module docstring)")
    g.add_argument("--inj-param", action="append", default=[], metavar="KEY=VALUE",
                   help="override any injected parameter of --waveform (repeatable), e.g. "
                        "--inj-param luminosity_distance=400 --inj-param mass_1=50 "
                        "(bbh also accepts mass_1/mass_2)")
    g.add_argument("--inj-snr", type=float, default=None,
                   help="rescale the injection to this network optimal SNR (via the "
                        "family's amplitude: bbh luminosity_distance, sg/gaussian hrss, "
                        "cs amplitude, wnb int_hdot_squared)")
    g.add_argument("--inj-ra", type=float, default=None, help="override injected RA [rad]")
    g.add_argument("--inj-dec", type=float, default=None, help="override injected Dec [rad]")
    g.add_argument("--inj-psi", type=float, default=None, help="override injected psi [rad]")
    g.add_argument("--noise-seed", type=int, default=None,
                   help="seed for the Gaussian detector-noise realisation only (default: "
                        "--seed); the injected waveform (incl. the wnb burst) and the sampler "
                        "keep using --seed, so varying this changes just the noise")
    g = p.add_argument_group("output")
    g.add_argument("--outfile", type=str, default=None, help="save the run as .npz")
    g.add_argument("--recon-plot", type=str, default=None,
                   help="save reconstruction plots as <base>_<IFO>_fd<ext> (+ _td<ext>)")
    g.add_argument("--backend-file", type=str, default=None,
                   help="stream the chain to this HDF5 file (Eryn HDFBackend) instead of "
                        "RAM -- use for long, high-nleaves runs. Overwritten if it exists")
    g.add_argument("--reference-hours", type=float, default=4.0,
                   help="reference pipeline runtime (hours) for the timing comparison")
    ws.add_sampler_arguments(p)
    args = p.parse_args()
    ws.check_sampler_args(p, args, [args.waveform])

    # --inj-param ra/dec/psi wins over --inj-ra/--inj-dec/--inj-psi
    overrides = {k: v for k, v in (("ra", args.inj_ra), ("dec", args.inj_dec),
                                   ("psi", args.inj_psi)) if v is not None}
    try:
        overrides.update(parse_param_overrides(args.inj_param, args.waveform))
        params = injection_parameters(args.waveform, overrides)
    except ValueError as exc:
        p.error(str(exc))
    amp_key = FAMILIES[args.waveform]["amplitude"]
    if args.inj_snr is not None and amp_key in overrides:
        p.error(f"--inj-snr sets {amp_key} for {args.waveform}; don't also pass it with --inj-param")

    t0 = time.perf_counter()
    noise_seed = args.seed if args.noise_seed is None else args.noise_seed
    prob = ws.build_problem(args, args.waveform, params, noise_seed=noise_seed,
                            torch_seed=args.seed, target_snr=args.inj_snr)
    print(f"[setup] waveform={args.waveform} device={prob['template'].backend_name} "
          f"band=[{args.fmin},{args.fmax}]Hz n_freq={prob['freqs'].size} "
          f"injected_network_SNR={prob['inj_snr']:.1f} ({time.perf_counter() - t0:.2f}s)")
    print("[setup] injection: " + ", ".join(f"{k}={v:.6g}" for k, v in prob["params"].items()))

    ws.gpu_check(args, prob)
    res = ws.run_sampler(args, prob, seed=args.seed, backend_file=args.backend_file,
                         progress=True, benchmark=True)
    ws.print_report(args, prob, res, reference_hours=args.reference_hours)
    if args.recon_plot:
        ws.save_recon_plots(args.recon_plot, prob, res["summ"])
    if args.outfile:
        ws.save_run(args.outfile, args, prob, res)
        print(f"\nsaved -> {args.outfile}")


if __name__ == "__main__":
    main()
