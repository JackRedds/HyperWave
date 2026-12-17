"""Shared machinery for the wavelet-reconstruction run scripts.

Everything needed to go from "inject these parameters" to "posterior wavelet
reconstruction on disk" lives here, so the run scripts only decide *which*
injections to run:

* ``wavelet_reconstruction.py``     one hand-picked injection,
* ``wavelet_injection_campaign.py`` injections drawn from a prior,
* ``wavelet_param_sweep.py``        a grid of injections (runs the first one per point).

Pipeline for one run::

    prob = build_problem(args, waveform, params, noise_seed=..., torch_seed=..., target_snr=...)
    gpu_check(args, prob)                       # GPU likelihood vs a CPU twin
    res = run_sampler(args, prob, seed=...)     # Eryn RJ-MCMC + reconstruction summary
    print_report(args, prob, res)
    save_run(path, args, prob, res)             # npz read by the sweep/plot scripts
    save_recon_plots(path, prob, res["summ"])

The reconstruction uses the GPU-friendly batched path: a single Eryn branch with
``vectorize=True, provide_groups=True`` hands *all* active wavelets across *all*
walkers to :meth:`WaveletLikelihood.grouped_log_like` in one call. By default the
sky (ra, dec, psi, ellipticity) is a second, fixed-dimension branch sampled
alongside the wavelets; ``--fixed-sky`` holds it at the injected values.
"""

from __future__ import annotations

import gc
import json
import os
import time

import numpy as np

# Eryn (current releases) still call np.in1d, removed in NumPy 2.0.
if not hasattr(np, "in1d"):
    np.in1d = np.isin

import torch  # noqa: E402
from eryn.ensemble import EnsembleSampler  # noqa: E402
from eryn.moves import DistributionGenerateRJ, GaussianMove, MTDistGenMoveRJ  # noqa: E402
from eryn.state import State  # noqa: E402

from hyperwave.detectors.lvk import DetectorNoise, GW  # noqa: E402
from hyperwave.detectors.waveforms import WaveletTemplate, network_optimal_snr  # noqa: E402
from hyperwave.inference import (  # noqa: E402
    FlowTrainingCallback,
    WaveletConvergenceStopping,
    WaveletFisherMove,
    WaveletHalfCycleMove,
    WaveletSkyRingMove,
    build_flow_proposal,
    build_guided_birth,
    build_mf_birth,
    build_wavelet_priors,
    guided_initial_wavelets,
    make_flow_distribution_move,
    make_flow_rj_move,
)
from hyperwave.likelihoods import WaveletLikelihood  # noqa: E402
from hyperwave.ml4gw import torch_cuda_available  # noqa: E402
from hyperwave.plots import wavelet_reconstruction as wr  # noqa: E402

from wavelet_families import DETECTORS, FAMILIES, TRIGGER_TIME  # noqa: E402

PROPOSALS = ["standard", "guided", "flow", "fisher", "priorfisher", "flowfisher",
             "fisherflow", "mffisher", "mlflow"]
# proposals that warm-start the wavelets near the signal (data-informed init)
GUIDED_INIT = {"guided", "flow", "fisher", "priorfisher", "flowfisher", "mffisher", "mlflow"}
# proposals run with the BayesWave-style hot, adaptive ladder (Tmax = inf)
ADAPTIVE_LADDER = {"fisher", "priorfisher", "flowfisher"}
# local Gaussian in-model step on (t0, f0, Q, snr, phase)
SIGNAL_STEP = np.array([0.05, 5.0, 1.0, 1.0, 0.3])


# ====================================================================== CLI
def add_sampler_arguments(p):
    """Data, prior, sampler and proposal options shared by every run script."""
    g = p.add_argument_group("data")
    g.add_argument("--device", choices=["cpu", "gpu"], default="cpu",
                   help="device for the likelihood (NumPy or CuPy)")
    g.add_argument("--duration", type=float, default=4.0)
    g.add_argument("--fs", type=float, default=2048.0)
    g.add_argument("--fmin", type=float, default=20.0)
    g.add_argument("--fmax", type=float, default=512.0)
    g.add_argument("--polarized", action="store_true",
                   help="wnb only: build h_cross from the same noise as h_plus (ml4gw "
                        "WhiteNoiseBurst(polarized=True)), so the burst is elliptically "
                        "polarized like the wavelet model instead of unpolarized")

    g = p.add_argument_group("wavelet model")
    g.add_argument("--nleaves-max", type=int, default=20)
    g.add_argument("--snr-max", type=float, default=100.0,
                   help="upper bound of the per-wavelet SNR prior (pre-projection, network "
                        "reference PSD, unit antenna response); used by the prior and by "
                        "every birth/flow proposal. A single component carrying an injection "
                        "needs about rho_inj / g, g the network antenna factor, so the cap "
                        "must exceed that")
    g.add_argument("--rho-star", type=float, default=5.0,
                   help="peak of the per-wavelet induced-SNR prior (rho_*); raise "
                        "(e.g. 8-10) to allow higher per-wavelet SNR / more recovered power")
    g.add_argument("--sample-sky", dest="sample_sky", action="store_true", default=True,
                   help="sample sky position ra/dec/psi/ellipticity (default)")
    g.add_argument("--fixed-sky", dest="sample_sky", action="store_false",
                   help="hold the sky fixed at the injected values (fast single-branch path)")

    g = p.add_argument_group("sampler")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--nwalkers", type=int, default=50)
    g.add_argument("--ntemps", type=int, default=10)
    g.add_argument("--nsteps", type=int, default=2000,
                   help="sampling steps (the hard cap when --converge is on)")
    g.add_argument("--burn", type=int, default=None, help="burn-in steps (default nsteps/2)")
    g.add_argument("--thin", type=int, default=1,
                   help="store every Nth sample (thin_by) -- caps the in-memory "
                        "chain so long, high-nleaves runs do not OOM")
    g.add_argument("--sky-step", type=float, default=0.01,
                   help="std [rad] of the sky-only Gaussian move on ra/dec/psi "
                        "(half that on ellipticity)")
    g.add_argument("--converge", dest="converge", action="store_true", default=True,
                   help="stop on autocorrelation + model-order convergence (default; "
                        "nsteps is the cap)")
    g.add_argument("--no-converge", dest="converge", action="store_false",
                   help="disable convergence stopping and run exactly nsteps")
    g.add_argument("--check-every", type=int, default=200,
                   help="convergence check cadence (sampler iterations)")
    g.add_argument("--autocorr-mult", type=float, default=50.0,
                   help="require chain length > autocorr_mult * tau")
    g.add_argument("--target-ess", type=float, default=2000.0,
                   help="require effective sample size above this")
    g.add_argument("--pd-tol", type=float, default=0.02,
                   help="split-half total-variation tolerance on p(n_wavelets)")
    g.add_argument("--draws", type=int, default=800,
                   help="posterior draws used for the reconstruction-vs-injection comparison")
    g.add_argument("--torch-threads", type=int, default=4,
                   help="torch CPU threads (torch.set_num_threads); 1-4 beat the all-cores "
                        "default for the small adaptive flow. 0 keeps torch's default")

    g = p.add_argument_group("proposals")
    g.add_argument("--proposal", choices=PROPOSALS, default="standard",
                   help="'standard' = prior-draw RJ births; 'guided' = data-informed "
                        "time-frequency births; 'fisher' = guided births + BayesWave-style "
                        "local Fisher + half-cycle in-model moves; 'priorfisher' = prior-draw "
                        "births + the same Fisher in-model cascade and temperature ladder; "
                        "'flow' = learned normalizing-flow proposals for births and parameters "
                        "(+guided warm start); 'flowfisher' = flow births + Fisher in-model; "
                        "'fisherflow' = guided births + Fisher + in-model flow; "
                        "'mffisher' = matched-filter births (data-fitted SNR+phase) + Fisher "
                        "in-model; 'mlflow' = pretrained source-agnostic wavelet flow loaded "
                        "from --mlflow-ckpt + Fisher in-model")
    g.add_argument("--mlflow-ckpt", type=str, default=None,
                   help="path to a flow_birth.pt checkpoint (required by --proposal mlflow)")
    g.add_argument("--num-try", type=int, default=1,
                   help="multiple-try births (proposal=fisher/mffisher): propose N candidate "
                        "wavelets per birth and keep the best by likelihood (N>1)")
    g.add_argument("--stretch", type=float, default=0.0,
                   help="weight (0-1) of an affine-invariant group-stretch ensemble move on "
                        "the signal block (BayesWave-DE analogue). 0 disables; 0.3 is a good "
                        "starting share")
    g.add_argument("--stretch-a", type=float, default=2.0,
                   help="stretch move scale parameter a (eryn default 2.0)")
    g.add_argument("--stretch-friends", type=int, default=40,
                   help="GroupStretchMove: size of the reference 'friends' group")
    g.add_argument("--stretch-update", type=int, default=50,
                   help="GroupStretchMove: refresh the friends group every N iters")
    g.add_argument("--flow-train-temps", choices=["cold", "all"], default="cold",
                   help="chains that train the flow: cold (T=0, paper default) or all "
                        "(hot chains broaden the proposal; may aid tempering exchange)")
    g.add_argument("--flow-train-every", type=int, default=50,
                   help="retrain the flow (mlflow: refresh its residual) every N iterations")
    g.add_argument("--flow-epochs", type=int, default=200,
                   help="max epochs per flow retrain")
    g.add_argument("--flow-spec", type=str, default="nsf6",
                   help="pocomc flow preset for the adaptive flow, e.g. nsf3 or nsf6")
    g.add_argument("--flow-device", choices=["cpu", "gpu"], default="cpu",
                   help="device for the adaptive flow, independent of --device (which "
                        "places the likelihood). The 5-D flow benchmarks faster on CPU")
    g.add_argument("--init", choices=["default", "amortized"], default="default",
                   help="'amortized' = initialise walker states (D and leaves) from "
                        "the trained amortized flow p(D, theta | whitened data)")
    g.add_argument("--init-ckpt", type=str, default="results/amortized_flow.pt",
                   help="amortized-flow checkpoint (--init amortized)")
    return p


def check_sampler_args(p, args, waveforms):
    """Validate the shared options (``waveforms``: the families this invocation injects)."""
    if args.polarized and set(waveforms) != {"wnb"}:
        p.error("--polarized only applies to --waveform wnb")
    if args.fmax >= args.fs / 2:
        # the PSD is zero at Nyquist, which turns the SNR, the SNR rescaling and
        # the likelihood into NaN
        p.error(f"--fmax must be below Nyquist (fs/2 = {args.fs / 2:g} Hz)")
    if args.proposal == "mlflow" and not args.mlflow_ckpt:
        p.error("--proposal mlflow requires --mlflow-ckpt PATH "
                "(train one with examples/ml/train_wavelet_flow.py)")
    if args.torch_threads > 0:
        torch.set_num_threads(args.torch_threads)


# ====================================================================== problem
def make_injector(args, waveform, noise_seed):
    """Gaussian design-PSD noise (seeded with ``noise_seed``) and a ``GW`` injector."""
    fam = FAMILIES[waveform]
    noise = DetectorNoise(args.duration, args.fs, TRIGGER_TIME, DETECTORS,
                          minimum_frequency=args.fmin, maximum_frequency=args.fmax)
    noise.generate_noise(real_noise=False, seed=noise_seed)
    kw = {} if fam["waveform_backend"] is None else {"waveform_backend": fam["waveform_backend"]}
    if args.polarized:
        kw["generator_kwargs"] = {"polarized": True}
    injector = GW(noise, approximant=fam["approximant"], reference_frequency=50.0,
                  parameters=fam["parameters"],
                  static_parameters={"geocent_time": TRIGGER_TIME}, **kw)
    return noise, injector


def pure_signal(injector, theta, torch_seed):
    """Noise-free projected signal (n_ifo, n_freq_masked); doesn't touch the data.

    ml4gw's WhiteNoiseBurst draws its noise with an unseeded torch.randn, so torch is
    seeded before every generation: the injected signal, the "pure signal" used for
    the SNR and the CPU gpu-check twin then all see the SAME waveform.
    """
    torch.manual_seed(torch_seed)
    return injector.make_injections_to_ifo_batch(np.array([theta]))[0]


def build_problem(args, waveform, params, *, noise_seed, torch_seed, target_snr=None,
                  device=None):
    """Noise + injection of ``params`` + wavelet likelihood.

    ``target_snr`` rescales the family's amplitude parameter so the network optimal
    SNR hits it (the returned ``params`` are the rescaled ones). ``device`` defaults
    to ``args.device``.
    """
    fam = FAMILIES[waveform]
    device = args.device if device is None else device
    params = dict(params)
    noise, injector = make_injector(args, waveform, noise_seed)
    theta = lambda: [params[k] for k in fam["parameters"]]  # noqa: E731

    f, asd0 = injector.detector_asd_masked(0)
    psd = np.array([asd0**2, injector.detector_asd_masked(1)[1] ** 2])
    df = f[1] - f[0]

    # the SNR is noise-independent, so rescale before injecting
    if target_snr is not None:
        snr0 = network_optimal_snr(pure_signal(injector, theta(), torch_seed), psd, df)
        params[fam["amplitude"]] *= (target_snr / snr0) ** (1.0 / fam["snr_power"])

    torch.manual_seed(torch_seed)
    injector.make_injections_to_ifo(theta())  # add the signal to the data
    data = np.array([injector.detector_data_fd(0), injector.detector_data_fd(1)])
    signal = pure_signal(injector, theta(), torch_seed)
    inj_snr = network_optimal_snr(signal, psd, df)

    template = WaveletTemplate(
        DETECTORS, injector.frequency_array_unmasked(), args.duration,
        start_time=noise.start_time, minimum_frequency=args.fmin, maximum_frequency=args.fmax,
        reference_time=TRIGGER_TIME, psd=psd, amplitude_param="snr", gpu=device == "gpu",
    )
    likelihood = WaveletLikelihood(data=data, psd=psd, template=template)
    return dict(waveform=waveform, params=params, ellipticity=fam["ellipticity"](params),
                target_snr=target_snr, noise_seed=noise_seed, torch_seed=torch_seed,
                template=template, likelihood=likelihood, inj_snr=inj_snr, df=df, freqs=f,
                psd=psd, true_signal=signal, data=data)


def gpu_check(args, prob):
    """GPU likelihood must match a CPU twin built from the same injection (no-op on CPU)."""
    if prob["template"].backend_name == "numpy":
        return
    twin = build_problem(args, prob["waveform"], prob["params"], noise_seed=prob["noise_seed"],
                         torch_seed=prob["torch_seed"], device="cpu")
    data, data_cpu = prob["data"], twin["data"]
    # separates "the twin injected different data" from "the likelihoods differ"
    data_diff = float(np.max(np.abs(data - data_cpu))) / float(np.max(np.abs(data_cpu)))
    print(f"[gpu-check] max|data GPU-problem - CPU-twin| rel = {data_diff:.2e} "
          f"(NaN in data: GPU-problem {int(np.isnan(data).sum())}, "
          f"CPU-twin {int(np.isnan(data_cpu).sum())})")
    rng = np.random.default_rng(123)
    k = [3, 1, 5, 2, 4]
    M = sum(k)
    w = np.column_stack([
        rng.uniform(0.5, 3.5, M), rng.uniform(args.fmin + 5, args.fmax - 5, M),
        rng.uniform(2, 20, M), rng.uniform(5, 20, M), rng.uniform(0, 2 * np.pi, M)])
    wg = np.concatenate([np.full(n, i) for i, n in enumerate(k)])
    lg, lc = prob["likelihood"], twin["likelihood"]
    if args.sample_sky:
        ex = np.column_stack([rng.uniform(0, 2 * np.pi, len(k)), rng.uniform(-1, 1, len(k)),
                              rng.uniform(0, np.pi, len(k)), rng.uniform(-1, 1, len(k))])
        eg = np.arange(len(k))
        a = lg.grouped_log_like_sky([w, ex], [wg, eg], n_groups=len(k))
        b = lc.grouped_log_like_sky([w, ex], [wg, eg], n_groups=len(k))
    else:
        sky = _fixed_sky(prob)
        a = lg.grouped_log_like(w, wg, *sky)
        b = lc.grouped_log_like(w, wg, *sky)
    rel = float(np.max(np.abs(a - b))) / max(float(np.max(np.abs(b))), 1e-300)
    print(f"[gpu-check] max|GPU-CPU| rel log-like diff = {rel:.2e}")
    if not np.isfinite(rel):
        print(f"[gpu-check] GPU log-likes: {np.asarray(a)}")
        print(f"[gpu-check] CPU log-likes: {np.asarray(b)}")
    assert rel < 1e-6, "GPU and CPU likelihoods disagree!"


def _fixed_sky(prob):
    p = prob["params"]
    return p["ra"], p["dec"], p["psi"], prob["ellipticity"]


# ====================================================================== sampler
def _branches(args, spec, likelihood, sky):
    """Branch layout, base Gaussian moves and log-likelihood for sampled / fixed sky."""
    lmax = args.nleaves_max
    if args.sample_sky:
        # Two branches: variable wavelets (RJ) + a fixed-dim sky leaf per walker, with
        # separate (Gibbs) moves: a joint move has to get both right at once, and a sky
        # jump of ~6 deg alone is rejected at these SNRs, so the cold chain almost never
        # proposed a new sky position (spiky sky maps).
        b = dict(names=["signal", "extrinsic"], ndims={"signal": 5, "extrinsic": 4},
                 nmax={"signal": lmax, "extrinsic": 1}, nmin={"signal": 0, "extrinsic": 1})
        b["moves"] = [
            (GaussianMove({"signal": np.diag(SIGNAL_STEP**2)}, gibbs_sampling_setup="signal"), 0.5),
            (GaussianMove({"extrinsic": np.diag((args.sky_step * np.array([1.0, 1.0, 1.0, 0.5])) ** 2)},
                          gibbs_sampling_setup="extrinsic"), 0.5),
        ]
        b["log_like"] = lambda params, groups: likelihood.grouped_log_like_sky(params, groups)
    else:
        # Single branch, sky fixed at the injected values (fast path).
        b = dict(names=["signal"], ndims={"signal": 5}, nmax={"signal": lmax}, nmin={"signal": 0})
        b["moves"] = [(GaussianMove({"signal": np.diag(SIGNAL_STEP**2)}), 1.0)]
        b["log_like"] = lambda params, groups: likelihood.grouped_log_like(params, groups, *sky)
    b["priors"] = {n: spec["priors"][n] for n in b["names"]}
    return b


def _initial_state(args, prob, spec, rng):
    nt, nw, lmax = args.ntemps, args.nwalkers, args.nleaves_max
    coords = {"signal": spec["priors"]["signal"].rvs(size=nt * nw * lmax).reshape(nt, nw, lmax, 5)}
    inds = {"signal": np.zeros((nt, nw, lmax), bool)}
    if args.sample_sky:
        coords["extrinsic"] = spec["priors"]["extrinsic"].rvs(size=nt * nw).reshape(nt, nw, 1, 4)
        inds["extrinsic"] = np.ones((nt, nw, 1), bool)
    for it in range(nt):
        for iw in range(nw):
            inds["signal"][it, iw, : int(rng.integers(1, 6))] = True

    if args.proposal in GUIDED_INIT:  # warm-start the wavelets near the signal
        coords["signal"] = guided_initial_wavelets(
            prob["template"], prob["data"], prob["psd"], spec, (nt, nw, lmax), rng)
    if args.init == "amortized":  # D and leaves straight from p(D, theta | data)
        coords["signal"], inds["signal"] = amortized_initial_state(
            args.init_ckpt, prob["data"], prob["psd"], prob["df"], nt, nw, lmax, rng)
    return coords, inds


def _fisher_cascade(args, template):
    """BayesWave-style in-model cascade (Fisher dominant + half-cycle [+ sky-ring]),
    optionally sharing weight with a group-stretch ensemble move."""
    if args.sample_sky:
        cascade = [
            (WaveletFisherMove(branch_name="signal"), 0.7),
            (WaveletHalfCycleMove(branch_name="signal"), 0.1),
            (WaveletSkyRingMove(template.detector_names, template.reference_time,
                                branch_name="extrinsic"), 0.1),
        ]
    else:
        cascade = [(WaveletFisherMove(branch_name="signal"), 0.8),
                   (WaveletHalfCycleMove(branch_name="signal"), 0.1)]
    if args.stretch:
        # BayesWave-DE analogue for the RJ leaf model: a GroupStretchMove (a plain
        # red-blue StretchMove would need 2*nleaves_max*5 ~ 400 walkers), Gibbs-
        # restricted to "signal"; it captures the amp/phase/Q/t0 correlations the
        # per-leaf Fisher move misses.
        from hyperwave.inference.wavelet_proposals import WaveletGroupStretchMove
        stretch = WaveletGroupStretchMove(
            nfriends=args.stretch_friends, n_iter_update=args.stretch_update,
            gibbs_sampling_setup="signal", a=args.stretch_a)
        cascade = [(m, w * (1.0 - args.stretch)) for (m, w) in cascade]
        cascade.append((stretch, args.stretch))
        print(f"[stretch] wavelet group-stretch on signal "
              f"(weight={args.stretch}, a={args.stretch_a}, nfriends={args.stretch_friends})")
    return cascade


def _adaptive_flow(args):
    device = "cuda" if (args.flow_device == "gpu" and torch_cuda_available()) else "cpu"
    flow = build_flow_proposal(args.duration, snr_bounds=(0.0, args.snr_max),
                               minimum_frequency=args.fmin, maximum_frequency=args.fmax,
                               device=device, train_config={"epochs": args.flow_epochs},
                               flow=args.flow_spec)
    flow_branch = {"signal": flow}
    callback = FlowTrainingCallback(
        flow_branch, every=args.flow_train_every, verbose=True,
        temperature_indices=(0,) if args.flow_train_temps == "cold" else None)
    return flow_branch, dict(update_fn=callback, update_iterations=args.flow_train_every), device


def _mlflow_births(args, prob, spec, b):
    """Pretrained source-agnostic flow (Path A) as an exact-MH birth proposal, with its
    residual context refreshed from the cold chain every ``--flow-train-every`` steps."""
    from hyperwave.detectors.waveforms.wavelets import amplitude_from_snr, morlet_gabor_fd
    from hyperwave.ml.proposals import WaveletFlowDistribution, load_flow_model
    device = "cuda" if (args.device == "gpu" and torch_cuda_available()) else "cpu"
    data, psd = prob["data"], prob["psd"]
    flow_birth = WaveletFlowDistribution(load_flow_model(args.mlflow_ckpt, device=device),
                                         device=device)
    flow_birth.set_residual(data)  # initial: residual == data
    rj_gen = {"signal": flow_birth}
    if "extrinsic" in b["names"]:
        rj_gen["extrinsic"] = spec["extrinsic"]
    rj_moves = DistributionGenerateRJ(rj_gen, nleaves_max=b["nmax"], nleaves_min=b["nmin"])
    # masked grid: the unmasked template.frequency_array is longer than psd[0]
    fvec = prob["template"].frequency_array_masked()

    def refresh_residual(iter_idx, last_sample, sampler_):
        # residual = data minus the cold-walker-0 wavelet model
        try:
            leaves = last_sample.branches["signal"].coords
            live = leaves[0, 0][last_sample.branches["signal"].inds[0, 0]]
            if live.shape[0] == 0:
                flow_birth.set_residual(data)
                return
            s_ref = np.interp(live[:, 1], fvec, psd[0])
            amps = amplitude_from_snr(live[:, 3], live[:, 1], live[:, 2], s_ref)
            h_p = np.sum(morlet_gabor_fd(fvec, live[:, 0], live[:, 1], live[:, 2], amps,
                                         live[:, 4]), axis=0)
            flow_birth.set_residual(data - np.broadcast_to(h_p, data.shape))
        except Exception as exc:  # pragma: no cover - keep sampler running
            print(f"[mlflow] residual refresh skipped: {exc}")

    print(f"[mlflow] device={device} pretrained flow={args.mlflow_ckpt}")
    return rj_moves, dict(update_fn=refresh_residual, update_iterations=args.flow_train_every)


def build_moves(args, prob, spec, b):
    """In-model moves, RJ moves and update-callback kwargs for ``args.proposal``."""
    template, data, psd = prob["template"], prob["data"], prob["psd"]
    nmax, nmin = b["nmax"], b["nmin"]
    base = b["moves"]
    damped = [(m, 0.1 * w) for (m, w) in base]   # base Gaussian moves under a cascade
    update = {}
    proposal = args.proposal

    if proposal == "standard":
        return base, True, update

    if proposal in ("guided", "fisher", "mffisher"):
        if proposal == "mffisher":
            births = build_mf_birth(template, data, psd, spec, snr_bounds=(0.0, args.snr_max))
            print("[rj] matched-filter births: data-fitted SNR + phase")
        else:
            births = build_guided_birth(template, data, psd, spec, snr_bounds=(0.0, args.snr_max))
        if proposal != "guided" and args.num_try > 1:
            # Multiple-try births: num_try candidates per birth, one kept by likelihood.
            # MTDistGenMoveRJ changes ONE model at a time, so it gets only the signal
            # generator and is Gibbs-restricted to "signal"; the nleaves bounds still
            # cover every branch eryn iterates (incl. the fixed extrinsic leaf).
            mt_kw = dict(num_try=args.num_try, nleaves_max=nmax, nleaves_min=nmin)
            if "extrinsic" in b["names"]:
                mt_kw["gibbs_sampling_setup"] = "signal"
            rj = MTDistGenMoveRJ({"signal": births["signal"]}, **mt_kw)
            print(f"[rj] multiple-try births: num_try={args.num_try} (signal branch)")
        else:
            rj = DistributionGenerateRJ({n: births[n] for n in b["names"]},
                                        nleaves_max=nmax, nleaves_min=nmin)
        moves = base if proposal == "guided" else _fisher_cascade(args, template) + damped
        return moves, rj, update

    if proposal == "priorfisher":
        # Births/deaths drawn from the prior itself (q = pi, so the Hastings factor
        # cancels) + the Fisher cascade; compare with 'fisher' to isolate guided vs
        # prior births.
        rj = DistributionGenerateRJ(dict(spec["priors"]), nleaves_max=nmax, nleaves_min=nmin)
        print("[priorfisher] prior births + Fisher in-model")
        return _fisher_cascade(args, template) + damped, rj, update

    if proposal == "mlflow":
        rj, update = _mlflow_births(args, prob, spec, b)
        return _fisher_cascade(args, template) + damped, rj, update

    # adaptive-flow proposals
    flow_branch, update, device = _adaptive_flow(args)
    flow_inmodel = lambda w: (make_flow_distribution_move(  # noqa: E731
        flow_branch, gibbs_sampling_setup="signal"), w)
    flow_rj_gen = dict(flow_branch)
    if "extrinsic" in b["names"]:
        flow_rj_gen["extrinsic"] = spec["extrinsic"]

    if proposal == "fisherflow":
        # isolation config: guided births exactly as in 'fisher' + an in-model flow
        births = build_guided_birth(template, data, psd, spec, snr_bounds=(0.0, args.snr_max))
        rj = DistributionGenerateRJ({n: births[n] for n in b["names"]},
                                    nleaves_max=nmax, nleaves_min=nmin)
        moves = [flow_inmodel(0.3)] + _fisher_cascade(args, template) + damped
        print(f"[fisherflow] device={device} guided births + Fisher cascade + in-model flow "
              f"(w=0.3), train_every={args.flow_train_every}")
    elif proposal == "flowfisher":
        # learned-flow births (efficient RJ) + the Fisher in-model cascade
        rj = make_flow_rj_move(flow_rj_gen, nleaves_max=nmax, nleaves_min=nmin)
        moves = _fisher_cascade(args, template) + damped
        print(f"[flowfisher] device={device} flow births + Fisher in-model, "
              f"train_every={args.flow_train_every}")
    elif proposal == "flow":
        # learned flow for births/deaths and in-model (signal only) + local Gaussian
        rj = make_flow_rj_move(flow_rj_gen, nleaves_max=nmax, nleaves_min=nmin)
        moves = [flow_inmodel(0.5)] + base
        print(f"[flow] device={device} train_every={args.flow_train_every}")
    else:
        raise ValueError(f"unknown proposal {proposal!r}")
    return moves, rj, update


def run_sampler(args, prob, *, seed, backend_file=None, progress=True, benchmark=False):
    """Eryn RJ-MCMC wavelet reconstruction of ``prob``; returns timings, chain
    summaries and the reconstruction-vs-injection summary (``res["summ"]``)."""
    template, likelihood = prob["template"], prob["likelihood"]
    spec = build_wavelet_priors(duration=args.duration, minimum_frequency=args.fmin,
                                maximum_frequency=args.fmax, nleaves_max=args.nleaves_max,
                                amplitude_param="snr", rho_star=args.rho_star,
                                snr_bounds=(0.0, args.snr_max))
    rng = np.random.default_rng(seed)
    nt, nw, lmax = args.ntemps, args.nwalkers, args.nleaves_max
    n_walkers_total = nt * nw

    b = _branches(args, spec, likelihood, _fixed_sky(prob))
    coords, inds = _initial_state(args, prob, spec, rng)
    moves, rj_moves, update_kwargs = build_moves(args, prob, spec, b)

    stopper, stop_kwargs = None, {}
    if args.converge:
        stopper = WaveletConvergenceStopping(
            nleaves_branch="signal", nleaves_max=lmax,
            sky_branch="extrinsic" if args.sample_sky else None,
            autocorr_mult=args.autocorr_mult, target_ess=args.target_ess,
            pd_tol=args.pd_tol, verbose=True)
        stop_kwargs = dict(stopping_fn=stopper, stopping_iterations=args.check_every)

    temp_kwargs = dict(ntemps=nt)
    if args.proposal in ADAPTIVE_LADDER:
        # BayesWave-style hot, adaptive ladder: one chain reaching the prior
        temp_kwargs.update(Tmax=np.inf, adaptive=True)

    if backend_file:
        if os.path.exists(backend_file):
            os.remove(backend_file)  # always a fresh chain
        print(f"[backend] disk-backed chain storage (HDFBackend) -> {backend_file}")

    sampler = EnsembleSampler(
        nw, b["ndims"], b["log_like"], b["priors"],
        tempering_kwargs=temp_kwargs,
        nbranches=len(b["names"]), branch_names=b["names"],
        nleaves_max=b["nmax"], nleaves_min=b["nmin"],
        provide_groups=True, vectorize=True,
        moves=moves, rj_moves=rj_moves,
        fill_zero_leaves_val=likelihood.empty_log_likelihood,
        periodic=spec["periodic"],
        backend=backend_file or None,
        **update_kwargs, **stop_kwargs,
    )
    state = State(coords, inds=inds)
    burn = args.burn if args.burn is not None else args.nsteps // 2

    def full_batch():  # one likelihood call on the initial state
        wf = coords["signal"][inds["signal"]]
        wg = np.repeat(np.arange(n_walkers_total),
                       inds["signal"].reshape(n_walkers_total, lmax).sum(1))
        if args.sample_sky:
            ex = coords["extrinsic"][inds["extrinsic"]]
            return likelihood.grouped_log_like_sky(
                [wf, ex], [wg, np.arange(n_walkers_total)], n_groups=n_walkers_total)
        return likelihood.grouped_log_like(wf, wg, *_fixed_sky(prob))

    full_batch()  # JIT/transfer one batch off the clock
    like_ms = float("nan")
    if benchmark:
        # isolates the device cost from the sampler (Eryn's no-op step floor ~18 ms)
        tb = time.perf_counter()
        for _ in range(15):
            full_batch()
        like_ms = (time.perf_counter() - tb) / 15 * 1e3
        print(f"[bench] one full-batch likelihood call: {like_ms:.1f} ms on {template.backend_name}")

    mode = f"converge (cap {args.nsteps})" if args.converge else f"fixed {args.nsteps}"
    print(f"[run] proposal={args.proposal} sample_sky={args.sample_sky} nwalkers={nw} "
          f"ntemps={nt} steps={mode} burn={burn} nleaves_max={lmax} "
          f"-> {n_walkers_total} walkers/step")
    t1 = time.perf_counter()
    sampler.run_mcmc(state, args.nsteps, burn=burn, progress=progress, thin_by=args.thin)
    sample_t = time.perf_counter() - t1

    # convergence stopping ends early, so use the actually-stored sampling steps
    sampled_steps = int(np.asarray(sampler.get_log_like()).shape[0])
    total_steps = sampled_steps + burn
    nleaves = sampler.get_nleaves()["signal"][:, 0].astype(int)  # cold chain
    try:
        im_acc = float(np.mean(np.asarray(sampler.acceptance_fraction)[0]))
        rj_acc = float(np.mean(np.asarray(sampler.rj_acceptance_fraction)[0]))
    except Exception:
        im_acc = rj_acc = float("nan")
    converged = bool(stopper and stopper.last.get("consecutive", 0) >= stopper.n_consecutive)

    summ = reconstruction_summary(
        sampler, template, prob["true_signal"], prob["psd"], data=prob["data"],
        sample_sky=args.sample_sky, fixed_sky=None if args.sample_sky else _fixed_sky(prob),
        n_draws=args.draws, seed=seed)
    chain = sampler.get_chain()
    extrinsic = (chain["extrinsic"][:, 0].reshape(-1, 4).astype(np.float32)
                 if "extrinsic" in chain else np.zeros((0, 4), np.float32))
    return dict(summ=summ, seed=seed, nleaves=nleaves, extrinsic=extrinsic,
                converged=converged, stopper=(dict(stopper.last) if stopper else {}),
                sampled_steps=sampled_steps, burn=burn, total_steps=total_steps,
                sample_seconds=sample_t, per_step=sample_t / max(total_steps, 1),
                n_walkers_total=n_walkers_total, im_acc=im_acc, rj_acc=rj_acc,
                like_ms=like_ms)


def amortized_initial_state(ckpt_path, data_noisy, psd, df, nt, nw, lmax, rng):
    """Initial (coords, inds) for the signal branch from the amortized flow.

    Embeds the whitened data once, then per walker draws D ~ p(D|d) and D leaves
    from the conditional flow: the right TF region, with the sampler supplying the
    precision.
    """
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "wavelet"))
    from eval_amortized_instant import flow_draws_to_params
    from train_amortized_flow import P_HI, P_LO, AmortizedWaveletModel

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sigma = np.sqrt(np.asarray(psd) / (4.0 * float(df)))
    xw = np.asarray(data_noisy) / sigma
    if xw.shape[-1] != ck["n_freq"]:
        raise ValueError(f"ckpt n_freq={ck['n_freq']} != data {xw.shape[-1]} "
                         "(train band/duration must match the analysis)")
    x = np.stack([xw.real, xw.imag], axis=-1)                    # (n_ifo, nf, 2)
    xt = torch.from_numpy(np.transpose(x, (0, 2, 1)).reshape(1, 4, -1).astype(np.float32))
    model = AmortizedWaveletModel(ck["n_freq"], pool=ck.get("pool", "avg"))
    model.load_state_dict(ck["model"])
    model.eval()
    with torch.no_grad():
        emb = model.embed_data(xt)
        pD = torch.softmax(model.d_logits(emb), -1).numpy()[0]
        n_states = nt * nw
        Ds = np.clip(rng.choice(pD.size, size=n_states, p=pD), 1, lmax)
        feats = model.flow(emb.expand(int(Ds.sum()), -1)).sample().numpy()
    wav = flow_draws_to_params(feats)
    # keep strictly inside the prior support (edges can be -inf under eryn priors)
    eps = 1e-4 * (P_HI - P_LO)
    wav[:, :4] = np.clip(wav[:, :4], (P_LO + eps)[:4], (P_HI - eps)[:4])
    wav[:, 3] = np.maximum(wav[:, 3], 0.05)                      # SNR floor
    coords = wav[rng.integers(0, wav.shape[0], nt * nw * lmax)].reshape(nt, nw, lmax, 5)
    inds = np.zeros((nt, nw, lmax), bool)
    off = 0
    for s in range(n_states):
        it, iw = divmod(s, nw)
        k = int(Ds[s])
        coords[it, iw, :k] = wav[off:off + k]
        inds[it, iw, :k] = True
        off += k
    print(f"[init] amortized: E[D|d]={float((np.arange(pD.size) * pD).sum()):.1f}  "
          f"walker D range [{Ds.min()},{Ds.max()}]")
    return coords, inds


# ====================================================================== results
def reconstruction_summary(sampler, template, true_signal, psd, *, sample_sky,
                           data=None, fixed_sky=None, n_draws=800, discard_frac=0.3, chunk=200,
                           seed=0, time_domain=True):
    """Compare the posterior wavelet reconstruction with the injected signal.

    Returns network overlap (match) and recovered SNR per posterior draw plus the
    median reconstruction and a 90% amplitude band per detector. The overlap is
    ``O = <h_rec|h_inj> / sqrt(<h_rec|h_rec><h_inj|h_inj>)`` summed over detectors
    (1.0 = perfect shape match); the recovered SNR is ``sqrt(<h_rec|h_rec>)``.
    Frequency-domain bands and the median are summarised on ``|h(f)|`` so the
    median is consistent with the band; ``time_domain`` adds a whitened
    time-domain reconstruction.
    """
    df = float(template.df)
    wav, msk, sky = wr.select_wavelet_draws(
        sampler, sample_sky=sample_sky, discard_frac=discard_frac, n_draws=n_draws, seed=seed)
    hrec = wr.reconstruct_fd(template, wav, msk, sky=sky, fixed_sky=fixed_sky, chunk=chunk)

    inv = 1.0 / psd[None]                                # (1, n_ifo, n_freq)
    tt = float(4 * df * np.sum((true_signal.conj() * true_signal * inv[0]).real))
    rr = 4 * df * np.sum((hrec.conj() * hrec * inv).real, axis=(1, 2))     # (D,)
    tr = 4 * df * np.sum((hrec.conj() * true_signal[None] * inv).real, axis=(1, 2))
    good = rr > 0
    overlap = np.where(good, tr / np.sqrt(np.where(good, rr, 1.0) * tt), 0.0)
    rec_snr = np.sqrt(rr)

    amp = np.abs(hrec)
    out = dict(overlap=overlap[good], rec_snr=rec_snr[good], inj_snr=float(np.sqrt(tt)),
               median=np.median(amp, axis=0),
               band_lo=np.percentile(amp, 5, axis=0),
               band_hi=np.percentile(amp, 95, axis=0))

    # Residual chi^2 per degree of freedom, <d-h|d-h> / dof per draw. Each complex
    # bin carries 2 real dof (pure noise -> 1 +- sqrt(2/dof)); the network value
    # also subtracts the draw's parameter count (5 per active wavelet, + 4 sky).
    # chi2_dof_noise is the same statistic for d - h_inj (the noise realisation).
    if data is not None:
        data = np.asarray(data)
        nbin = (np.isfinite(inv[0]) & (inv[0] > 0)).sum(axis=-1)            # (n_ifo,)
        resid = data[None] - hrec
        c_ifo = 4 * df * np.sum((resid.conj() * resid * inv).real, axis=2)  # (D, n_ifo)
        ndof = 2 * nbin.sum() - (5 * msk.sum(axis=1) + (4 if sample_sky else 0))
        noise = data - true_signal
        c_noise = 4 * df * np.sum((noise.conj() * noise * inv[0]).real)
        out.update(chi2_dof=(c_ifo.sum(axis=1) / ndof)[good], chi2_ndof=ndof[good],
                   chi2_dof_ifo=(c_ifo / (2 * nbin))[good],
                   chi2_dof_noise=float(c_noise / (2 * nbin.sum())))

    if time_domain:
        asd = np.sqrt(psd)
        _, h_t = wr.whiten_to_td(hrec, template.frequency_array, template.mask, asd=asd)
        t, inj_t = wr.whiten_to_td(true_signal, template.frequency_array, template.mask, asd=asd)
        out.update(t=t, median_t=np.median(h_t, axis=0),
                   band_lo_t=np.percentile(h_t, 5, axis=0),
                   band_hi_t=np.percentile(h_t, 95, axis=0), inj_t=inj_t)
    return out


def print_report(args, prob, res, reference_hours=None):
    """Timing, acceptance, convergence and reconstruction quality of one run."""
    stop = res["stopper"]
    sample_t, n_w = res["sample_seconds"], res["n_walkers_total"]
    print("\n========== TIMING ==========")
    print(f"device               : {prob['template'].backend_name}")
    print(f"acceptance           : in-model {res['im_acc']:.3f}  |  "
          f"RJ births/deaths {res['rj_acc']:.3f}")
    if args.converge:
        status = "CONVERGED" if res["converged"] else "hit max-steps cap (not yet converged)"
        nan = float("nan")
        print(f"stopping             : {status} at {res['sampled_steps']} sampling steps "
              f"(tau={stop.get('tau', nan):.1f}, ESS={stop.get('ess', nan):.0f}, "
              f"pD_tv={stop.get('pD_tv', nan):.3f}, Rhat={stop.get('rhat', nan):.3f})")
    print(f"wall-clock           : {sample_t:.1f} s ({sample_t / 60:.1f} min) for "
          f"{res['total_steps']} ensemble steps (burn {res['burn']} + {res['sampled_steps']}), "
          f"{n_w} walkers/step")
    print(f"per step             : {res['per_step'] * 1e3:.1f} ms "
          f"({res['per_step'] / n_w * 1e6:.1f} us / walker)")
    like_evals = res["total_steps"] * n_w
    print(f"likelihood evals     : ~{like_evals:,} ({like_evals / max(sample_t, 1e-9):,.0f} /s)")
    if reference_hours:
        print(f"vs reference (~{reference_hours:.0f} h): this run is "
              f"x{reference_hours * 3600.0 / max(sample_t, 1e-9):.0f} faster")

    print("\n====== RECONSTRUCTION ======")
    print(f"injected network SNR: {prob['inj_snr']:.1f}")
    print("posterior on number of wavelets (cold chain):")
    vals, counts = np.unique(res["nleaves"], return_counts=True)
    for v, c in zip(vals, counts):
        print(f"    D={v:2d}: {c / counts.sum():.3f}")
    summ = res["summ"]
    q = lambda a: (np.percentile(a, 5), np.median(a), np.percentile(a, 95))  # noqa: E731
    o5, o50, o95 = q(summ["overlap"])
    s5, s50, s95 = q(summ["rec_snr"])
    print("\n--- true vs reconstructed signal ---")
    print(f"network overlap (match): median {o50:.3f}  90%CI [{o5:.3f}, {o95:.3f}]")
    print(f"recovered network SNR  : median {s50:.1f}   90%CI [{s5:.1f}, {s95:.1f}]   "
          f"(injected {prob['inj_snr']:.1f})")
    if "chi2_dof" in summ:
        c5, c50, c95 = q(summ["chi2_dof"])
        print(f"residual chi2/dof      : median {c50:.3f}  90%CI [{c5:.3f}, {c95:.3f}]   "
              f"(noise only {summ['chi2_dof_noise']:.3f}, dof {int(np.median(summ['chi2_ndof']))})")


def save_run(path, args, prob, res, **extra):
    """One run's ``.npz`` (read by the sweep/campaign summaries and the plot scripts).

    Convergence diagnostics (``discard``, ``tau``, ``ess``, ...) are stored at top
    level; ``extra`` adds script-specific keys (e.g. a campaign ``index``).
    """
    summ, params = res["summ"], prob["params"]
    td = {k: summ[k] for k in ("t", "median_t", "band_lo_t", "band_hi_t", "inj_t") if k in summ}
    np.savez(path, waveform=prob["waveform"], polarized=args.polarized,
             seed=res["seed"], noise_seed=prob["noise_seed"], torch_seed=prob["torch_seed"],
             proposal=args.proposal, snr_max=args.snr_max,
             injection=json.dumps(params),
             inj_param_names=np.array(list(params)),
             inj_param_values=np.array(list(params.values()), dtype=float),
             inj_sky=np.array([params["ra"], params["dec"], params["psi"]]),
             target_snr=np.nan if prob["target_snr"] is None else prob["target_snr"],
             inj_snr=prob["inj_snr"], converged=res["converged"],
             nleaves=res["nleaves"], extrinsic=res["extrinsic"],
             sampled_steps=res["sampled_steps"], burn=res["burn"],
             sample_seconds=res["sample_seconds"], per_step=res["per_step"],
             im_acc=res["im_acc"], rj_acc=res["rj_acc"],
             device=prob["template"].backend_name, overlap=summ["overlap"],
             rec_snr=summ["rec_snr"], recon_median=summ["median"],
             recon_band_lo=summ["band_lo"], recon_band_hi=summ["band_hi"],
             freqs=prob["freqs"], true_signal=prob["true_signal"],
             **{k: v for k, v in summ.items() if k.startswith("chi2")},
             **td, **res["stopper"], **extra)


def save_recon_plots(path, prob, summ):
    """Per-detector FD (+ whitened TD) reconstruction plots: ``<base>_<IFO>_fd<ext>``."""
    base, ext = os.path.splitext(path)
    ext = ext or ".png"
    asd = np.sqrt(prob["psd"])
    for j, ifo in enumerate(DETECTORS):
        fd = dict(median=summ["median"][j], lower=summ["band_lo"][j], upper=summ["band_hi"][j])
        wr.plot_wavelet_fd(prob["freqs"], fd, ifo, signal_fd=prob["true_signal"][j], asd=asd[j],
                           df=prob["df"], outpath=f"{base}_{ifo}_fd{ext}", also_pdf=False)
        if "t" in summ:
            td = dict(median=summ["median_t"][j], lower=summ["band_lo_t"][j],
                      upper=summ["band_hi_t"][j])
            wr.plot_wavelet_td(summ["t"], td, ifo, signal_td=summ["inj_t"][j],
                               outpath=f"{base}_{ifo}_td{ext}", also_pdf=False)
    print(f"reconstruction plots -> {base}_<IFO>_fd{ext} (+ _td{ext})")


def free_device_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    try:
        import cupy
        cupy.get_default_memory_pool().free_all_blocks()
    except Exception:
        pass
