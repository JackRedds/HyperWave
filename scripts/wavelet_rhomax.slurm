#!/bin/bash
#SBATCH --nodes=1
#SBATCH --job-name=wavelet_rhomax
#SBATCH --account=bcse-delta-gpu
#SBATCH --output=/scratch/bcse/jredepenning/hyperwave_outdir/%x_%a.out
#SBATCH --error=/scratch/bcse/jredepenning/hyperwave_outdir/%x_%a.err
#SBATCH --time=10:00:00
#SBATCH --partition=gpuA100x4
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=164G
# Report M5 (rho_max truncation): rerun the high-amplitude sine-Gaussian, Gaussian
# pulse and cusp with the per-wavelet SNR cap raised from 100 to 300; every other
# setting matches the paper's *_snr_sweep runs (seed 0, shared noise realization).
# array = 3 waveforms x 2 SNRs: 0 sg80, 1 sg100, 2 gaussian80, 3 gaussian100, 4 cs80, 5 cs100
#SBATCH --array=0-5

source /projects/bcse/jredepenning/HyperWave/.venv/bin/activate

python /projects/bcse/jredepenning/HyperWave/scripts/wavelet_param_sweep.py \
    --waveform sg gaussian cs --sweep snr=80,100 \
    --indices ${SLURM_ARRAY_TASK_ID} \
    --outdir /projects/bcse/jredepenning/HyperWave-outdir/rhomax300_sweep --recon-plots \
    --device gpu --proposal flowfisher --converge --check-every 200 --target-ess 3000 --thin 6 \
    --nsteps 24000 --burn 2000 --nwalkers 50 --ntemps 10 --nleaves-max 30 --seed 0 \
    --snr-max 300
