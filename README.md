# HAFedAD: Heterogeneity-Aware Federated Anomaly Detection for Industrial Control Systems

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25556766.svg)](https://doi.org/10.5281/zenodo.25556766)

Code and results of the paper *HAFedAD: Heterogeneity-Aware Federated Anomaly Detection for Industrial
Control Systems* (O. Alcarria, A. Sanchis). The paper studies federated anomaly detection in industrial
control systems whose clients observe **different subsets of process variables** (structural
heterogeneity). Four detectors (HAFedAD and federated versions of FedAnomaly, FedeX and an LSTM
autoencoder) are trained with persistent partial parameter sharing and evaluated on SWaT, HAI and BATADAL,
in federated and local mode, over three seeds.

## Contents

| Path | Content |
|---|---|
| `hafedad/` | Python package: models, methods, federated training, anomaly scores, metrics, datasets and client partitions |
| `scripts/` | one experiment, a grid of experiments, aggregation and statistical tests, tables and figures of the paper |
| `configs/` | the experiment grids of the paper |
| `notebooks/` | runner for Google Colab, used for the SWaT and HAI runs of the paper |
| `results/` | raw results of the 166 runs reported in the paper (metrics, loss per round, configuration) |
| `analysis/` | aggregated results and statistical tests computed from `results/`, and two data analyses |
| `tests/` | unit tests |

## What is implemented

| Component | Module |
|---|---|
| Models: ConvGRU-VAE, HAFedAD network (ConvGRU-VAE + projection head), LSTM-AE | `hafedad/models/` |
| Methods: losses, client-specific vs shared parameters | `hafedad/methods.py` |
| Local training and federated training with persistent client-specific layers | `hafedad/federated.py` |
| Scores: reconstruction, distance to the latent centre (FedeX), multi-prototype distance, combined | `hafedad/scoring.py` |
| Metrics: point-adjusted and point-wise P/R/F1, event recall, detection delay, AUPRC, alarm rate | `hafedad/metrics.py` |
| Datasets and client partitions | `hafedad/data/` |
| One experiment end to end | `hafedad/experiment.py` |

**Federated training under structural heterogeneity.** Every client keeps its own model for the
whole run. In each round it loads the global shared parameters, trains locally, and returns only
the shared parameters; its input/output layers (whose shapes depend on its variables) never leave
the client and persist across rounds. The server aggregates the shared parameters with a
sample-weighted mean. With temporal partitioning all parameters are shared (standard FedAvg).

**Protocol.** Only normal data are used for training. The last 15% of the normal period is held
out as normal validation data, used for the detection threshold (quantile `q = 0.995` of the
validation scores), for choosing the number of prototypes `M` (silhouette of the k-means partition
of normal latent representations), and for convergence curves. Attack labels are used only to
compute the evaluation metrics. Variables are z-scored with statistics of the normal training
data; variables that are constant during normal training are centred but not scaled.

## Installation

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest                                               # unit tests, about two minutes on CPU
```

The runs of the paper used Python 3.13. SWaT and HAI were run on Google Colab with an NVIDIA Tesla T4
and PyTorch 2.14.1 (CUDA 13.0); BATADAL and all analyses on a laptop CPU with PyTorch 2.16.0, NumPy 2.5.5,
pandas 3.1.2, scikit-learn 1.10.0, SciPy 1.18.1 and Matplotlib 3.11.2. Results may differ slightly on
other hardware and library versions.

## Data

No dataset is redistributed in this repository.

| Dataset | Source | Expected location |
|---|---|---|
| SWaT (Dec 2015, v0) | on request from iTrust, SUTD: https://www.sutd.edu.sg/itrust/request-for-datasets/ | `data/swat/data_normal_clean.csv`, `data/swat/data_attack_clean.csv` |
| HAI 21.03 | https://github.com/icsdataset/hai (`hai-21.03/`) | `data/hai-21.03/train{1,2,3}.csv.gz`, `test{1..5}.csv.gz` |
| BATADAL | https://www.batadal.net/data.html | `data/batadal/BATADAL_dataset03.csv`, `BATADAL_dataset04.csv`, `BATADAL_test_dataset.csv` |

**SWaT** is provided by iTrust on request, under terms of use that do not allow redistributing it. This
repository therefore contains no SWaT data, no windows or anomaly scores computed from it, and no models
trained on it: only aggregated metrics and statistics, such as those reported in the paper. To re-run the
SWaT experiments, request the dataset from iTrust and convert its Excel files with

```bash
python scripts/preprocess_swat.py --normal SWaT_Dataset_Normal_v0.xlsx --attack SWaT_Dataset_Attack_v0.xlsx --out data/swat
```

BATADAL test labels are built from the official attack lists published on the BATADAL website
(attacks 1-7 in training dataset 2 and 8-14 in the test dataset); see `hafedad/data/datasets.py`.

### Client partitions

| Dataset | Partition | Clients |
|---|---|---|
| SWaT | `process` | P1-P6, the six physical stages of the plant |
| SWaT | `functional` | sensors (`FIT`, `LIT`, `AIT`, `PIT`, `DPIT`) vs actuators (`MV`, `P`, `UV`) |
| SWaT | `temporal` | K = 4 clients with all variables over consecutive time intervals |
| HAI | `process` | P1 boiler, P2 turbine, P3 water treatment, P4 HIL simulation |
| BATADAL | `process` | five pumping stations and the actuated valve V2 of C-Town, from the EPANET model |
| BATADAL | `functional` | levels, flows and pressures vs pump/valve status |

The exact variable lists are in `hafedad/data/partitions.py` and are written to every `run.json`.

## Reproducing the paper

The repository supports three levels of reproduction.

**1. Tables and figures from the included results (no data needed).**

```bash
python scripts/summarize.py results --out analysis/all --seeds 0,1,2
python scripts/make_tables.py --out paper/tables   # LaTeX tables, and numbers.tex with every number quoted in the text
python scripts/make_figures.py --out paper/figs    # convergence.pdf, sensitivity.pdf, scarce.pdf
```

`summarize.py` writes per-configuration means with variability across seeds and across clients reported
separately, paired Wilcoxon tests with Holm correction (per partition and pooled over partitions and
datasets), a Friedman test across methods with one block per dataset and partition (results averaged over
seeds), the HAFedAD ablation, and the `M` / `alpha` sensitivity. `make_tables.py` also reads
`analysis/operating_modes.csv` (operating regimes of every client) and `analysis/drift.csv` (shift of every
variable between the normal and the evaluation periods); both are computed from the data with
`scripts/operating_modes.py` and `scripts/drift.py`, which append to their output file:

```bash
python scripts/operating_modes.py --dataset hai --data_dir data/hai-21.03 --partition process --out analysis/operating_modes.csv
python scripts/drift.py --dataset hai --data_dir data/hai-21.03 --out analysis/drift.csv
```

**2. Experiments on the public datasets (HAI, BATADAL).** Completed runs are skipped, so write the new
runs to another directory:

```bash
python scripts/run_grid.py configs/hai_main.json --set out_dir=results_rerun       # 30 runs, GPU recommended
python scripts/run_grid.py configs/batadal_main.json --set out_dir=results_rerun   # 60 runs, a laptop CPU is enough
python scripts/summarize.py results_rerun --out analysis_rerun --seeds 0,1,2
```

**3. Experiments on SWaT**, after obtaining the dataset from iTrust (see *Data*):

```bash
python scripts/run_grid.py configs/swat_main.json --set out_dir=results_rerun       # 72 runs
python scripts/run_grid.py configs/swat_optional.json --set out_dir=results_rerun   # 4 runs with 40 rounds
```

**Additional experiments.** `configs/swat_extra.json`, `configs/hai_extra.json` and `configs/batadal_extra.json`
train every client of the process partition on a contiguous 1%, 5% or 20% of the normal training period
(`train_fraction`; seeds 0, 1 and 2 take the chunk from the start, the middle and the end of the period, and
normalisation and validation data are unchanged), run HAFedAD without latent consistency in the SWaT temporal
partition, and train LSTM-AE for 40 rounds. Runs with `train_fraction < 1` get the fraction appended to their tag
(e.g. `f5` for 5%). When these runs exist, `summarize.py` also writes `scarce.csv` and `scarce_tests.csv`
(the full-data runs are the 100% point) and `rounds40.csv`, `rounds40_tests.csv` and `friedman_r40.json`, from
which `make_tables.py` writes `scarce.tex` and the corresponding numbers and `make_figures.py` writes `scarce.pdf`.

## Running experiments

One experiment:

```bash
python scripts/run_experiment.py --dataset swat --data_dir data/swat --partition process \
    --method hafedad --mode federated --seed 0
```

A grid can be resumed after an interruption, since completed runs are skipped and every run saves a
checkpoint after each round; `--shard i/n` splits it across processes or machines, and `--set field=value`
overrides a field of the grid's configuration (e.g. `device=cpu`). `scripts/benchmark.py` times a few
training steps to estimate the duration of a run.

`notebooks/colab_runner.ipynb` runs a grid on Google Colab; it was used for the SWaT and HAI runs of the
paper. SWaT is read from the user's own, unshared Google Drive and copied only to the virtual machine of
the session; HAI is downloaded from its official repository. The notebook expects a zip of this repository
in Drive, created with `git archive --prefix=hafedad-code/ -o hafedad-code.zip HEAD`, and writes results
and logs to Drive, so an interrupted session resumes where it stopped.

Each run writes, under `<out_dir>/<dataset>/<partition>/<method>[-<tag>]/<mode>/seed<k>/`, the files
`metrics.csv` (one row per client and scoring variant), `rounds.csv` (training and validation loss per
round) and `run.json` (configuration, partition, timings, communication cost). Tag `nocons` is HAFedAD
without latent consistency and `r40` a run with 40 rounds. All scoring variants of HAFedAD (number of
prototypes `M`, weight `alpha`, reconstruction only, prototypes only) are computed from the same trained
model.

## Hyperparameters

The hyperparameters were fixed before the experiments, are identical for all methods, partitions and
datasets, and were not tuned on attack data: window of 60 time steps (24 for hourly BATADAL), training
stride 5 for SWaT and HAI and 1 for BATADAL (evaluation always uses stride 1), 20 rounds of 1 local epoch
(local mode: 20 epochs), batch 64, Adam with learning rate 1e-3, KL weight 1, latent dimension 16, hidden
size 64, latent consistency weight 0.1, score weight `alpha = 0.5`, `M` chosen per client by silhouette
over {2, 3, 4, 5, 6, 8}, and threshold quantile 0.995.

## Citation

The reference of the paper will be added when it is published. The version of the code used in the paper
(v1.0.0) is archived at Zenodo:

```bibtex
@software{alcarria2026hafedad,
  author    = {Alcarria, Oscar and Sanchis, Albert},
  title     = {{HAFedAD}: Heterogeneity-Aware Federated Anomaly Detection for Industrial Control Systems},
  year      = {2026},
  version   = {v1.0.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25556767},
  url       = {https://doi.org/10.5281/zenodo.25556767}
}
```

## License

MIT, see `LICENSE`.
