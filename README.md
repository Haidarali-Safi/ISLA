# ISLA: Infrastructure Spectral Latent Atlas 

Code, trained models, data split and results of the paper "Infrastructure Spectral Latent Atlas for Queryable Reconstruction and Exploration of Structure Populations" (under review).

## Scripts

Every script runs on its own. The numbered scripts cover one experiment each, and `ISLA all experiments.py` runs all of them.

| Script | Content |
|---|---|
| `1. Held-out and bridge-center reconstruction.py` | ISLA Experiment 1: held-out and bridge-center reconstruction (Section 4.1) |
| `2. Latent separability.py` | ISLA Experiment 2: latent separability (Section 4.2) |
| `3. Query paths between bridge centers.py` | ISLA Experiment 3: query paths between bridge centers (Section 4.3) |
| `4. Outward query paths.py` | ISLA Experiment 4: outward query paths (Section 4.4) |
| `ISLA all experiments.py` | ISLA: Infrastructure Spectral Latent Atlas - all experiments in one script |

The list at the top of each script shows which part produces which table and figure.

## Contents

| Path | Content |
|---|---|
| `data/window_index_and_roles.csv` | every candidate window with its bridge, duration, start and end time, and role in the split |
| `data/ISLA_models/` | trained VAE, PCA and TCFM for each seed, with the training and held-out window ids of the split (`split_window_ids.npz`) |
| `data/ISLA_models/window_spectra/` | normalized first singular value spectra of all candidate windows |
| `results/` | tables, figures and the printed log of the reported run |
| `requirements.txt` | software versions |

## How to run

1. Install Python 3.10.19 and the packages with `pip install -r requirements.txt`. For a GPU, install PyTorch with CUDA as described on pytorch.org.
2. Run a script, for example `python "ISLA all experiments.py"`. The saved models are loaded, and new tables and figures are written to `data/ISLA_results/`. At the end, the script compares its numbers with those reported in the paper and opens the interactive map.
3. To train new models, set `REUSE_SAVED_MODELS = False` in the settings of the script.

Without the raw records, the parts that need only the window spectra and the models still run. These cover the reconstruction, the latent map and all query paths. The parts that process the raw records again (1.5, 2.4, 2.5 and 2.6) report an error, and the run continues.

## Raw records

The raw acceleration records are not part of this repository. They are available from the corresponding author on reasonable request. To process them again, place them as `data/B1.csv` to `data/B6.csv` and the ambient and walking recordings of Bridges 1-3 in `data/retest/`. Each file has a time column and 18 acceleration channels. The Bridge 5 record comes from the earlier study of Luleci et al. (2024), cited in the paper.

## Split and random seeds

Seed 42 gives the main results. Seeds 43 and 44 are used for the stability between training runs. The split is the same for all seeds. Python, NumPy and PyTorch are seeded before each training run. Training on a GPU is not exactly repeatable, so newly trained models can give slightly different numbers.

Number of candidate windows per bridge and role. Training (`train`), held-out (`test`), removed because they share samples with a held-out window (`purged`), removed by the quality filter (`filtered_out`), and left out to give every bridge the same number of training windows (`not_sampled`).

| Bridge | filtered_out | not_sampled | purged | test | train |
|---|---|---|---|---|---|
| B1 | 11 | 0 | 15 | 31 | 96 |
| B2 | 11 | 2 | 15 | 31 | 96 |
| B3 | 11 | 0 | 15 | 31 | 96 |
| B4 | 11 | 0 | 15 | 31 | 96 |
| B5 | 42 | 281 | 15 | 109 | 96 |
| B6 | 11 | 0 | 15 | 31 | 96 |

## Software of the reported run

Python 3.10.19, numpy 2.2.6, scipy 1.15.2, pandas 2.3.3, scikit-learn 1.7.2, matplotlib 3.10.8, torch 2.11.0+cu130. PyTorch CUDA 13.0, NVIDIA GeForce RTX 5080.
