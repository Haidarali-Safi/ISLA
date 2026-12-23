"""
ISLA Experiment 3: query paths between bridge centers (Section 4.3)
===================================================================
Raw 18-channel records -> window spectra -> time-blocked split -> VAE, PCA and TCFM -> queries along the three paths
Bridge 1 to 4, Bridge 4 to 5, and Bridge 5 to 6 on the 2D map.

  3.1  Paths 1-3, Figs. 5 and 9 to 12
  3.2  ablation of lifting and generation along the paths
  3.3  full pathway and neighbor-based interpolation at the query points
  3.4  stability of the query outcomes between training runs
  3.5  bridges that contribute to a query
Parts 3.2 to 3.5 also cover the outward paths, because the query operator is the same.
Then the interactive ISLA map opens in a window, with the three paths.

How to run     Open the script in Spyder and press F5, or run it with python. A GPU is only needed for training.
Data           FOLDER below holds B1.csv to B6.csv (time and 18 channels).
Models         Models that are already trained and saved are loaded. If none exist, the VAE and the TCFM are trained
               first (about 6 min per model set on a GPU) and saved in the folder ISLA_models. Set
               REUSE_SAVED_MODELS = False to train new ones.
Results        Tables (csv) and figures (png) go to the folder ISLA_results, together with a log of everything printed.
Self-contained Nothing is imported from other ISLA scripts.
"""
import contextlib
import datetime
import glob
import math
import os
import pickle
import random
import sys
import time
import traceback
import warnings
from collections import Counter
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # figures are drawn off screen and saved; the interactive map opens its own window at the end
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy import signal, stats
from scipy.ndimage import gaussian_filter1d
from sklearn.decomposition import PCA
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore")
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
for _stream in (sys.stdout, sys.stderr):     # Greek letters in printed tables must not stop a run on Windows
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(errors="replace")


# ============================================================
# 1. SETTINGS
# ============================================================
# ---------------- FOLDERS ----------------
# data/ holds B1.csv ... B6.csv; data/retest/ holds the ambient and walking recordings of Bridges 1-3
SCRIPT_FOLDER = os.path.dirname(os.path.abspath(__file__))
FOLDER = os.path.join(SCRIPT_FOLDER, "data")
RETEST_FOLDER = os.path.join(FOLDER, "retest")
RESULTS_FOLDER = os.path.join(FOLDER, "ISLA_results")      # tables and figures
MODELS_FOLDER = os.path.join(FOLDER, "ISLA_models")        # trained models and window spectra

# ---------------- WHAT TO RUN ----------------
RUN_SUPPORTING_ANALYSES = True       # False: only the main tables and figures, with seed 42
RUN_INTERACTIVE_MAP = True           # opens the interactive ISLA map in a window after the run
REUSE_SAVED_MODELS = True            # False: train new models, about 6 min per model set on a GPU

# ---------------- DATA AND SPECTRA ----------------
BRIDGE_NAMES = ["B1", "B2", "B3", "B4", "B5", "B6"]
FMIN = 0.5
FMAX = 30.0
N_COMMON_FREQ = 1000
COMMON_FREQ = np.linspace(FMIN, FMAX, N_COMMON_FREQ, dtype=np.float32)
DB_FLOOR = -60.0
WINDOW_SECONDS_LIST = [20.0, 30.0, 40.0]
WINDOW_OVERLAP = 0.80
MIN_WINDOWS_PER_BRIDGE = 10
MAX_NPERSEG = 4096
MIN_NPERSEG = 256
SV1_SMOOTH_SIGMA = 1.25

# ---------------- SPLIT, FILTER, SEEDS ----------------
TEST_FRAC = 0.20                     # the last 20 % of the windows of each bridge are held out
DROP_WORST_WINDOW_FRACTION = 0.10    # quality filter: windows below the 10th percentile of the correlation with the median
SPLIT_GAP_SECONDS = 0.0
BALANCE_RANDOM_SEED = 42
SEEDS = [42, 43, 44]                 # 42 = main results; 43 and 44 = stability between training runs
MAIN_SEED = 42

# ---------------- PROCESSING VARIANTS ("native" is used throughout; the others match sampling rate, record length and Welch segment) ----------------
SEGMENT_SECONDS = 4.096              # CSD segment of the "time" rule (= 4096 samples at 1000 Hz)
B5_TRUNCATE_S = 303.0                # mean record length of Bridges 1-4 and 6
VARIANTS = {
    "native":          dict(segment_rule="samples", decimate_others_to_250=False, b5_truncate_s=None),
    "matched_seg":     dict(segment_rule="time",    decimate_others_to_250=False, b5_truncate_s=None),
    "matched_b5_303s": dict(segment_rule="time",    decimate_others_to_250=False, b5_truncate_s=B5_TRUNCATE_S),
    "decim250":        dict(segment_rule="samples", decimate_others_to_250=True,  b5_truncate_s=None),
}

# ---------------- QUERY PATHS ----------------
INTERPOLATION_PAIRS = [("B1", "B4"), ("B4", "B5"), ("B5", "B6")]       # Paths 1, 2 and 3
N_INTERPOLATION_POINTS = 5           # alpha = 0, 0.25, 0.50, 0.75, 1
EXTRAPOLATION_ALPHA_MAX = 1.25       # outward paths O1-O6, in units of the mean center distance L_ref
N_EXTRAPOLATION_POINTS = 4           # alpha = 0, 0.42, 0.83, 1.25
DENSE_ALPHA_STEP = 0.05              # spacing of the densely sampled paths (219 points)

# ---------------- MODELS ----------------
# VAE
LATENT_DIM_INTERNAL = 6
LATENT_MAP_DIM = 2
VAE_HIDDEN = 320
VAE_DROPOUT = 0.10
VAE_EPOCHS = 350
VAE_BATCH_SIZE = 64
VAE_LR = 1e-3
VAE_WEIGHT_DECAY = 2e-5
KL_BETA = 8e-4
PAIRWISE_LAMBDA = 0.45
PAIRWISE_TAU = 0.18
DERIV_RECON_LAMBDA = 0.25
VAE_LR_PATIENCE = 20
VAE_EARLY_STOP_PATIENCE = 30
PROJ2D_HIDDEN = 32
HYBRID_W_CORR = 0.40
HYBRID_W_RMSE = 0.25
HYBRID_W_PEAK = 0.20
HYBRID_W_SPREAD = 0.15

# CFM
PCA_DIM = 50
CFM_HIDDEN = 224
CFM_LAYERS = 3
CFM_DROPOUT = 0.08
CFM_EPOCHS = 360
CFM_BATCH_SIZE = 64
CFM_LR = 1e-3
CFM_WEIGHT_DECAY = 2e-5
N_EULER_STEPS = 80
CFM_COORD_NOISE_STD = 0.025
CFM_COEFF_NOISE_STD = 0.01
CFM_LR_PATIENCE = 16
CFM_EARLY_STOP_PATIENCE = 35
CFM_LOCAL_DELTA_STD = 0.018
CFM_SMOOTH_LAMBDA = 0.10

# Latent-manifold continuity regularization
MANIFOLD_NEIGHBORS = 8
MANIFOLD_TAU = 0.22
MANIFOLD_LAMBDA_2D = 0.04
MANIFOLD_LAMBDA_FULL = 0.02

# Explicit path-consistency + Lipschitz regularization on decoded spectra
PATH_REG_LAMBDA = 0.01
PATH_DERIV_LAMBDA = 0.05
PATH_REG_BATCH = 4
PATH_EULER_STEPS = 6
LIPSCHITZ_LAMBDA = 0.0
LIPSCHITZ_DELTA_STD = 0.03
LIPSCHITZ_TARGET = 5.0

# ---------------- QUERY OPERATOR ----------------
QUERY_NEIGHBORS = 18                 # k
QUERY_LATENT_TAU = 0.32              # tau_q
QUERY_CENTER_BLEND = 0.18            # gamma
BACKGROUND_TAU = 0.25                # tau_c
BACKGROUND_WEIGHT_POWER = 6.0        # sharpening of the displayed center weights
COEFF_ANCHOR_K = 16
COEFF_ANCHOR_TAU = 0.42              # tau_a
COEFF_ANCHOR_BLEND = 0.38            # lambda_a
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TRAINING_LOG = []                    # loss per epoch, saved next to each model

# ---------------- FIGURE STYLE (one set for all figures) ----------------
FONTS = ["Calibri", "Carlito", "Arial", "DejaVu Sans"]
COLORS = {"B1": "tab:blue", "B2": "tab:orange", "B3": "tab:green", "B4": "tab:red", "B5": "tab:purple", "B6": "tab:brown"}
DISPLAY = {b: "Bridge " + b[1] for b in BRIDGE_NAMES}
DASH = (0, (4, 1.6))
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": FONTS, "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
    "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.titlelocation": "left", "axes.grid": False,
    "axes.spines.top": False, "axes.spines.right": False, "xtick.direction": "out", "ytick.direction": "out",
    "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight"})


# ============================================================
# 2. RUN CONTROL
# ============================================================
PARTS_DONE = {}                      # name of each finished part -> (title, status, minutes)


class Tee:
    """Writes everything that is printed to the console and to the log file."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for s in self.streams:
            s.write(text)
        return len(text)

    def flush(self):
        for s in self.streams:
            s.flush()


def out_dir(*names):
    """Folder in RESULTS_FOLDER, created if needed."""
    d = os.path.join(RESULTS_FOLDER, *names)
    os.makedirs(d, exist_ok=True)
    return d


def run_part(title, function):
    """Runs one part of an experiment and records its time. An error is printed and the run goes on with the next part.
    A part that has already run (some are used by two experiments) is not repeated."""
    if function.__name__ in PARTS_DONE:
        print(f"\n{title}: already done in this run")
        return
    print("\n" + "=" * 110 + f"\n{title}\n" + "=" * 110)
    t0, status = time.time(), "ok"
    try:
        function()
    except Exception:
        traceback.print_exc(file=sys.stdout)
        status = "FAILED"
    PARTS_DONE[function.__name__] = (title, status, (time.time() - t0) / 60)
    print(f"\n[{status}, {(time.time() - t0) / 60:.1f} min]")


def run_script(name, experiments):
    """Runs the experiments, prints a summary, and keeps a log in the results folder."""
    t0 = time.time()
    PARTS_DONE.clear()
    out_dir()
    with open(os.path.join(RESULTS_FOLDER, f"log - {name}.txt"), "w", encoding="utf-8") as log, contextlib.redirect_stdout(Tee(sys.stdout, log)):
        print(f"{name}   {datetime.datetime.now():%Y-%m-%d %H:%M}\nData:    {FOLDER}\nResults: {RESULTS_FOLDER}\nDevice:  {DEVICE}")
        for experiment in experiments:
            experiment()
        print("\n" + "=" * 110 + f"\nSUMMARY   total {(time.time() - t0) / 60:.1f} min\n" + "=" * 110)
        for title, status, minutes in PARTS_DONE.values():
            print(f"{status:<8}{minutes:6.1f} min  {title}")
        print(f"\nTables and figures are in {RESULTS_FOLDER}")


# ============================================================
# 3. DATA AND SPECTRA: 18-channel CSD -> first singular value -> normalized spectrum
# ============================================================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def infer_fs_from_time(t):
    t = np.asarray(t, dtype=float)
    dt = np.diff(t)
    dt = dt[np.isfinite(dt) & (dt > 0)]
    if len(dt) == 0:
        raise ValueError("Could not infer sampling frequency from time column.")
    return 1.0 / np.median(dt)


def load_record(path):
    """Raw 18-channel record and sampling rate of one CSV file (first column = time)."""
    df = pd.read_csv(path)
    if df.shape[1] < 19:
        raise ValueError(f"{path} must have a time column and 18 channels.")
    return df.iloc[:, 1:19].to_numpy(float), infer_fs_from_time(df.iloc[:, 0].to_numpy(float))


def choose_nperseg(win_len, fs, variant="native"):
    """Native rule: largest power of two <= window length, at most MAX_NPERSEG samples.
    "time" rule (variants matched_seg and matched_b5_303s): SEGMENT_SECONDS at the record's own sampling rate,
    i.e. the same segment duration, resolution and number of averages for every bridge."""
    if VARIANTS[variant]["segment_rule"] == "time":
        p = min(int(round(SEGMENT_SECONDS * fs)), int(win_len))
    else:
        p = 2 ** int(np.floor(np.log2(min(win_len, MAX_NPERSEG))))
    if p < MIN_NPERSEG:
        raise ValueError(f"Window too short: nperseg={p} < {MIN_NPERSEG}.")
    return p


def compute_fdd_sv1(multichannel, fs, variant="native"):
    """First singular value of the 18 x 18 cross-spectral density matrix at every frequency (Welch, Hann, 50 % overlap)."""
    x = np.asarray(multichannel, dtype=float)
    x = signal.detrend(x, axis=0, type="constant")
    n_samples, n_ch = x.shape
    nperseg = choose_nperseg(n_samples, fs, variant)
    noverlap = nperseg // 2

    freqs = None
    csd_cube = None
    for i in range(n_ch):
        for j in range(i, n_ch):
            f, Pxy = signal.csd(
                x[:, i], x[:, j],
                fs=fs,
                window="hann",
                nperseg=nperseg,
                noverlap=noverlap,
                detrend="constant",
                scaling="density",
                return_onesided=True,
            )
            if freqs is None:
                freqs = f
                csd_cube = np.zeros((len(f), n_ch, n_ch), dtype=complex)
            csd_cube[:, i, j] = Pxy
            if i != j:
                csd_cube[:, j, i] = np.conj(Pxy)

    band = (freqs >= FMIN) & (freqs <= FMAX)                      # only these frequencies are used
    sv1 = np.array([np.linalg.svd(S, compute_uv=False)[0] for S in csd_cube[band]])
    return freqs[band], sv1


def sv1_to_curve(freq, sv1, common_freq):
    band = (freq >= FMIN) & (freq <= FMAX)
    f = freq[band]
    y = np.maximum(sv1[band], 1e-20)
    y_db = 10.0 * np.log10(y / np.max(y))
    y_db = np.clip(y_db, DB_FLOOR, 0.0)
    y_interp = np.interp(common_freq, f, y_db)
    y_interp = gaussian_filter1d(y_interp, sigma=SV1_SMOOTH_SIGMA)
    y01 = (y_interp - DB_FLOOR) / (0.0 - DB_FLOOR)
    return np.clip(y01, 0.0, 1.0).astype(np.float32)


def peak_frequency(curve, common_freq):
    idx = int(np.argmax(curve))
    return float(common_freq[idx])


def curve_derivative_features(curves):
    d1 = np.diff(curves, axis=1, prepend=curves[:, :1])
    d1 = gaussian_filter1d(d1, sigma=1.0, axis=1)
    return np.concatenate([curves, d1], axis=1).astype(np.float32)


def pearson_corr(a, b):
    a = np.asarray(a).ravel()
    b = np.asarray(b).ravel()
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    r = stats.pearsonr(a, b)[0]
    if not np.isfinite(r):
        r = 0.0
    return float(r)


def row_corr_ref(A, ref):
    """Pearson r of every row of A with one reference curve."""
    a = A - A.mean(1, keepdims=True)
    r = ref - ref.mean()
    return (a @ r) / (np.linalg.norm(a, axis=1) * np.linalg.norm(r) + 1e-12)


def row_corr(A, B):
    """Pearson r between matching rows of A and B."""
    A = np.asarray(A, np.float64); B = np.asarray(B, np.float64)
    A = A - A.mean(1, keepdims=True); B = B - B.mean(1, keepdims=True)
    return (A * B).sum(1) / np.sqrt((A * A).sum(1) * (B * B).sum(1))


def softmax_weights(point, centers, tau=0.70):
    point = np.asarray(point)[None, :]
    centers = np.asarray(centers)
    d2 = np.sum((centers - point) ** 2, axis=1)
    logits = -d2 / max(tau ** 2, 1e-8)
    logits = logits - np.max(logits)
    w = np.exp(logits)
    w = w / np.sum(w)
    return w


# ============================================================
# 4. WINDOWS, TIME-BLOCKED SPLIT, PURGE, QUALITY FILTER
# ============================================================
@dataclass
class BridgeData:
    fs: float
    train_curves: np.ndarray
    test_curves: np.ndarray
    train_ref_curve: np.ndarray      # median training spectrum
    test_ref_curve: np.ndarray       # median of all held-out windows (bridge reference spectrum)
    test_flagged: np.ndarray         # True = held-out window below the training-derived filter threshold
    train_window_ids: np.ndarray
    test_window_ids: np.ndarray


def window_starts(n, win_len, step):
    """Start indices of the windows: regular steps plus one final window flush with the end of the record."""
    if n < win_len:
        return [0]
    starts = list(range(0, max(n - win_len + 1, 1), step))
    if not starts or starts[-1] != n - win_len:
        starts.append(n - win_len)
    return sorted(set(starts))


def window_time_stats(w):
    """Simple time-domain indicators used to check whether filtered windows look corrupted."""
    x = w - w.mean(axis=0)
    ch_rms = x.std(axis=0)
    return dict(
        rms=float(np.median(ch_rms)),
        crest_factor=float(np.median(np.abs(x).max(axis=0) / np.maximum(ch_rms, 1e-30))),
        kurtosis=float(np.median(stats.kurtosis(w, axis=0))),
        repeated_sample_frac=float(np.mean(np.diff(w, axis=0) == 0)),   # flat-lining / dropouts
        n_nonfinite=int(np.sum(~np.isfinite(w))),
    )


def build_window_records(raw, fs, variant):
    """Spectra of all candidate windows of one record (no filtering), with their start and end times."""
    curves, rows = [], []
    for window_seconds in WINDOW_SECONDS_LIST:
        win_len = int(round(window_seconds * fs))
        step = max(1, int(round(win_len * (1.0 - WINDOW_OVERLAP))))
        nperseg = choose_nperseg(win_len, fs, variant)
        for st in window_starts(len(raw), win_len, step):
            w = raw[st: st + win_len]
            f, sv1 = compute_fdd_sv1(w, fs, variant)
            curve = sv1_to_curve(f, sv1, COMMON_FREQ)
            curves.append(curve)
            rows.append(dict(scale_s=window_seconds, start_s=st / fs, end_s=(st + len(w)) / fs,
                             n_csd_segments=1 + (len(w) - nperseg) // (nperseg // 2),
                             peak_hz=peak_frequency(curve, COMMON_FREQ), **window_time_stats(w)))
    return np.asarray(curves, dtype=np.float32), pd.DataFrame(rows)


def apply_processing_variant(bname, raw, fs, variant):
    """Decimation of the 1000 Hz records and truncation of the Bridge 5 record, as the variant requires."""
    v = VARIANTS[variant]
    if v["decimate_others_to_250"] and bname != "B5" and round(fs) == 1000:
        raw = signal.decimate(raw, 4, ftype="fir", axis=0, zero_phase=True)   # zero-phase anti-alias filter
        fs = fs / 4.0
    if v["b5_truncate_s"] is not None and bname == "B5":
        raw = raw[: int(round(v["b5_truncate_s"] * fs))]
    return raw, fs


def load_all_window_records(variant="native"):
    """Spectra of every candidate window of every bridge; built once per processing variant and kept in MODELS_FOLDER."""
    folder = os.path.join(MODELS_FOLDER, "window_spectra")
    npz, csv = os.path.join(folder, f"{variant}.npz"), os.path.join(folder, f"{variant}.csv")
    signature = repr((BRIDGE_NAMES, FMIN, FMAX, N_COMMON_FREQ, DB_FLOOR, WINDOW_SECONDS_LIST, WINDOW_OVERLAP, MAX_NPERSEG,
                      SV1_SMOOTH_SIGMA, VARIANTS[variant], SEGMENT_SECONDS))
    if os.path.exists(npz) and os.path.exists(csv):
        z = np.load(npz, allow_pickle=False)
        if str(z["signature"]) == signature:
            return z["curves"], pd.read_csv(csv)

    print(f"Computing the spectra of all candidate windows (processing: {variant})...")
    all_curves, metas = [], []
    for bname in BRIDGE_NAMES:
        raw, fs = load_record(os.path.join(FOLDER, f"{bname}.csv"))
        raw, fs = apply_processing_variant(bname, raw, fs, variant)
        curves, meta = build_window_records(raw, fs, variant)
        meta.insert(0, "bridge", bname)
        meta["fs"] = fs
        meta["record_s"] = len(raw) / fs
        all_curves.append(curves)
        metas.append(meta)
        print(f"  {bname}: fs={fs:.1f} Hz, record={len(raw) / fs:.1f} s, candidate windows={len(curves)}")
    curves = np.vstack(all_curves).astype(np.float32)
    meta = pd.concat(metas, ignore_index=True)
    meta.insert(0, "window_id", np.arange(len(meta)))
    meta["center_s"] = 0.5 * (meta["start_s"] + meta["end_s"])
    os.makedirs(folder, exist_ok=True)
    np.savez_compressed(npz, curves=curves, signature=np.array(signature))
    meta.to_csv(csv, index=False)
    return curves, meta


def filter_keep_mask(scores):
    """Quality filter: drops windows below the 10th percentile of their correlation with the reference median,
    unless too few windows exist or too few would remain. Returns (keep mask, threshold)."""
    scores = np.asarray(scores, dtype=float)
    if len(scores) <= max(8, int(1 / DROP_WORST_WINDOW_FRACTION)):
        return np.ones(len(scores), dtype=bool), -np.inf
    thr = float(np.quantile(scores, DROP_WORST_WINDOW_FRACTION))
    keep = scores >= thr
    if keep.sum() < MIN_WINDOWS_PER_BRIDGE:
        return np.ones(len(scores), dtype=bool), -np.inf
    return keep, thr


def order_by_center(meta, ids):
    """Window ids ordered by center time (ties: duration, then start)."""
    m = meta.loc[ids]
    return np.asarray(ids)[np.lexsort((m["start_s"].values, m["scale_s"].values, m["center_s"].values))]


def select_windows(curves, meta, mode):
    """
    Assigns every candidate window a role and returns the training and held-out sets of each bridge.

    mode = "train_only"  (used throughout the paper)
        order by center time -> last 20 % = held-out block (untouched) -> purge training windows that share samples
        with any held-out window -> quality filter with a training-only median reference and threshold
        -> same number of training windows for all bridges.
    mode = "all_windows"  (comparison)
        quality filter with the median of all candidate windows -> random balancing of all windows
        -> order by center time -> last 20 % = held out -> purge -> same number of training windows.
    mode = "none"  (comparison)
        as "train_only" but without the quality filter.
    In every mode, held-out windows below the training-derived threshold are flagged, not removed.
    """
    meta = meta.copy()
    meta["role"] = "candidate"
    meta["allref_score"] = np.nan
    meta["allref_removed"] = False
    meta["trainref_score"] = np.nan
    meta["test_flagged"] = False

    # decision of the filter that uses all windows as reference, recorded in every mode for the comparison
    for b in BRIDGE_NAMES:
        ids = meta.index[meta["bridge"] == b].to_numpy()
        s = row_corr_ref(curves[ids], np.median(curves[ids], axis=0))
        keep, _ = filter_keep_mask(s)
        meta.loc[ids, "allref_score"] = s
        meta.loc[ids, "allref_removed"] = ~keep

    split = {}
    if mode == "all_windows":
        kept = {b: meta.index[(meta["bridge"] == b) & ~meta["allref_removed"]].to_numpy() for b in BRIDGE_NAMES}
        meta.loc[meta["allref_removed"], "role"] = "filtered_out"
        n_bal = min(len(v) for v in kept.values())
        for k, b in enumerate(BRIDGE_NAMES):
            ids = kept[b]
            if len(ids) > n_bal:
                sel = np.sort(np.random.default_rng(BALANCE_RANDOM_SEED + k).choice(len(ids), size=n_bal, replace=False))
                meta.loc[np.setdiff1d(ids, ids[sel]), "role"] = "not_sampled"
                ids = ids[sel]
            ids = order_by_center(meta, ids)
            n_test = max(1, int(round(len(ids) * TEST_FRAC)))
            split[b] = [ids[:-n_test], ids[-n_test:]]
    elif mode in ("train_only", "none"):
        for b in BRIDGE_NAMES:
            ids = order_by_center(meta, meta.index[meta["bridge"] == b].to_numpy())
            n_test = max(1, int(round(len(ids) * TEST_FRAC)))
            split[b] = [ids[:-n_test], ids[-n_test:]]
    else:
        raise ValueError(f"Unknown filter mode {mode!r}")

    for b in BRIDGE_NAMES:
        train_ids, test_ids = split[b]
        meta.loc[test_ids, "role"] = "test"
        # purge: no training window may share samples with (or come within SPLIT_GAP_SECONDS of) the held-out block
        t0 = meta.loc[test_ids, "start_s"].min()
        purge = meta.loc[train_ids, "end_s"].to_numpy() > t0 - SPLIT_GAP_SECONDS + 1e-9
        meta.loc[train_ids[purge], "role"] = "purged"
        train_ids = train_ids[~purge]

        ref_train = np.median(curves[train_ids], axis=0)
        s_tr = row_corr_ref(curves[train_ids], ref_train)
        keep, thr = filter_keep_mask(s_tr)
        meta.loc[train_ids, "trainref_score"] = s_tr
        s_te = row_corr_ref(curves[test_ids], ref_train)
        meta.loc[test_ids, "trainref_score"] = s_te
        meta.loc[test_ids, "test_flagged"] = s_te < thr
        if mode == "train_only":
            meta.loc[train_ids[~keep], "role"] = "filtered_out"
            train_ids = train_ids[keep]
        split[b] = [train_ids, test_ids]

    # equal number of training windows for every bridge (random, fixed seed, kept in temporal order)
    n_train = min(len(split[b][0]) for b in BRIDGE_NAMES)
    data = {}
    for k, b in enumerate(BRIDGE_NAMES):
        train_ids, test_ids = split[b]
        if len(train_ids) > n_train:
            sel = np.sort(np.random.default_rng(BALANCE_RANDOM_SEED + 100 + k).choice(len(train_ids), size=n_train, replace=False))
            meta.loc[np.setdiff1d(train_ids, train_ids[sel]), "role"] = "not_sampled"
            train_ids = order_by_center(meta, train_ids[sel])
        meta.loc[train_ids, "role"] = "train"
        data[b] = BridgeData(
            fs=float(meta.loc[train_ids[0], "fs"]),
            train_curves=curves[train_ids],
            test_curves=curves[test_ids],
            train_ref_curve=np.median(curves[train_ids], axis=0).astype(np.float32),
            test_ref_curve=np.median(curves[test_ids], axis=0).astype(np.float32),
            test_flagged=meta.loc[test_ids, "test_flagged"].to_numpy(dtype=bool),
            train_window_ids=train_ids,
            test_window_ids=test_ids,
        )
    return data, meta


def build_split_datasets(data_dict):
    """Training and held-out windows of all bridges in one set of arrays."""
    sizes = lambda key: [len(getattr(data_dict[b], key)) for b in BRIDGE_NAMES]
    stack = lambda key: np.concatenate([getattr(data_dict[b], key) for b in BRIDGE_NAMES])
    n_tr, n_te = sizes("train_curves"), sizes("test_curves")
    train_curves, test_curves = stack("train_curves").astype(np.float32), stack("test_curves").astype(np.float32)
    return dict(
        train_curves=train_curves, train_features=curve_derivative_features(train_curves),
        train_labels_idx=np.repeat(np.arange(len(BRIDGE_NAMES)), n_tr).astype(np.int64), train_names=np.repeat(BRIDGE_NAMES, n_tr),
        test_curves=test_curves, test_features=curve_derivative_features(test_curves), test_names=np.repeat(BRIDGE_NAMES, n_te),
        test_flagged=stack("test_flagged"), test_window_ids=stack("test_window_ids"), train_window_ids=stack("train_window_ids"),
    )


def prepare(mode="train_only", variant="native"):
    """Window spectra -> split -> training and held-out sets for one filter mode and processing variant."""
    curves, meta = load_all_window_records(variant)
    data, roles = select_windows(curves, meta, mode)
    return dict(curves=curves, data=data, roles=roles, ds=build_split_datasets(data), name=mode if variant == "native" else f"{mode}_{variant}")


# ============================================================
# 5. MODELS: VAE, PCA AND TCFM
# ============================================================
class VAE(nn.Module):
    def __init__(self, in_dim, hidden=384, latent_dim=6, dropout=0.10):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
        )
        self.mu = nn.Linear(hidden // 2, latent_dim)
        self.logvar = nn.Linear(hidden // 2, latent_dim)

        # learned 2D projection head from the richer internal latent
        self.proj2d = nn.Sequential(
            nn.Linear(latent_dim, PROJ2D_HIDDEN),
            nn.GELU(),
            nn.Linear(PROJ2D_HIDDEN, LATENT_MAP_DIM),
        )

        self.dec = nn.Sequential(
            nn.Linear(latent_dim, hidden // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, in_dim),
        )

    def encode(self, x):
        h = self.enc(x)
        return self.mu(h), self.logvar(h)

    def project(self, z):
        return self.proj2d(z)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        return self.dec(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        coords2 = self.project(mu)
        return recon, mu, logvar, z, coords2


def build_hybrid_distance_matrix(curves, eps=1e-8):
    n = curves.shape[0]
    if n < 2:
        return torch.zeros((n, n), device=curves.device, dtype=curves.dtype)

    x_center = curves - curves.mean(dim=1, keepdim=True)
    x_norm = F.normalize(x_center, dim=1, eps=eps)
    corr = torch.clamp(x_norm @ x_norm.T, -1.0, 1.0)
    d_corr = (1.0 - corr) / 2.0

    d_rmse = torch.cdist(curves, curves, p=2) / math.sqrt(curves.shape[1])

    xw = torch.clamp(curves, min=eps)
    xw = xw / (xw.sum(dim=1, keepdim=True) + eps)
    idx = torch.linspace(0.0, 1.0, curves.shape[1], device=curves.device).view(1, -1)
    centroid = (xw * idx).sum(dim=1)
    spread = torch.sqrt((xw * (idx - centroid[:, None]) ** 2).sum(dim=1) + eps)
    peak_idx = torch.argmax(curves, dim=1).float() / max(curves.shape[1] - 1, 1)

    d_peak = torch.abs(peak_idx[:, None] - peak_idx[None, :])
    d_spread = torch.abs(spread[:, None] - spread[None, :])
    d_centroid = torch.abs(centroid[:, None] - centroid[None, :])

    mask = ~torch.eye(n, dtype=torch.bool, device=curves.device)

    def norm_offdiag(mat):
        vals = mat[mask]
        return mat / (vals.mean() + eps)

    d_hybrid = (
        HYBRID_W_CORR * norm_offdiag(d_corr) +
        HYBRID_W_RMSE * norm_offdiag(d_rmse) +
        HYBRID_W_PEAK * norm_offdiag(d_peak) +
        HYBRID_W_SPREAD * norm_offdiag(0.5 * (d_spread + d_centroid))
    )
    return d_hybrid


def pairwise_similarity_loss(coords2, curves, tau=0.18, eps=1e-8):
    """
    Hybrid spectral similarity:
      - correlation distance
      - normalized RMSE distance
      - dominant peak-location difference
      - spectral spread difference
    This gives the latent space a more physically faithful notion of similarity.
    """
    n = curves.shape[0]
    if n < 3:
        return coords2.sum() * 0.0

    d_hybrid = build_hybrid_distance_matrix(curves, eps=eps)
    d_z = torch.cdist(coords2, coords2, p=2)

    mask = ~torch.eye(n, dtype=torch.bool, device=curves.device)

    def norm_offdiag(mat):
        vals = mat[mask]
        return mat / (vals.mean() + eps)

    d_z = norm_offdiag(d_z)
    dxv = d_hybrid[mask]
    dzv = d_z[mask]
    w = torch.exp(-dxv / max(tau, eps))
    loss = ((dzv - dxv) ** 2 * w).sum() / (w.sum() + eps)
    return loss


def local_similarity_graph_loss(coords, curves, k=8, tau=0.22, eps=1e-8):
    """
    Neighborhood/manifold smoothness loss: spectrally similar windows should stay close
    in latent space without collapsing entire classes into isolated islands.
    """
    n = curves.shape[0]
    if n <= 2:
        return coords.sum() * 0.0

    d_hybrid = build_hybrid_distance_matrix(curves, eps=eps)
    diag_mask = torch.eye(n, dtype=torch.bool, device=curves.device)
    d_hybrid = d_hybrid.masked_fill(diag_mask, float('inf'))
    k = min(k, n - 1)
    knn_dist, knn_idx = torch.topk(d_hybrid, k=k, dim=1, largest=False)

    neighbor_coords = coords[knn_idx]
    diffs = coords.unsqueeze(1) - neighbor_coords
    weights = torch.exp(-knn_dist / max(tau, eps))
    loss = (weights.unsqueeze(-1) * diffs.pow(2)).sum() / (weights.sum() * coords.shape[1] + eps)
    return loss


def train_vae(train_curves, train_features, train_labels_idx):
    x_feat = torch.from_numpy(train_features.astype(np.float32))
    x_curve = torch.from_numpy(train_curves.astype(np.float32))
    y = torch.from_numpy(train_labels_idx.astype(np.int64))
    ds = TensorDataset(x_feat, x_curve, y)
    dl = DataLoader(ds, batch_size=VAE_BATCH_SIZE, shuffle=True, drop_last=False)

    model = VAE(
        in_dim=train_features.shape[1],
        hidden=VAE_HIDDEN,
        latent_dim=LATENT_DIM_INTERNAL,
        dropout=VAE_DROPOUT,
    ).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=VAE_LR, weight_decay=VAE_WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=0.5, patience=VAE_LR_PATIENCE, min_lr=1e-5
    )
    mse = nn.MSELoss()

    best_state = None
    best_loss = float("inf")
    epochs_no_improve = 0

    for ep in range(VAE_EPOCHS):
        model.train()
        losses = []
        for xb_feat, xb_curve, yb in dl:
            xb_feat = xb_feat.to(DEVICE)
            xb_curve = xb_curve.to(DEVICE)
            yb = yb.to(DEVICE)

            recon, mu, logvar, _, coords2 = model(xb_feat)

            curve_part = recon[:, :xb_curve.shape[1]]
            deriv_part = recon[:, xb_curve.shape[1]:]
            true_deriv = xb_feat[:, xb_curve.shape[1]:]

            recon_loss_curve = mse(curve_part, xb_curve)
            recon_loss_deriv = mse(deriv_part, true_deriv)
            deriv_loss = mse(curve_part[:, 1:] - curve_part[:, :-1], xb_curve[:, 1:] - xb_curve[:, :-1])
            kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
            pair_loss = pairwise_similarity_loss(coords2, xb_curve, tau=PAIRWISE_TAU)

            manifold_loss_2d = local_similarity_graph_loss(
                coords2, xb_curve, k=MANIFOLD_NEIGHBORS, tau=MANIFOLD_TAU
            )
            manifold_loss_full = local_similarity_graph_loss(
                mu, xb_curve, k=MANIFOLD_NEIGHBORS, tau=MANIFOLD_TAU
            )

            loss = (
                recon_loss_curve +
                DERIV_RECON_LAMBDA * (recon_loss_deriv + deriv_loss) +
                KL_BETA * kl +
                PAIRWISE_LAMBDA * pair_loss +
                MANIFOLD_LAMBDA_2D * manifold_loss_2d +
                MANIFOLD_LAMBDA_FULL * manifold_loss_full
            )

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.item()))

        epoch_loss = float(np.mean(losses))
        scheduler.step(epoch_loss)
        TRAINING_LOG.append({"model": "VAE", "epoch": ep + 1, "loss": epoch_loss, "lr": opt.param_groups[0]["lr"]})

        if epoch_loss < best_loss - 1e-5:
            best_loss = epoch_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if (ep + 1) % 50 == 0:
            lr = opt.param_groups[0]["lr"]
            print(f"VAE epoch {ep+1}/{VAE_EPOCHS} loss={epoch_loss:.5f} lr={lr:.2e}")

        if epochs_no_improve >= VAE_EARLY_STOP_PATIENCE:
            print(f"VAE early stopping at epoch {ep+1}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(torch.linspace(math.log(1.0), math.log(1000.0), half, device=t.device))
        args = t * freqs[None, :]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=1)
        if emb.shape[1] < self.dim:
            emb = torch.cat([emb, torch.zeros((len(t), self.dim - emb.shape[1]), device=t.device)], dim=1)
        return emb


class CFMTransformer(nn.Module):
    def __init__(self, coeff_dim, cond_dim=2, hidden=256, nhead=4, num_layers=4, dropout=0.12):
        super().__init__()
        self.coeff_dim = coeff_dim
        self.time_emb = SinusoidalTimeEmbedding(hidden)
        self.xt_proj = nn.Linear(coeff_dim, hidden)
        self.cond_proj = nn.Linear(cond_dim, hidden)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=nhead,
            batch_first=True,
            dim_feedforward=hidden * 3,
            dropout=dropout,
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.out = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, coeff_dim),
        )

    def forward(self, xt, t, cond):
        tok_xt = self.xt_proj(xt)
        tok_cond = self.cond_proj(cond)
        tok_time = self.time_emb(t)
        tokens = torch.stack([tok_xt, tok_cond, tok_time], dim=1)
        h = self.transformer(tokens)
        h = h.mean(dim=1)
        return self.out(h)


def coeffs_to_curve_torch(coeffs, pca_components_t, pca_mean_t):
    curve = coeffs @ pca_components_t + pca_mean_t
    return torch.clamp(curve, 0.0, 1.0)


def cfm_generate_batch_differentiable(model, cond, coeff_dim, n_steps=PATH_EULER_STEPS, init_mode="zero"):
    if cond.ndim == 1:
        cond = cond.view(1, -1)
    batch = cond.shape[0]
    if init_mode == "zero":
        x = torch.zeros((batch, coeff_dim), device=cond.device, dtype=cond.dtype)
    else:
        x = torch.randn((batch, coeff_dim), device=cond.device, dtype=cond.dtype)
    dt = 1.0 / n_steps
    for k in range(n_steps):
        tval = (k + 0.5) / n_steps
        t = torch.full((batch, 1), tval, device=cond.device, dtype=cond.dtype)
        v = model(x, t, cond)
        x = x + dt * v
    return x


def path_and_lipschitz_regularization(model, cond_batch, coeff_dim, pca_components_t, pca_mean_t):
    n = cond_batch.shape[0]
    if n < 4:
        zero = cond_batch.sum() * 0.0
        return zero, zero

    m = min(PATH_REG_BATCH, n // 2)
    perm = torch.randperm(n, device=cond_batch.device)
    idx_a = perm[:m]
    idx_b = perm[-m:]

    z_a = cond_batch[idx_a]
    z_b = cond_batch[idx_b]
    alpha = torch.rand((m, 1), device=cond_batch.device, dtype=cond_batch.dtype)
    z_mid = (1.0 - alpha) * z_a + alpha * z_b

    coeff_a = cfm_generate_batch_differentiable(model, z_a, coeff_dim=coeff_dim, n_steps=PATH_EULER_STEPS)
    coeff_b = cfm_generate_batch_differentiable(model, z_b, coeff_dim=coeff_dim, n_steps=PATH_EULER_STEPS)
    coeff_mid = cfm_generate_batch_differentiable(model, z_mid, coeff_dim=coeff_dim, n_steps=PATH_EULER_STEPS)

    target_coeff_mid = ((1.0 - alpha) * coeff_a + alpha * coeff_b).detach()
    curve_mid = coeffs_to_curve_torch(coeff_mid, pca_components_t, pca_mean_t)
    target_curve_mid = coeffs_to_curve_torch(target_coeff_mid, pca_components_t, pca_mean_t)

    d_curve_mid = curve_mid[:, 1:] - curve_mid[:, :-1]
    d_target_mid = target_curve_mid[:, 1:] - target_curve_mid[:, :-1]

    path_loss = (
        F.mse_loss(coeff_mid, target_coeff_mid) +
        F.mse_loss(curve_mid, target_curve_mid) +
        PATH_DERIV_LAMBDA * F.mse_loss(d_curve_mid, d_target_mid)
    )

    delta = LIPSCHITZ_DELTA_STD * torch.randn_like(z_a)
    z_near = z_a + delta
    coeff_near = cfm_generate_batch_differentiable(model, z_near, coeff_dim=coeff_dim, n_steps=PATH_EULER_STEPS)
    curve_a = coeffs_to_curve_torch(coeff_a, pca_components_t, pca_mean_t)
    curve_near = coeffs_to_curve_torch(coeff_near, pca_components_t, pca_mean_t)

    slope = torch.norm((curve_near - curve_a).reshape(m, -1), dim=1) / (torch.norm(delta, dim=1) + 1e-8)
    lipschitz_loss = torch.mean(F.relu(slope - LIPSCHITZ_TARGET) ** 2)
    return path_loss, lipschitz_loss


def train_cfm(latent_full_train, coeffs_train, pca):
    x = torch.from_numpy(coeffs_train.astype(np.float32))
    c = torch.from_numpy(latent_full_train.astype(np.float32))
    ds = TensorDataset(x, c)
    dl = DataLoader(ds, batch_size=CFM_BATCH_SIZE, shuffle=True, drop_last=False)

    pca_components_t = torch.tensor(pca.components_.astype(np.float32), device=DEVICE)
    pca_mean_t = torch.tensor(pca.mean_.astype(np.float32), device=DEVICE)

    model = CFMTransformer(
        coeff_dim=coeffs_train.shape[1],
        cond_dim=latent_full_train.shape[1],
        hidden=CFM_HIDDEN,
        num_layers=CFM_LAYERS,
        dropout=CFM_DROPOUT,
    ).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=CFM_LR, weight_decay=CFM_WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=0.5, patience=CFM_LR_PATIENCE, min_lr=1e-5
    )
    mse = nn.MSELoss()

    best_state = None
    best_loss = float("inf")
    epochs_no_improve = 0

    for ep in range(CFM_EPOCHS):
        model.train()
        losses = []
        for x1, cond in dl:
            x1 = x1.to(DEVICE)
            cond = cond.to(DEVICE)

            cond_aug = cond + CFM_COORD_NOISE_STD * torch.randn_like(cond)
            x1_aug = x1 + CFM_COEFF_NOISE_STD * torch.randn_like(x1)

            x0 = torch.randn_like(x1_aug)
            t = torch.rand((len(x1_aug), 1), device=DEVICE)
            xt = (1 - t) * x0 + t * x1_aug
            v_target = x1_aug - x0
            v_pred = model(xt, t, cond_aug)

            cond_near = cond_aug + CFM_LOCAL_DELTA_STD * torch.randn_like(cond_aug)
            v_near = model(xt, t, cond_near)
            smooth_loss = mse(v_pred, v_near)

            if PATH_REG_LAMBDA > 0.0 or LIPSCHITZ_LAMBDA > 0.0:
                path_loss, lipschitz_loss = path_and_lipschitz_regularization(
                    model, cond_aug, coeff_dim=coeffs_train.shape[1],
                    pca_components_t=pca_components_t, pca_mean_t=pca_mean_t
                )
            else:
                zero = v_pred.sum() * 0.0
                path_loss, lipschitz_loss = zero, zero

            loss = (
                mse(v_pred, v_target) +
                CFM_SMOOTH_LAMBDA * smooth_loss +
                PATH_REG_LAMBDA * path_loss +
                LIPSCHITZ_LAMBDA * lipschitz_loss
            )

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.item()))

        epoch_loss = float(np.mean(losses))
        scheduler.step(epoch_loss)
        TRAINING_LOG.append({"model": "TCFM", "epoch": ep + 1, "loss": epoch_loss, "lr": opt.param_groups[0]["lr"]})

        if epoch_loss < best_loss - 1e-5:
            best_loss = epoch_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if (ep + 1) % 50 == 0:
            lr = opt.param_groups[0]["lr"]
            print(f"CFM epoch {ep+1}/{CFM_EPOCHS} loss={epoch_loss:.5f} lr={lr:.2e}")

        if epochs_no_improve >= CFM_EARLY_STOP_PATIENCE:
            print(f"CFM early stopping at epoch {ep+1}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


def encode_latents(model, features):
    with torch.no_grad():
        mu, _ = model.encode(torch.from_numpy(features.astype(np.float32)).to(DEVICE))
        coords2 = model.project(mu)
        return mu.cpu().numpy().astype(np.float32), coords2.cpu().numpy().astype(np.float32)


def decode_curves(vae_model, Z):
    """VAE decoder output (spectral part) for full-latent vectors Z."""
    with torch.no_grad():
        out = vae_model.decode(torch.from_numpy(np.asarray(Z, dtype=np.float32)).to(DEVICE)).cpu().numpy()
    return out[:, :N_COMMON_FREQ]


def project_2d(vae_model, Z):
    """Learned 2D projection head P_psi applied to full-latent vectors Z."""
    with torch.no_grad():
        return vae_model.project(torch.from_numpy(np.asarray(Z, dtype=np.float32)).to(DEVICE)).cpu().numpy()


def tcfm_coeffs(cfm_model, conds, coeff_dim, batch=512):
    """PCA coefficients generated by TCFM for many conditioning latents at once (zero start, Euler steps)."""
    conds = np.asarray(conds, dtype=np.float32)
    out = []
    with torch.no_grad():
        for i in range(0, len(conds), batch):
            c = torch.from_numpy(conds[i:i + batch]).to(DEVICE)
            out.append(cfm_generate_batch_differentiable(cfm_model, c, coeff_dim, n_steps=N_EULER_STEPS,
                                                         init_mode="zero").cpu().numpy())
    return np.vstack(out)


def model_folder(name, seed):
    """Folder of one set of models. New models are saved in MODELS_FOLDER. Models that were trained before and saved in
    another subfolder of FOLDER (in a folder named "checkpoints") are used from there."""
    own = os.path.join(MODELS_FOLDER, name, f"seed_{seed}")
    if REUSE_SAVED_MODELS and not os.path.exists(os.path.join(own, "models.pt")):
        for f in sorted(glob.glob(os.path.join(glob.escape(FOLDER), "*", "checkpoints", name, f"seed_{seed}", "models.pt"))):
            return os.path.dirname(f)
    return own


def train_or_load(seed, P):
    """VAE, PCA and TCFM of one seed: loaded if they were saved for the same split, otherwise trained
    (seed -> VAE -> PCA -> TCFM) and saved."""
    ds, d = P["ds"], model_folder(P["name"], seed)
    p_models, p_pca, p_split = (os.path.join(d, f) for f in ("models.pt", "pca.pkl", "split_window_ids.npz"))
    if REUSE_SAVED_MODELS and all(os.path.exists(p) for p in (p_models, p_pca, p_split)):
        sp = np.load(p_split)
        if not (np.array_equal(sp["train_ids"], ds["train_window_ids"]) and np.array_equal(sp["test_ids"], ds["test_window_ids"])):
            raise RuntimeError(f"The models in {d} were trained on a different split. Delete them or set REUSE_SAVED_MODELS = False.")
        ck = torch.load(p_models, map_location=DEVICE)
        vae = VAE(in_dim=ck["vae_in_dim"], hidden=VAE_HIDDEN, latent_dim=LATENT_DIM_INTERNAL, dropout=VAE_DROPOUT).to(DEVICE)
        vae.load_state_dict(ck["vae"])
        vae.eval()
        cfm = CFMTransformer(coeff_dim=ck["coeff_dim"], cond_dim=ck["cond_dim"], hidden=CFM_HIDDEN,
                             num_layers=CFM_LAYERS, dropout=CFM_DROPOUT).to(DEVICE)
        cfm.load_state_dict(ck["cfm"])
        cfm.eval()
        with open(p_pca, "rb") as fh:
            pca = pickle.load(fh)
        print(f"Loaded models: {P['name']}, seed {seed}")
        return vae, pca, cfm

    print(f"Training models: {P['name']}, seed {seed}")
    set_seed(seed)
    TRAINING_LOG.clear()
    vae = train_vae(ds["train_curves"], ds["train_features"], ds["train_labels_idx"])
    latent_full_train, _ = encode_latents(vae, ds["train_features"])
    pca_dim = max(8, min(PCA_DIM, ds["train_curves"].shape[0] - 1, ds["train_curves"].shape[1]))
    pca = PCA(n_components=pca_dim, random_state=seed)
    coeffs_train = pca.fit_transform(ds["train_curves"]).astype(np.float32)
    cfm = train_cfm(latent_full_train, coeffs_train, pca)

    os.makedirs(d, exist_ok=True)
    torch.save({"vae": vae.state_dict(), "cfm": cfm.state_dict(), "seed": seed,
                "vae_in_dim": int(ds["train_features"].shape[1]), "coeff_dim": int(coeffs_train.shape[1]),
                "cond_dim": int(latent_full_train.shape[1])}, p_models)
    with open(p_pca, "wb") as fh:
        pickle.dump(pca, fh)
    np.savez(p_split, train_ids=ds["train_window_ids"], test_ids=ds["test_window_ids"])
    pd.DataFrame(TRAINING_LOG).to_csv(os.path.join(d, "training_log.csv"), index=False)
    print(f"Saved models to {d}")
    return vae, pca, cfm


# ============================================================
# 6. QUERY OPERATOR: 2D query -> lifting -> TCFM -> anchoring -> spectrum
# ============================================================
def compute_bridge_centers(latent_array, label_names):
    centers = {}
    for b in BRIDGE_NAMES:
        centers[b] = latent_array[label_names == b].mean(axis=0)
    return centers


def lift_2d(query_xy, latent_xy_train, latent_full_train, centers2d, centersfull, gamma=QUERY_CENTER_BLEND,
            k=QUERY_NEIGHBORS, tau=QUERY_LATENT_TAU, tau_c=BACKGROUND_TAU):
    """Query lifting: weighted mean of the 6D latents of the k nearest training windows, blended with the weighted
    bridge centers. Returns the lifted latent, the neighbors, their weights and the center weights."""
    q = np.asarray(query_xy, dtype=np.float32).reshape(1, 2)
    d2 = np.sum((latent_xy_train - q) ** 2, axis=1)
    idx = np.argsort(d2)[:min(k, len(d2))]
    logits = -d2[idx] / max(tau ** 2, 1e-8)
    w = np.exp(logits - logits.max())
    w = w / w.sum()
    z_local = w @ latent_full_train[idx]
    c2 = np.vstack([centers2d[b] for b in BRIDGE_NAMES])
    cf = np.vstack([centersfull[b] for b in BRIDGE_NAMES])
    w_c = softmax_weights(q.ravel(), c2, tau=tau_c)
    z = (1.0 - gamma) * z_local + gamma * (w_c @ cf)
    return z.astype(np.float32), idx, w, w_c


def anchor_with_neighbours(z, latent_full_train, coeffs_train):
    """Anchoring: weighted mean of the PCA coefficients of the nearest training latents, and these neighbors."""
    d2 = np.sum((latent_full_train - np.asarray(z, dtype=np.float32)[None, :]) ** 2, axis=1)
    idx = np.argsort(d2)[:min(COEFF_ANCHOR_K, len(d2))]
    logits = -d2[idx] / max(COEFF_ANCHOR_TAU ** 2, 1e-8)
    w = np.exp(logits - logits.max())
    w = w / w.sum()
    return (w @ coeffs_train[idx]).astype(np.float32), idx


def displayed_weights(center_w):
    """Center weights as displayed in the ISLA background and in Fig. 5c: sharpened by a power of 6, rows sum to 1."""
    w = np.asarray(center_w, float) ** BACKGROUND_WEIGHT_POWER
    return w / w.sum(axis=1, keepdims=True)


class Atlas:
    """The trained atlas of one seed: latents, bridge centers, held-out references, and the full query pathway."""

    def __init__(self, seed, P):
        self.seed, self.ds, self.data = seed, P["ds"], P["data"]
        self.vae, self.pca, self.cfm = train_or_load(seed, P)
        self.ntr, self.nte = self.ds["train_names"], self.ds["test_names"]
        self.Ztr, self.Ytr = encode_latents(self.vae, self.ds["train_features"])       # 6D latents and 2D map, training windows
        self.Zte, self.Yte = encode_latents(self.vae, self.ds["test_features"])        # the same for the held-out windows
        self.centers2d, self.centers6d = compute_bridge_centers(self.Ytr, self.ntr), compute_bridge_centers(self.Ztr, self.ntr)
        self.c2 = np.vstack([self.centers2d[b] for b in BRIDGE_NAMES])
        self.cf = np.vstack([self.centers6d[b] for b in BRIDGE_NAMES])
        self.coeffs = self.pca.transform(self.ds["train_curves"]).astype(np.float32)
        self.D = np.linalg.norm(self.c2[:, None] - self.c2[None], axis=2)              # distances between the centers
        self.L_ref = float(self.D[np.triu_indices(6, 1)].mean())
        self.refs = np.vstack([self.data[b].test_ref_curve for b in BRIDGE_NAMES])     # median held-out spectrum per bridge

    def tcfm(self, Z):
        """PCA coefficients that TCFM generates for 6D latents."""
        return tcfm_coeffs(self.cfm, Z, self.pca.n_components_)

    def lift(self, xy, **settings):
        """Lifting of several 2D points; one (latent, neighbors, weights, center weights) per point."""
        return [lift_2d(q, self.Ytr, self.Ztr, self.centers2d, self.centers6d, **settings) for q in np.asarray(xy, np.float32)]

    def anchor(self, Z):
        """Anchor coefficients and anchoring neighbors of 6D latents."""
        a = [anchor_with_neighbours(z, self.Ztr, self.coeffs) for z in Z]
        return np.vstack([i[0] for i in a]), np.array([i[1] for i in a])

    def family(self, X):
        """Pearson r of spectra with the six bridge references, and the bridge with the largest r."""
        R = np.stack([row_corr_ref(X, r) for r in self.refs], 1)
        return R, np.array(BRIDGE_NAMES)[R.argmax(1)]

    def query(self, xy):
        """Full pathway at 2D points: spectra, lifted latents, neighbors, center weights and returned families."""
        xy = np.atleast_2d(np.asarray(xy, np.float32))
        lifted = self.lift(xy)
        Z = np.vstack([l[0] for l in lifted])
        anchor, anchor_idx = self.anchor(Z)
        X = np.clip(self.pca.inverse_transform((1 - COEFF_ANCHOR_BLEND) * self.tcfm(Z) + COEFF_ANCHOR_BLEND * anchor), 0, 1)
        R, family = self.family(X)
        return dict(xy=xy, X=X, Z=Z, lift_idx=np.array([l[1] for l in lifted]), center_w=np.array([l[3] for l in lifted]),
                    anchor_idx=anchor_idx, r_refs=R, family=family)


LOADED = {}                          # atlases of this run, so that every model is loaded or trained once


def load_atlases(seeds, mode="train_only", variant="native"):
    """Prepared data and the atlases {seed: Atlas} of one filter mode and processing variant."""
    if (mode, variant) not in LOADED:
        LOADED[(mode, variant)] = (prepare(mode, variant), {})
    P, atlases = LOADED[(mode, variant)]
    for s in seeds:
        if s not in atlases:
            atlases[s] = Atlas(s, P)
    return P, {s: atlases[s] for s in seeds}


def path_points(A, n_between=N_INTERPOLATION_POINTS, n_outward=N_EXTRAPOLATION_POINTS, step=None):
    """Query points of the three paths between bridge centers and of the six outward paths, as a table
    (kind, path, start, end, alpha, x, y). step = None: the points of the paper; otherwise every step in alpha."""
    a_between = np.linspace(0.0, 1.0, n_between) if step is None else np.round(np.arange(0.0, 1.0 + 1e-9, step), 3)
    a_outward = np.linspace(0.0, EXTRAPOLATION_ALPHA_MAX, n_outward) if step is None else np.round(np.arange(0.0, EXTRAPOLATION_ALPHA_MAX + 1e-9, step), 3)
    c2, rows = A.centers2d, []
    for k, (b0, b1) in enumerate(INTERPOLATION_PAIRS, start=1):
        for a in a_between:
            rows.append(("between", f"Path {k}: {b0}-{b1}", b0, b1, float(a), *((1 - a) * c2[b0] + a * c2[b1])))
    for k, b in enumerate(BRIDGE_NAMES, start=1):
        d = c2[b] - np.mean(np.vstack([c2[o] for o in BRIDGE_NAMES if o != b]), axis=0)      # away from the centroid of the other centers
        d = d / max(np.linalg.norm(d), 1e-8)
        for a in a_outward:
            rows.append(("outward", f"Path O{k}: {b}", b, b, float(a), *(c2[b] + a * A.L_ref * d)))
    return pd.DataFrame(rows, columns=["kind", "path", "start", "end", "alpha", "x", "y"])


def mean_consecutive_r(X, paths):
    """Mean Pearson r between consecutive spectra of each path."""
    return pd.Series({p: float(row_corr(X[m][:-1], X[m][1:]).mean()) for p in paths.unique() for m in [(paths == p).to_numpy()]}, name="mean_consecutive_r")


def merge_b123(f):
    """Bridges 1-3 have nearly the same spectrum and are treated as one family where the text says so."""
    return np.array(["B1-3" if x in ("B1", "B2", "B3") else x for x in np.asarray(f)], dtype=object)


# ============================================================
# 7. EVALUATION AND MAP ELEMENTS SHARED BY THE EXPERIMENTS
# ============================================================
def panel_letter(ax, letter, dx=-0.18, dy=1.02):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")


def save_figure(fig, path):
    fig.savefig(path)
    plt.close(fig)
    print("Saved:", path)


def background(ax, A, xl, yl, contour=False, n=220):
    """Center proximity: softmax weights of the six centers, sharpened by a power of 6."""
    gx, gy = np.meshgrid(np.linspace(*xl, n), np.linspace(*yl, n))
    d2 = ((np.c_[gx.ravel(), gy.ravel()][:, None] - A.c2[None]) ** 2).sum(-1)
    w = displayed_weights(np.exp(-d2 / BACKGROUND_TAU ** 2))
    rgb = w @ np.array([to_rgb(COLORS[b]) for b in BRIDGE_NAMES])
    ax.imshow((1 - 0.45 * (1 - rgb)).reshape(n, n, 3).clip(0, 1), origin="lower", extent=[*xl, *yl], aspect="auto", zorder=0)
    if contour:
        m = w.argmax(1).reshape(n, n)
        for k in range(6):
            ax.contour(gx, gy, (m == k).astype(float), [0.5], colors="white", linewidths=0.8, zorder=1)
    ax.set_xlim(xl); ax.set_ylim(yl); ax.set_xlabel("Latent x"); ax.set_ylabel("Latent y")


def draw_windows(ax, A, s=12, center_size=42):
    """Training windows (filled), held-out windows (open) and bridge centers (X) on the 2D map."""
    for b in BRIDGE_NAMES:
        ax.scatter(*A.Ytr[A.ntr == b].T, s=s, color=COLORS[b], alpha=0.55, lw=0, zorder=3)
        ax.scatter(*A.Yte[A.nte == b].T, s=s, facecolors="none", edgecolors=COLORS[b], lw=0.7, zorder=4)
    ax.scatter(*A.c2.T, marker="X", s=center_size, color=[COLORS[b] for b in BRIDGE_NAMES], edgecolors="k", lw=0.9, zorder=6)


def center_labels(ax, A, offsets, fontsize=8):
    for j, b in enumerate(BRIDGE_NAMES):
        ax.annotate(b, A.c2[j], xytext=offsets[b], textcoords="offset points", fontsize=fontsize, ha="center", va="center", zorder=8,
                    bbox=dict(boxstyle="round,pad=.15", fc="white", ec=".5", lw=0.5), arrowprops=dict(arrowstyle="-", lw=0.7))


def map_keys(query=None):
    """Legend entries of the 2D map."""
    dot = lambda label, **k: Line2D([], [], marker=k.pop("marker", "o"), ls="", ms=k.pop("ms", 4.5), label=label, **k)
    h = [dot(DISPLAY[b], color=COLORS[b]) for b in BRIDGE_NAMES]
    h += [dot("Training window", color=".35"), dot("Held-out window", mfc="none", mec=".35"), dot("Bridge center", marker="X", mfc="w", mec="k", ms=6)]
    return h + ([dot(query, color="k")] if query else [])


def map_limits(P, left=0.09, right=0.12, bottom=0.12, top=0.07):
    a, b = P.min(0), P.max(0)
    s = b - a
    return (a[0] - s[0] * left, b[0] + s[0] * right), (a[1] - s[1] * bottom, b[1] + s[1] * top)


PATH_LABEL = dict(textcoords="offset points", ha="center", va="center", fontsize=8, bbox=dict(fc="white", ec="none", alpha=0.85, pad=1), zorder=9)


def draw_contributions(ax, displayed, lifting, anchoring, fontsize=8):
    """Share of each bridge in the displayed center proximity and among the lifting and anchoring neighbors of a query (Fig. 5c)."""
    for y, v in zip((2, 1, 0), (displayed, lifting, anchoring)):
        left = 0
        for b, share in zip(BRIDGE_NAMES, v):
            if share > 0:
                ax.barh(y, share, left=left, color=COLORS[b], edgecolor="w", lw=0.8, height=0.62)
                if share > 0.05:
                    ax.text(left + share / 2, y, b, ha="center", va="center", fontsize=fontsize, color="k" if b == "B2" else "w")
                left += share
    ax.set_yticks([2, 1, 0], ["Displayed center\nproximity", "18 lifting\nneighbors", "16 anchoring\nneighbors"])
    ax.set_xlim(0, 1); ax.set_xlabel("Share by bridge"); ax.spines["left"].set_visible(False)


def spectrum_axes(ax):
    ax.set_xlim(FMIN, FMAX); ax.set_ylim(0, 1.05); ax.set_xlabel("Frequency (Hz)"); ax.set_ylabel("Normalized SV$_1$")


# ============================================================
# EXPERIMENT 1. HELD-OUT AND BRIDGE-CENTER RECONSTRUCTION (Section 4.1)
# ============================================================
# ---------------- 1.2 Comparison with simpler mappings and without single components ----------------
METHODS = {
    "full": "(i) Full pathway (lifting, TCFM, anchoring)", "no_anchor": "(ii) Without anchoring",
    "anchor_only": "(iii) Anchoring only (no TCFM)", "no_center": "(iv) Without center blending",
    "vae_lift": "(v) VAE decoder at the lifted latent", "knn2d": "(vi) Neighbor-based interpolation",
    "nn2d": "(vii) Nearest training window", "center_median": "(viii) Median of nearest bridge",
    "tcfm6d": "6D latent: TCFM", "tcfm6d_anchor": "6D latent: TCFM and anchoring", "anchor6d": "6D latent: anchoring only",
    "vae6d": "6D latent: VAE decoder", "nn6d": "6D latent: nearest training window",
    "bridge_median": "Median training spectrum of the true bridge", "pca50": "PCA projection (upper bound)"}
FROM_2D = list(METHODS)[:8]


def map_from_2d(A, xy):
    """Spectra (before clipping) of the eight mappings that start from a 2D point, and the lifted latents."""
    inv, lam, curves = A.pca.inverse_transform, COEFF_ANCHOR_BLEND, A.ds["train_curves"]
    xy = np.asarray(xy, np.float32)
    lift = A.lift(xy)
    Z, Z0 = np.vstack([l[0] for l in lift]), np.vstack([l[0] for l in A.lift(xy, gamma=0.0)])
    C = A.tcfm(np.vstack([Z, Z0]))
    c, c0 = C[:len(Z)], C[len(Z):]
    a, a0 = A.anchor(Z)[0], A.anchor(Z0)[0]
    near = np.linalg.norm(xy[:, None] - A.c2[None], axis=2).argmin(1)
    med = np.vstack([np.median(curves[A.ntr == b], axis=0) for b in BRIDGE_NAMES])
    return {"full": inv((1 - lam) * c + lam * a), "no_anchor": inv(c), "anchor_only": inv(a),
            "no_center": inv((1 - lam) * c0 + lam * a0), "vae_lift": decode_curves(A.vae, Z),
            "knn2d": np.vstack([w @ curves[idx] for _, idx, w, _ in lift]),
            "nn2d": np.vstack([curves[idx[0]] for _, idx, _, _ in lift]), "center_median": med[near]}, Z


# ============================================================
# QUERY PATHS: figures and checks shared by Experiments 3 and 4
# ============================================================
QUERY_CHECKS = "3_4_query_operator"


def query_table(A, q, T):
    """Query points with the returned family, the nearest center, the neighbors that were used, and the correlations."""
    near = np.linalg.norm(q["xy"][:, None] - A.Yte[None], axis=2).argmin(1)
    count = lambda idx: ["+".join(f"{n} {b}" for b, n in sorted(Counter(A.ntr[i]).items())) for i in idx]
    R = pd.DataFrame(dict(path=T.path, alpha=T.alpha.round(2), family=q["family"], nearest_center=np.array(BRIDGE_NAMES)[q["center_w"].argmax(1)],
                          lifting_neighbors=count(q["lift_idx"]), anchoring_neighbors=count(q["anchor_idx"]),
                          nearest_heldout=A.nte[near], r_nearest_heldout=row_corr(q["X"], A.ds["test_curves"][near])))
    for j, b in enumerate(BRIDGE_NAMES):
        R[f"r_{b}"] = q["r_refs"][:, j]
    return R


# ---------------- Ablation of lifting and generation along the paths and on the held-out windows ----------------
LIFTINGS = ["knn_blend", "knn", "nn1", "inverse"]
GENERATORS = {"tcfm": 0.0, "tcfm_anchor": COEFF_ANCHOR_BLEND, "anchor": 1.0}


def invert_projection(vae_model, Y, Z0, steps=1500, lr=0.01, pull=1e-5):
    """For each query y, the 6D latent z nearest to the k-NN lift z0 such that P_psi(z) = y: gradient descent on
    |P_psi(z) - y|^2 + pull * |z - z0|^2 with the model weights frozen (inverted-projection lifting)."""
    params = list(vae_model.parameters())
    flags = [p.requires_grad for p in params]
    for p in params:
        p.requires_grad_(False)
    z = torch.tensor(np.asarray(Z0, dtype=np.float32), device=DEVICE, requires_grad=True)
    y = torch.tensor(np.asarray(Y, dtype=np.float32), device=DEVICE)
    z0 = z.detach().clone()
    opt = torch.optim.Adam([z], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        loss = ((vae_model.project(z) - y) ** 2).sum(dim=1).mean() + pull * ((z - z0) ** 2).sum(dim=1).mean()
        loss.backward()
        opt.step()
    for p, fl in zip(params, flags):
        p.requires_grad_(fl)
    return z.detach().cpu().numpy().astype(np.float32)


def reconstruct_variants(A, xy):
    """Spectra of every lifting x generator combination, and the lifted latents."""
    xy = np.asarray(xy, np.float32)
    full = A.lift(xy)
    lat = {"knn_blend": np.vstack([l[0] for l in full]), "knn": np.vstack([l[0] for l in A.lift(xy, gamma=0.0)]),
           "nn1": np.vstack([l[0] for l in A.lift(xy, gamma=0.0, k=1)])}
    lat["inverse"] = invert_projection(A.vae, xy, lat["knn"])
    C = A.tcfm(np.vstack([lat[v] for v in LIFTINGS]))
    rec = {}
    for j, v in enumerate(LIFTINGS):
        c, a = C[j * len(xy):(j + 1) * len(xy)], A.anchor(lat[v])[0]
        for g, lam in GENERATORS.items():
            rec[(v, g)] = np.clip(A.pca.inverse_transform((1 - lam) * c + lam * a), 0.0, 1.0)
    rec[("data", "knn_spectra")] = np.vstack([w @ A.ds["train_curves"][idx] for _, idx, w, _ in full])
    return rec, lat


def ablate_paths(A, run):
    """All variants along the densely sampled paths: returned family, position of the switch, distance to the data."""
    T = path_points(A, step=DENSE_ALPHA_STEP)
    xy = T[["x", "y"]].to_numpy(np.float32)
    rec, lat = reconstruct_variants(A, xy)
    D = np.linalg.norm(A.Ztr[:, None] - A.Ztr[None], axis=2)
    np.fill_diagonal(D, np.inf)
    spacing = np.median(D.min(1))                                   # median nearest-neighbor distance of the training latents
    parts = []
    for (lv, gv), X in rec.items():
        R, family = A.family(X)
        n = np.arange(len(R))
        q = T[["kind", "path", "start", "end", "alpha"]].assign(lifting=lv, generator=gv, family=family, r_to_family=R.max(1),
                r_to_start=R[n, [BRIDGE_NAMES.index(b) for b in T.start]], r_to_end=R[n, [BRIDGE_NAMES.index(b) for b in T.end]])
        q["r_to_next"] = np.r_[row_corr(X[:-1], X[1:]), np.nan]
        if lv in lat:
            q["latent_distance_to_data"] = np.linalg.norm(lat[lv][:, None] - A.Ztr[None], axis=2).min(1) / spacing
            q["projection_discrepancy_Lref"] = np.linalg.norm(project_2d(A.vae, lat[lv]) - xy, axis=1) / A.L_ref
        parts.append(q)
    P = pd.concat(parts, ignore_index=True)
    P.to_csv(os.path.join(run, "query_points.csv"), index=False)
    rows = []
    for (path, lv, gv), q in P.groupby(["path", "lifting", "generator"], sort=False):
        fam, a = q.family.tolist(), q.alpha.to_numpy()
        rows.append(dict(path=path, kind=q.kind.iloc[0], lifting=lv, generator=gv, families="-".join(dict.fromkeys(fam)),
                         switch_alphas=";".join(f"{a[j]:.2f}" for j in range(1, len(fam)) if fam[j] != fam[j - 1]),
                         largest_drop_alpha=float(a[1 + int(np.argmin(np.diff(q.r_to_start)))]),
                         mean_consecutive_r=float(q.r_to_next.iloc[:-1].mean()), r_to_start_at_end=float(q.r_to_start.iloc[-1]),
                         max_latent_distance_to_data=float(q.latent_distance_to_data.max())))
    return P, pd.DataFrame(rows)


def ablate_heldout(A, run):
    """The same variants on the held-out windows."""
    rec, _ = reconstruct_variants(A, A.Yte)
    H = pd.concat([pd.DataFrame(dict(bridge=A.nte, lifting=lv, generator=gv, Pearson_r=row_corr(X, A.ds["test_curves"])))
                   for (lv, gv), X in rec.items()], ignore_index=True)
    H.to_csv(os.path.join(run, "heldout_window_metrics.csv"), index=False)
    return H.groupby(["lifting", "generator", "bridge"], sort=False).Pearson_r.median().rename("r_median").reset_index()


def draw_ablation(P, path):
    P = P.assign(variant=P.lifting + "|" + P.generator)
    styles = [("knn_blend|tcfm_anchor", "Full pathway", "black", "-", "o"),
              ("knn|tcfm_anchor", "No center blending (γ = 0)", "#0072B2", "--", "s"),
              ("inverse|tcfm", "Inverted projection, TCFM only", "#D55E00", "-.", "^"),
              ("data|knn_spectra", "k-NN of training spectra (no model)", "#6B6B6B", ":", "x")]
    top = [("Path 1: B1-B4", "Path 1: Bridge 1 → 4"), ("Path 2: B4-B5", "Path 2: Bridge 4 → 5"), ("Path 3: B5-B6", "Path 3: Bridge 5 → 6")]
    bot = [("Path O4: B4", "Outward from Bridge 4"), ("Path O5: B5", "Outward from Bridge 5"), ("Path O6: B6", "Outward from Bridge 6")]
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.8), sharex="row", sharey="row")
    for row, (paths, ylab, xlab) in enumerate([(top, "r with start bridge", "Position along path, α"),
                                               (bot, "r with origin bridge", "Distance from center, α")]):
        for j, (key, title) in enumerate(paths):
            ax = axes[row, j]
            for v, lab, col, ls, mk in styles:
                q = P[(P.path == key) & (P.variant == v)]
                ax.plot(q.alpha, q.r_to_start, color=col, ls=ls, marker=mk, ms=3, lw=1.2, label=lab, mfc="none" if mk in "s^" else col)
            ax.set_title(title); ax.margins(x=0.03, y=0.06); ax.set_xlabel(xlab)
            if j == 0:
                ax.set_ylabel(ylab)
            else:
                ax.tick_params(labelleft=False)
            panel_letter(ax, "abcdef"[row * 3 + j], dx=-0.12 if j else -0.30)
    axes[1, 0].set_ylim(0.95, 1.001)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.99), handlelength=3, columnspacing=1.5)
    fig.tight_layout(h_pad=1.0, w_pad=0.8)
    save_figure(fig, path)


def query_ablation():
    """Four liftings x three generators, and neighbor-based interpolation without a model, along all query paths."""
    paths, held = [], []
    for seed, A in load_atlases(SEEDS)[1].items():
        run = out_dir(QUERY_CHECKS, "ablation", f"seed_{seed}")
        P, S = ablate_paths(A, run)
        paths.append(S.assign(seed=seed)); held.append(ablate_heldout(A, run).assign(seed=seed))
        if seed == MAIN_SEED:
            draw_ablation(P, os.path.join(out_dir(QUERY_CHECKS, "ablation"), "Fig_query_ablation.png"))
    S, H, out = pd.concat(paths, ignore_index=True), pd.concat(held, ignore_index=True), out_dir(QUERY_CHECKS, "ablation")
    S.to_csv(os.path.join(out, "path_summary_all_seeds.csv"), index=False)
    H.to_csv(os.path.join(out, "heldout_median_r_all_seeds.csv"), index=False)
    print("\nPaths between centers: family switch (alpha after the largest drop of r with the start bridge), all 13 variants\n",
          S[S.kind == "between"].groupby(["seed", "path"]).largest_drop_alpha.agg(["min", "max"]).to_string())
    e = S[(S.kind == "outward") & (S.lifting == "inverse") & (S.generator == "tcfm")]
    print("\nOutward paths, inverted projection and TCFM only: r with the origin bridge at alpha = 1.25\n",
          e.pivot_table(index="path", columns="seed", values="r_to_start_at_end").round(3).to_string())
    print("\nHeld-out median r\n", H.pivot_table(index=["seed", "lifting", "generator"], columns="bridge", values="r_median").round(3).to_string())


# ============================================================
# EXPERIMENT 3. QUERY PATHS BETWEEN BRIDGE CENTERS (Section 4.3)
# ============================================================
EXP3 = "3_query_paths_between_centers"
FIG5_PATH, FIG5_ALPHA = ("B4", "B5"), 0.45                         # example query of Fig. 5


# ---------------- 3.1 Paths 1-3 (Figs. 5 and 9 to 12) ----------------
def figure_5(A, out):
    """The three linked ISLA panels at one query: map, spectrum, and the bridges that contribute to it."""
    a, b = (BRIDGE_NAMES.index(x) for x in FIG5_PATH)
    q = A.query(A.c2[a] + FIG5_ALPHA * (A.c2[b] - A.c2[a]))
    w = displayed_weights(q["center_w"])[0]
    share = lambda idx: np.array([(A.ntr[idx] == x).mean() for x in BRIDGE_NAMES])
    print(f"\nFig. 5 query {q['xy'][0].round(4)}: nearest center {BRIDGE_NAMES[w.argmax()]}, family {q['family'][0]}, r with B4 / B5 {q['r_refs'][0][3]:.3f} / {q['r_refs'][0][4]:.3f}")
    pd.DataFrame(dict(bridge=BRIDGE_NAMES, displayed=w, lifting=share(q["lift_idx"][0]), anchoring=share(q["anchor_idx"][0]), r_with_reference=q["r_refs"][0])).to_csv(
        os.path.join(out, "fig5_query.csv"), index=False)
    fig = plt.figure(figsize=(6.9, 4.3))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.15], height_ratios=[1.35, 1], hspace=0.5, wspace=0.42)
    ax = fig.add_subplot(gs[:, 0])
    background(ax, A, *map_limits(np.vstack([A.Ytr, A.Yte]), right=0.10), contour=True)
    draw_windows(ax, A, 9); center_labels(ax, A, dict(B1=(-30, 22), B2=(30, -14), B3=(-28, -14), B4=(0, 24), B5=(-20, 32), B6=(-28, -10)))
    ax.scatter(*A.Ytr[q["lift_idx"][0]].T, s=20, facecolors="none", edgecolors="k", lw=0.7, zorder=7)
    ax.scatter(*q["xy"][0], s=34, color="k", zorder=9); panel_letter(ax, "a", dx=-0.24)
    ax = fig.add_subplot(gs[0, 1])
    ax.plot(COMMON_FREQ, A.refs[a], color=COLORS["B4"], lw=1.4, label="Measured reference, Bridge 4 (nearest center)")
    ax.plot(COMMON_FREQ, A.refs[b], color=COLORS["B5"], lw=1.4, label="Measured reference, Bridge 5 (nearest windows)")
    ax.plot(COMMON_FREQ, q["X"][0], color="k", lw=1.3, ls=DASH, label="Reconstruction at the query")
    spectrum_axes(ax); ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0)); panel_letter(ax, "b", dx=-0.17)
    ax = fig.add_subplot(gs[1, 1])
    draw_contributions(ax, w, share(q["lift_idx"][0]), share(q["anchor_idx"][0]))
    ax.tick_params(axis="y", length=0, labelsize=8); panel_letter(ax, "c", dx=-0.17)
    fig.legend(handles=map_keys("Query") + [Line2D([], [], marker="o", ls="", mfc="none", mec="k", ms=5, label="Lifting neighbor")],
               loc="upper center", ncol=6, bbox_to_anchor=(0.5, 0.02), columnspacing=1)
    save_figure(fig, os.path.join(out, "Fig5_ISLA_view.png"))


def figure_9(A, T, xy, path):
    label_at = {"Path 1": ((2, 3), (22, -6)), "Path 2": ((1, 2), (0, 10)), "Path 3": ((2, 3), (-20, 8))}         # between which points, offset
    fig, ax = plt.subplots(figsize=(5.1, 3.8))
    background(ax, A, *map_limits(np.vstack([A.Ytr, A.Yte, xy]), 0.06, 0.07, 0.10, 0.07)); draw_windows(ax, A)
    for p in T.path.unique():
        Q, ((i, j), off) = xy[(T.path == p).to_numpy()], label_at[p.split(":")[0]]
        ax.plot(*Q[[0, -1]].T, "k-", lw=0.9, zorder=5)
        ax.annotate(p.split(":")[0], (Q[i] + Q[j]) / 2, xytext=off, **PATH_LABEL)
        ax.scatter(*Q[1:-1].T, s=22, color="k", zorder=7)
    center_labels(ax, A, dict(B1=(-30, 22), B2=(30, -14), B3=(-28, -14), B4=(4, 22), B5=(-6, -34), B6=(24, -14)))
    ax.legend(handles=map_keys("Query point"), loc="center left", bbox_to_anchor=(1.01, 0.5))
    save_figure(fig, path)


def figures_10_to_12(A, q, T, out):
    """Reconstructions at alpha = 0.25, 0.50 and 0.75 of each path with the references of both end bridges."""
    for i, (a, b) in enumerate(INTERPOLATION_PAIRS):
        X = q["X"][T.path.str.startswith(f"Path {i + 1}:").to_numpy()]
        fig = plt.figure(figsize=(6.5, 4.6))
        gs = fig.add_gridspec(2, 4, hspace=0.42, wspace=0.75)
        for k, g in enumerate((gs[0, :2], gs[0, 2:], gs[1, 1:3])):
            ax = fig.add_subplot(g)
            for x in (a, b):
                ax.plot(COMMON_FREQ, A.refs[BRIDGE_NAMES.index(x)], color=COLORS[x], lw=1.4)
            ax.plot(COMMON_FREQ, X[k + 1], color="k", lw=1.3, ls=DASH)
            spectrum_axes(ax); ax.set_title(f"α = {(k + 1) * 0.25:.2f}"); panel_letter(ax, "abc"[k], dx=-0.17)
        fig.legend(handles=[Line2D([], [], color=COLORS[a], lw=1.6, label=f"Measured reference, {DISPLAY[a]} (start)"),
                            Line2D([], [], color=COLORS[b], lw=1.6, label=f"Measured reference, {DISPLAY[b]} (end)"),
                            Line2D([], [], color="k", lw=1.5, ls=DASH, label="Reconstruction at the query")],
                   loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.95), columnspacing=1.4)
        save_figure(fig, os.path.join(out, f"Fig{10 + i}_path{i + 1}.png"))


def query_paths_between_centers():
    """Paths 1 (Bridge 1 to 4), 2 (Bridge 4 to 5) and 3 (Bridge 5 to 6): reconstructed spectra, returned families, mean
    consecutive correlation, and a check whether any interior point resembles both end bridges."""
    A, out = load_atlases([MAIN_SEED])[1][MAIN_SEED], out_dir(EXP3)
    T = path_points(A).query("kind == 'between'").reset_index(drop=True)
    q = A.query(T[["x", "y"]].to_numpy(np.float32))
    R, high = query_table(A, q, T), COMMON_FREQ > 12
    R["offset_above_12Hz_vs_B5_reference"] = (q["X"] - A.refs[4])[:, high].mean(1)
    R["offset_above_12Hz_vs_B5_training_median"] = (q["X"] - A.data["B5"].train_ref_curve)[:, high].mean(1)
    R.to_csv(os.path.join(out, "query_points.csv"), index=False)
    cons = mean_consecutive_r(q["X"], T.path)
    cons.to_csv(os.path.join(out, "mean_consecutive_r.csv"))
    print("\nQuery points\n", R.round(3).drop(columns=[c for c in R if c.startswith("offset")]).to_string(index=False), "\n\n", cons.round(4).to_string())

    inner = path_points(A, step=DENSE_ALPHA_STEP).query("kind == 'between' and 0 < alpha < 1")
    r = A.query(inner[["x", "y"]].to_numpy(np.float32))["r_refs"]
    low = np.array([min(r[i, BRIDGE_NAMES.index(a)], r[i, BRIDGE_NAMES.index(b)]) for i, (a, b) in enumerate(zip(inner.start, inner.end))])
    both = pd.DataFrame([dict(interior_points=len(inner), points_with_r_above_09_for_both_ends=int((low > 0.9).sum()), largest_r_with_the_less_similar_end=low.max())])
    both.to_csv(os.path.join(out, "resemblance_to_both_ends.csv"), index=False)
    print("\nInterior points that resemble both end bridges\n", both.round(3).to_string(index=False))

    figure_5(A, out)
    figure_9(A, T, q["xy"], os.path.join(out, "Fig9_query_paths_between_centers.png"))
    figures_10_to_12(A, q, T, out)


# ---------------- 3.3 Full pathway and neighbor-based interpolation at the query points ----------------
def mapping_agreement_at_query_points():
    """The eight mappings from the 2D map at the 39 query points of the paper (15 between centers, 24 outward)."""
    out, rows = out_dir(QUERY_CHECKS, "mapping_agreement"), []
    for seed, A in load_atlases(SEEDS)[1].items():
        T = path_points(A)
        raw, _ = map_from_2d(A, T[["x", "y"]].to_numpy(np.float32))
        X = {m: np.clip(raw[m], 0, 1) for m in FROM_2D}
        for m in FROM_2D:
            T[f"family_{m}"], T[f"r_vs_full_{m}"] = A.family(X[m])[1], row_corr(X[m], X["full"])
        T.to_csv(os.path.join(out, f"query_points_seed_{seed}.csv"), index=False)
        rows.append(dict(seed=seed, points=len(T), median_r_full_vs_knn=T.r_vs_full_knn2d.median(), min_r_full_vs_knn=T.r_vs_full_knn2d.min(),
                         same_family=int((T.family_full == T.family_knn2d).sum()),
                         same_family_B123_merged=int((merge_b123(T.family_full) == merge_b123(T.family_knn2d)).sum())))
    S = pd.DataFrame(rows)
    S.to_csv(os.path.join(out, "summary.csv"), index=False)
    print("Full pathway vs neighbor-based interpolation of the training spectra\n", S.round(3).to_string(index=False))


# ---------------- 3.4 Stability of the query outcomes between training runs ----------------
def draw_maps_by_seed(AT, Q, path):
    """The three maps, seeds 43 and 44 rotated, reflected and scaled onto seed 42; path points colored by returned family."""
    ref = AT[MAIN_SEED].Ytr
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.75), layout="constrained", sharex=True, sharey=True)
    for ax, (s, A) in zip(axes, AT.items()):
        X, R0 = A.Ytr - A.Ytr.mean(0), ref - ref.mean(0)
        U, sv, Vt = np.linalg.svd(X.T @ R0)
        fit = lambda p: (p - A.Ytr.mean(0)) @ (U @ Vt) * sv.sum() / (X ** 2).sum() + ref.mean(0)
        Y, C, m = fit(A.Ytr), fit(A.c2), (Q[s]["table"].kind == "between").to_numpy()
        for b in BRIDGE_NAMES:
            ax.scatter(*Y[A.ntr == b].T, s=3, color=COLORS[b], alpha=0.25, linewidths=0, zorder=1)
        ax.scatter(*fit(Q[s]["xy"][m]).T, s=11, c=[COLORS[f] for f in Q[s]["family"][m]], edgecolors="black", linewidths=0.35, zorder=3)
        for k in range(3):
            ax.scatter(*C[k], s=28, facecolors="white", edgecolors=COLORS[BRIDGE_NAMES[k]], linewidths=1.0, zorder=4)
        ax.text(C[:3, 0].mean() - 0.012, C[:3, 1].mean(), "1–3", fontsize=8, fontweight="bold", ha="right", va="center", zorder=5)
        for k in (3, 4, 5):
            ax.text(*C[k], str(k + 1), fontsize=8, fontweight="bold", ha="center", va="center", zorder=5,
                    bbox=dict(boxstyle="circle,pad=0.18", fc="white", ec=COLORS[BRIDGE_NAMES[k]], lw=1.0))
        ax.set_title(f"Seed {s}"); ax.set_xticks([]); ax.set_yticks([])
    h = [Line2D([], [], marker="o", ls="", color=COLORS[b], mec="black", mew=0.35, ms=4.5, label=DISPLAY[b]) for b in BRIDGE_NAMES]
    fig.legend(handles=h, loc="outside lower center", ncol=6, columnspacing=1.0, handletextpad=0.2, title="Family returned at the query point", title_fontsize=8)
    save_figure(fig, path)


def query_stability():
    """Family returned at the densely sampled path points by the three atlases (seeds 42, 43 and 44)."""
    AT, out, pairs, Q = load_atlases(SEEDS)[1], out_dir(QUERY_CHECKS, "seed_stability"), list(combinations(SEEDS, 2)), {}
    for s, A in AT.items():
        T = path_points(A, step=DENSE_ALPHA_STEP)
        q = A.query(T[["x", "y"]].to_numpy(np.float32))
        Q[s] = dict(q, table=T.assign(family=q["family"], group=merge_b123(q["family"])))
    base = Q[MAIN_SEED]["table"][["kind", "path", "alpha"]].copy()
    for s in SEEDS:
        base[f"family_{s}"] = Q[s]["table"].family
    base["same_family"] = [len({Q[s]["table"].group[i] for s in SEEDS}) == 1 for i in range(len(base))]
    base["min_r_between_seeds"] = np.min([row_corr(Q[a]["X"], Q[c]["X"]) for a, c in pairs], axis=0)
    base.to_csv(os.path.join(out, "query_outcomes.csv"), index=False)
    share = base.groupby("kind").same_family.mean()
    share.to_csv(os.path.join(out, "query_agreement.csv"))
    print("Share of path points with the same family for all seeds (Bridges 1-3 merged)\n", share.round(3).to_string())

    def to_segment(p, a, b):
        t = np.clip(np.dot(p - a, b - a) / np.dot(b - a, b - a), 0, 1)
        return np.linalg.norm(p - (a + t * (b - a)))
    rows = []
    for s, A in AT.items():
        for path, t in Q[s]["table"].groupby("path", sort=False):
            X, r = Q[s]["X"][t.index], dict(seed=s, path=path, families="-".join(dict.fromkeys(t.group)))
            if t.kind.iloc[0] == "between":
                i, j = BRIDGE_NAMES.index(t.start.iloc[0]), BRIDGE_NAMES.index(t.end.iloc[0])
                five = np.isin(t.alpha.round(3), [0, 0.25, 0.5, 0.75, 1.0])
                r.update(switch_alpha=float(t.alpha.iloc[1 + int(np.argmin(np.diff(row_corr_ref(X, A.refs[i]))))]),
                         mean_consecutive_r_5_points=float(row_corr(X[five][:-1], X[five][1:]).mean()),
                         distance_B4_to_path_Lref=np.nan if 3 in (i, j) else to_segment(A.c2[3], A.c2[i], A.c2[j]) / A.L_ref)
            rows.append(r)
    S = pd.DataFrame(rows)
    S.to_csv(os.path.join(out, "query_paths_by_seed.csv"), index=False)
    print("\nPaths by seed\n", S.round(3).to_string(index=False))
    draw_maps_by_seed(AT, Q, os.path.join(out, "maps_by_seed.png"))


# ---------------- 3.5 Bridges that contribute to a query: displayed proximity, lifting and anchoring neighbors ----------------
SOURCES = [("displayed", "Displayed center\nweights"), ("lifting", "Lifting neighbors\n(18, 2D map)"), ("anchoring", "Anchoring neighbors\n(16, 6D latent)")]


def composition(A, xy, info):
    q = A.query(xy)
    shares = lambda idx: np.stack([(A.ntr[idx] == b).mean(1) for b in BRIDGE_NAMES], 1)
    T = info.assign(seed=A.seed, family=q["family"])
    for name, W in (("displayed", displayed_weights(q["center_w"])), ("lifting", shares(q["lift_idx"])), ("anchoring", shares(q["anchor_idx"]))):
        T[f"{name}_bridge"] = np.array(BRIDGE_NAMES)[W.argmax(1)]
        for j, b in enumerate(BRIDGE_NAMES):
            T[f"{name}_{b}"] = W[:, j]
    return T


def draw_composition(T, path):
    hatch = {"B1": "", "B2": "//", "B3": "..", "B4": "", "B5": "\\\\", "B6": "xx"}
    fig, axes = plt.subplots(4, 3, figsize=(7.2, 5.4), layout="constrained", sharex=True, gridspec_kw=dict(height_ratios=[0.28, 1, 1, 1]))
    for j, p in enumerate(["Path 1: B1-B4", "Path 2: B4-B5", "Path 3: B5-B6"]):
        q = T[(T.path == p) & (T.seed == MAIN_SEED)].sort_values("alpha")
        bar = lambda ax, b, **k: ax.bar(width=0.045, color=COLORS[b], hatch=hatch[b], edgecolor="white", lw=0.3, **k)
        for a, f in zip(q.alpha, q.family):
            bar(axes[0, j], f, x=a, height=1)
        axes[0, j].set_ylim(0, 1); axes[0, j].set_yticks([]); axes[0, j].set_title(p.replace(": ", " (").replace("-", " → ") + ")")
        for i, (name, label) in enumerate(SOURCES, start=1):
            bottom = np.zeros(len(q))
            for b in BRIDGE_NAMES:
                bar(axes[i, j], b, x=q.alpha, height=q[f"{name}_{b}"], bottom=bottom)
                bottom += q[f"{name}_{b}"].to_numpy()
            axes[i, j].set_ylim(0, 1); axes[i, j].set_yticks([0, 0.5, 1])
            if j == 0:
                axes[i, j].set_ylabel(label)
            else:
                axes[i, j].set_yticklabels([])
        axes[-1, j].set_xlabel("α along path")
    axes[0, 0].set_ylabel("Family", rotation=0, ha="right", va="center")
    fig.legend([Patch(facecolor=COLORS[b], hatch=hatch[b], edgecolor="white") for b in BRIDGE_NAMES], list(DISPLAY.values()), loc="outside lower center", ncol=6)
    save_figure(fig, path)


def neighborhood_composition():
    """Which bridge does the reconstructed spectrum follow: the displayed region, the lifting or the anchoring neighbors?"""
    out, parts = out_dir(QUERY_CHECKS, "neighborhood_composition"), []
    for A in load_atlases(SEEDS)[1].values():
        T = path_points(A, step=DENSE_ALPHA_STEP)
        parts.append(composition(A, T[["x", "y"]].to_numpy(np.float32), T[["path", "alpha"]].assign(points="query paths")))
        parts.append(composition(A, A.Yte, pd.DataFrame(dict(points="held-out windows", path=A.nte, alpha=np.nan))))
    T = pd.concat(parts, ignore_index=True)
    T.to_csv(os.path.join(out, "composition.csv"), index=False)
    rows = []
    for where, d in T.groupby("points"):
        f = merge_b123(d.family)
        rows.append(dict(points=where, n=len(d), **{f"family_equals_{s}": float((f == merge_b123(d[f"{s}_bridge"])).mean()) for s in ("displayed", "lifting", "anchoring")}))
    S = pd.DataFrame(rows)
    S.to_csv(os.path.join(out, "agreement.csv"), index=False)
    print("Share of points at which the reconstructed family equals each source (Bridges 1-3 merged)\n", S.round(4).to_string(index=False))
    p = T[T.points == "query paths"]
    x = p[merge_b123(p.family) != merge_b123(p.displayed_bridge)]
    print("\nPath points where the displayed region and the family differ\n",
          x[["seed", "path", "alpha", "displayed_bridge", "lifting_bridge", "anchoring_bridge", "family"]].to_string(index=False))
    draw_composition(T, os.path.join(out, "composition_along_paths.png"))


def experiment_3_query_paths():
    run_part("3.1  Query paths between bridge centers (Figs. 5 and 9 to 12)", query_paths_between_centers)
    if RUN_SUPPORTING_ANALYSES:
        run_part("3.2  Ablation of lifting and generation along the query paths", query_ablation)
        run_part("3.3  Full pathway and neighbor-based interpolation at the query points", mapping_agreement_at_query_points)
        run_part("3.4  Stability of the query outcomes between training runs", query_stability)
        run_part("3.5  Bridges that contribute to a query", neighborhood_composition)


# ============================================================
# INTERACTIVE ISLA MAP
# ============================================================
DRAG_THROTTLE_SEC = 0.05             # at most 20 updates per second while dragging
ZOOM_BASE = 1.2


def open_live_windows():
    """Switches matplotlib from saving files to live windows (Qt first, then Tk), also in Spyder and Jupyter."""
    try:
        from IPython import get_ipython
        ipython = get_ipython()
    except Exception:
        ipython = None
    for gui, backend in (("qt", "QtAgg"), ("tk", "TkAgg")):
        try:
            if ipython is not None:
                ipython.run_line_magic("matplotlib", gui)
            else:
                plt.switch_backend(backend)
            if gui in plt.get_backend().lower():
                return True
        except Exception:
            continue
    return False


def interactive_map(show_paths=None):
    """The three linked panels of ISLA in a live window: click or drag on the map to query, scroll to zoom.
    show_paths = "between" or "outward" also draws the query paths of the paper."""
    A, live = load_atlases([MAIN_SEED])[1][MAIN_SEED], open_live_windows()
    plt.rcParams.update({"font.size": 12, "axes.titlesize": 12, "axes.labelsize": 14, "legend.fontsize": 11, "xtick.labelsize": 12, "ytick.labelsize": 12})
    fig = plt.figure(figsize=(15, 8.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.1, 1.2], height_ratios=[1.0, 0.5], left=0.07, right=0.985, bottom=0.2, top=0.9, hspace=0.36, wspace=0.26)
    ax_map, ax_spectrum, ax_share = fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])

    T = path_points(A)
    T = T[T.kind == show_paths]
    corners = np.vstack([A.Ytr, A.Yte, T[["x", "y"]].to_numpy(np.float32)])
    background(ax_map, A, *map_limits(corners, 0.15, 0.15, 0.15, 0.15), contour=True)
    draw_windows(ax_map, A, 28, 130)
    center_labels(ax_map, A, dict(B1=(-45, 40), B2=(48, -30), B3=(-50, -30), B4=(6, 42), B5=(-46, 40), B6=(44, -26)), fontsize=12)
    for _, t in T.groupby("path"):
        ax_map.plot(t.x, t.y, "-o", color="k", lw=1.0, ms=5, zorder=7)
    ax_map.set_title("Click or drag to query, scroll to zoom")
    neighbors, = ax_map.plot([], [], "o", mfc="none", mec="k", mew=1.0, ms=9, zorder=8)
    point, = ax_map.plot([], [], "o", color="k", ms=10, mec="w", zorder=9)
    fig.legend(handles=map_keys("Query") + [Line2D([], [], marker="o", ls="", mfc="none", mec="k", ms=7, label="Lifting neighbor")], loc="lower center", ncol=6)
    shares = lambda idx: np.array([(A.ntr[idx] == b).mean() for b in BRIDGE_NAMES])

    def update(x, y):
        q = A.query([x, y])
        X, w = q["X"][0], displayed_weights(q["center_w"])[0]
        c, h = int(np.argmin(np.linalg.norm(A.c2 - [x, y], axis=1))), int(np.argmin(np.linalg.norm(A.Yte - [x, y], axis=1)))
        held = A.ds["test_curves"][h]
        point.set_data([x], [y])
        neighbors.set_data(*A.Ytr[q["lift_idx"][0]].T)
        ax_spectrum.clear()
        ax_spectrum.plot(COMMON_FREQ, held, color=".6", lw=1.6, label=f"Nearest held-out window ({DISPLAY[A.nte[h]]}), r = {pearson_corr(held, X):.3f}")
        ax_spectrum.plot(COMMON_FREQ, A.refs[c], color=COLORS[BRIDGE_NAMES[c]], lw=2.0, label=f"Reference of the nearest center ({DISPLAY[BRIDGE_NAMES[c]]}), r = {pearson_corr(A.refs[c], X):.3f}")
        ax_spectrum.plot(COMMON_FREQ, X, color="k", lw=1.8, ls=DASH, label=f"Reconstruction at the query, family {DISPLAY[q['family'][0]]}")
        spectrum_axes(ax_spectrum)
        ax_spectrum.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), handlelength=3)
        ax_share.clear()
        draw_contributions(ax_share, w, shares(q["lift_idx"][0]), shares(q["anchor_idx"][0]), fontsize=12)
        fig.canvas.draw_idle()

    state = dict(drag=False, last=0.0)

    def query_at(event):
        if event.inaxes is ax_map and event.xdata is not None and time.time() - state["last"] >= DRAG_THROTTLE_SEC:
            state["last"] = time.time()
            update(float(event.xdata), float(event.ydata))

    def on_press(event):
        if event.button == 1 and event.inaxes is ax_map:
            state["drag"] = True
            query_at(event)

    def on_motion(event):
        if state["drag"]:
            query_at(event)

    def on_release(event):
        state["drag"] = False

    def on_scroll(event):
        if event.inaxes is ax_map:
            s = 1 / ZOOM_BASE if event.button == "up" else ZOOM_BASE
            (x0, x1), (y0, y1) = ax_map.get_xlim(), ax_map.get_ylim()
            ax_map.set_xlim(event.xdata - (event.xdata - x0) * s, event.xdata + (x1 - event.xdata) * s)
            ax_map.set_ylim(event.ydata - (event.ydata - y0) * s, event.ydata + (y1 - event.ydata) * s)
            fig.canvas.draw_idle()

    for name, function in (("button_press_event", on_press), ("motion_notify_event", on_motion), ("button_release_event", on_release), ("scroll_event", on_scroll)):
        fig.canvas.mpl_connect(name, function)
    a, b = (A.centers2d[x] for x in ("B4", "B5"))
    update(*(a + 0.45 * (b - a)))                                             # starts at the query of Fig. 5
    preview = os.path.join(out_dir(), "ISLA_interactive_view.png")
    fig.savefig(preview, dpi=150)
    print("\nInteractive ISLA map. Preview saved:", preview)
    if live:
        print("Click or drag on the map to query, scroll to zoom. Close the window to finish.")
        plt.show()
    else:
        print("No Qt or Tk window is available here, so only the preview was saved.")
        plt.close(fig)
    return fig


# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    run_script("experiment 3", [experiment_3_query_paths])
    if RUN_INTERACTIVE_MAP:
        interactive_map("between")
