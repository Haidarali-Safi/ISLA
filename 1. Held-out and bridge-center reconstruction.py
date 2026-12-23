"""
ISLA Experiment 1: held-out and bridge-center reconstruction (Section 4.1)
==========================================================================
Raw 18-channel records -> window spectra -> time-blocked split -> VAE, PCA and TCFM -> reconstruction of the
held-out windows and of the bridge centers.

  1.1  Tables 2 and 6, Figs. 6 and 7; quality filter with training-only reference, all-window reference, and no filter
  1.2  comparison with simpler mappings and without single components
  1.3  95% intervals of the held-out medians over time blocks and seeds
  1.4  log-spectral and Wasserstein distance, frequency and level errors of the main peaks
  1.5  independent ambient and walking recordings of Bridges 1-3
Then the interactive ISLA map opens in a window.

How to run     Open the script in Spyder and press F5, or run it with python. A GPU is only needed for training.
Data           FOLDER below holds B1.csv to B6.csv (time and 18 channels).
               RETEST_FOLDER holds the ambient and walking recordings of Bridges 1-3.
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
from dataclasses import dataclass

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # figures are drawn off screen and saved; the interactive map opens its own window at the end
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.gridspec import GridSpec
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.ticker import AutoMinorLocator, MultipleLocator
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
FILTER_MODES = ["train_only", "all_windows", "none"]       # filter reference from training windows only (used throughout), from all windows, no filter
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


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a).ravel() - np.asarray(b).ravel()) ** 2)))


def row_corr_ref(A, ref):
    """Pearson r of every row of A with one reference curve."""
    a = A - A.mean(1, keepdims=True)
    r = ref - ref.mean()
    return (a @ r) / (np.linalg.norm(a, axis=1) * np.linalg.norm(r) + 1e-12)


def softmax_weights(point, centers, tau=0.70):
    point = np.asarray(point)[None, :]
    centers = np.asarray(centers)
    d2 = np.sum((centers - point) ** 2, axis=1)
    logits = -d2 / max(tau ** 2, 1e-8)
    logits = logits - np.max(logits)
    w = np.exp(logits)
    w = w / np.sum(w)
    return w


# ---------------- the same spectrum from FFTs of all segments at once ----------------
# Gives the same curves faster; used where many settings are compared and no model is trained.
def csd_eigen(x, fs, starts, nperseg):
    """Eigenvalues (= singular values, ascending) of the CSD matrix averaged over Hann segments x[s:s+nperseg]."""
    f = np.fft.rfftfreq(nperseg, 1 / fs)
    band = (f >= FMIN) & (f <= FMAX)
    w = np.hanning(nperseg + 1)[:-1]                       # periodic Hann, as scipy.signal.csd
    S = np.stack([x[s:s + nperseg] for s in starts])
    S = (S - S.mean(1, keepdims=True)) * w[None, :, None]
    X = np.fft.rfft(S, axis=1)[:, band, :]
    return f[band], np.linalg.eigvalsh(np.einsum("sfi,sfj->fij", X.conj(), X) / len(starts))


def normalized_curve(f, sv1):
    y = 10 * np.log10(np.maximum(sv1, 1e-30) / sv1.max())
    y = gaussian_filter1d(np.interp(COMMON_FREQ, f, np.clip(y, DB_FLOOR, 0)), SV1_SMOOTH_SIGMA)
    return np.clip((y - DB_FLOOR) / -DB_FLOOR, 0, 1).astype(np.float32)


def fast_window_records(x, fs, segment_s=None):
    """All 20/30/40 s windows of a record. segment_s = None: the rule of the paper (at most 4096 samples);
    otherwise the CSD segment duration in seconds. Returns the spectra and a table of the windows."""
    curves, rows = [], []
    for ws in WINDOW_SECONDS_LIST:
        L = int(round(ws * fs))
        step = max(1, int(round(L * (1 - WINDOW_OVERLAP))))
        nper = 2 ** int(np.floor(np.log2(min(L, MAX_NPERSEG)))) if segment_s is None else int(round(segment_s * fs))
        for s in window_starts(len(x), L, step):
            w = x[s:s + L]
            w = w - w.mean(0)
            f, ev = csd_eigen(w, fs, list(range(0, L - nper + 1, nper // 2)), nper)
            curves.append(normalized_curve(f, ev[:, -1]))
            rows.append(dict(scale_s=ws, start_s=s / fs, end_s=(s + L) / fs, nseg=1 + (L - nper) // (nper // 2), df=fs / nper,
                             rms=float(np.median(w.std(0))), sv1_share=float(np.mean(ev[:, -1] / ev.sum(1)))))
    m = pd.DataFrame(rows)
    m["center_s"] = 0.5 * (m.start_s + m.end_s)
    return np.array(curves), m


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


def split_summary_table(meta, mode):
    """Windows per bridge and role (Table 2)."""
    rows = []
    for b in BRIDGE_NAMES:
        m = meta[meta["bridge"] == b]
        tr, te = m[m["role"] == "train"], m[m["role"] == "test"]
        cand = m.groupby("scale_s").size()
        rows.append({
            "bridge": b, "mode": mode,
            "fs_Hz": round(float(m["fs"].iloc[0]), 1), "record_s": round(float(m["record_s"].iloc[0]), 1),
            "csd_segments_20_30_40s": "/".join(str(int(m.loc[m["scale_s"] == s, "n_csd_segments"].iloc[0])) for s in WINDOW_SECONDS_LIST),
            "candidate_windows": len(m),
            "candidate_20_30_40s": "/".join(str(int(cand.get(s, 0))) for s in WINDOW_SECONDS_LIST),
            "filtered_out": int((m["role"] == "filtered_out").sum()),
            "purged": int((m["role"] == "purged").sum()),
            "not_sampled": int((m["role"] == "not_sampled").sum()),
            "n_train": len(tr), "n_test": len(te),
            "n_test_flagged": int(te["test_flagged"].sum()),
            "train_span_s": f"{tr['start_s'].min():.0f}-{tr['end_s'].max():.0f}",
            "test_span_s": f"{te['start_s'].min():.0f}-{te['end_s'].max():.0f}",
        })
    return pd.DataFrame(rows)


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


# ============================================================
# 7. EVALUATION AND MAP ELEMENTS SHARED BY THE EXPERIMENTS
# ============================================================
def evaluate_heldout(A, ds=None, Z=None):
    """Held-out windows reconstructed from their own 6D latent (encoder -> TCFM -> inverse PCA, no lifting or anchoring),
    with the peak error and four references: VAE decoder, coefficient anchor, bridge median and PCA projection."""
    ds, Z = ds or A.ds, A.Zte if Z is None else Z
    dec = np.clip(decode_curves(A.vae, Z), 0, 1)
    proj = np.clip(A.pca.inverse_transform(A.pca.transform(ds["test_curves"])), 0, 1)
    raw = A.pca.inverse_transform(A.tcfm(Z))
    rec = np.clip(raw, 0, 1).astype(np.float32)
    anchor = np.clip(A.pca.inverse_transform(A.anchor(Z)[0]), 0, 1)
    med = {b: np.median(ds["train_curves"][ds["train_names"] == b], axis=0) for b in BRIDGE_NAMES}
    rows = []
    for i, (y, b) in enumerate(zip(ds["test_curves"], ds["test_names"])):
        rows.append({"bridge": str(b), "test_window_index": i, "window_id": int(ds["test_window_ids"][i]),
                     "test_flagged": bool(ds["test_flagged"][i]), "Pearson_r": pearson_corr(y, rec[i]), "RMSE": rmse(y, rec[i]),
                     "peak_error_Hz": abs(peak_frequency(raw[i], COMMON_FREQ) - peak_frequency(y, COMMON_FREQ)), "r_VAE_decoder": pearson_corr(y, dec[i]),
                     "r_coefficient_anchor": pearson_corr(y, anchor[i]), "r_bridge_median": pearson_corr(y, med[b]),
                     "r_PCA_projection": pearson_corr(y, proj[i])})
    return pd.DataFrame(rows), rec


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
EXP1 = "1_reconstruction"
CENTER_BANDS_HZ = [(0.5, 8.0), (8.0, 15.0), (15.0, 22.0), (22.0, 30.0)]


# ---------------- 1.1 Held-out windows and bridge centers (Tables 2 and 6, Figs. 6 and 7) ----------------
def summarize_heldout(metrics):
    """Medians per bridge for all held-out windows and for the windows above the training-derived filter threshold."""
    out = []
    for subset, mm in (("all test windows", metrics), ("unflagged test windows", metrics[~metrics["test_flagged"]])):
        for b in BRIDGE_NAMES:
            m = mm[mm["bridge"] == b]
            if len(m) == 0:
                continue
            r = m["Pearson_r"]
            out.append({
                "test_set": subset, "bridge": b, "n": len(m),
                "TCFM_r_median": r.median(), "TCFM_r_q25": r.quantile(0.25), "TCFM_r_q75": r.quantile(0.75),
                "TCFM_r_min": r.min(), "TCFM_RMSE_median": m["RMSE"].median(),
                "peak_error_median_Hz": m["peak_error_Hz"].median(), "peak_error_max_Hz": m["peak_error_Hz"].max(),
                "VAE_decoder_r_median": m["r_VAE_decoder"].median(),
                "coefficient_anchor_r_median": m["r_coefficient_anchor"].median(),
                "bridge_median_r_median": m["r_bridge_median"].median(),
                "PCA_projection_r_median": m["r_PCA_projection"].median(),
            })
    return pd.DataFrame(out)


def evaluate_centers(A):
    """Reconstruction at the bridge centers against the bridge reference spectrum (median of the held-out windows):
    from the 6D center without lifting or anchoring (Fig. 7), and queried through the 2D map."""
    rec = np.clip(A.pca.inverse_transform(A.tcfm(A.cf)), 0, 1)
    q = A.query(A.c2)["X"]
    rows, bands = [], []
    for j, b in enumerate(BRIDGE_NAMES):
        d = A.data[b]
        keep = ~d.test_flagged if np.any(~d.test_flagged) else np.ones(len(d.test_curves), bool)
        rows.append({"bridge": b, "center_r_vs_all_test_windows": pearson_corr(d.test_ref_curve, rec[j]),
                     "center_r_vs_unflagged_test_windows": pearson_corr(np.median(d.test_curves[keep], axis=0), rec[j]),
                     "center_lifted_anchored_r": pearson_corr(d.test_ref_curve, q[j])})
        for lo, hi in CENTER_BANDS_HZ:
            m = (COMMON_FREQ >= lo) & (COMMON_FREQ <= hi)
            bands.append({"bridge": b, "band_Hz": f"{lo:g}-{hi:g}",
                          "center_minus_train_median": float(np.mean(rec[j][m] - d.train_ref_curve[m])),
                          "center_minus_test_reference": float(np.mean(rec[j][m] - d.test_ref_curve[m])),
                          "train_median_minus_test_reference": float(np.mean(d.train_ref_curve[m] - d.test_ref_curve[m]))})
    return pd.DataFrame(rows), pd.DataFrame(bands), rec


def filter_diagnostics(curves, meta, folder):
    """Are the windows removed by the quality filter corrupted, or valid but atypical?"""
    ref_rows, char_rows = [], []
    for b in BRIDGE_NAMES:
        m = meta[meta["bridge"] == b]
        block = m[m["role"].isin(["train", "filtered_out", "not_sampled"])]          # purged training block
        removed = block["role"] == "filtered_out"
        ref_all, ref_tr = np.median(curves[m.index], axis=0), np.median(curves[block.index], axis=0)
        rem_all, rem_tr = block["allref_removed"].to_numpy(), removed.to_numpy()
        union = np.sum(rem_all | rem_tr)
        test = m[m["role"] == "test"]
        ref_rows.append({"bridge": b, "r_allwindow_ref_vs_training_ref": pearson_corr(ref_all, ref_tr),
                         "training_block_windows": len(block), "removed_training_only_filter": int(rem_tr.sum()),
                         "removed_allwindow_filter_same_windows": int(rem_all.sum()),
                         "jaccard_removed_sets": float(np.sum(rem_all & rem_tr) / union) if union else 1.0,
                         "test_windows": len(test), "test_flagged_by_training_threshold": int(test["test_flagged"].sum())})
        for label, part in (("removed", block[removed]), ("kept", block[~removed])):
            char_rows.append({"bridge": b, "group": label, "n": len(part),
                              "share_20s_windows": float(np.mean(part["scale_s"] == min(WINDOW_SECONDS_LIST))) if len(part) else np.nan,
                              "median_score_vs_training_ref": float(part["trainref_score"].median()),
                              "median_rms": float(part["rms"].median()), "median_crest_factor": float(part["crest_factor"].median()),
                              "median_kurtosis": float(part["kurtosis"].median()),
                              "max_repeated_sample_frac": float(part["repeated_sample_frac"].max()),
                              "nonfinite_samples": int(part["n_nonfinite"].sum()),
                              "median_dominant_peak_hz": float(part["peak_hz"].median())})
    ref, char = pd.DataFrame(ref_rows), pd.DataFrame(char_rows)
    ref.to_csv(os.path.join(folder, "filter_reference_comparison.csv"), index=False)
    char.to_csv(os.path.join(folder, "filter_removed_vs_kept.csv"), index=False)
    print("\nFilter reference from training windows vs from all windows\n", ref.round(4).to_string(index=False))
    print("\nWindows removed by the filter vs windows kept\n", char.round(4).to_string(index=False))


def draw_reconstructions(panels, measured_label, reconstructed_label, path):
    """Figs. 6 and 7: measured spectrum = solid line in the bridge color, reconstruction = black dashed line."""
    H = 7.6 * 3 + 2.4
    measured, recon = dict(ls="-", lw=6.0), dict(ls=(0, (3.0, 1.6)), lw=4.5, color="black")
    fig = plt.figure(figsize=(22.0, H))
    gs = GridSpec(3, 2, figure=fig, left=0.075, right=0.985, bottom=0.055, top=1 - 2.35 / H, hspace=0.42, wspace=0.16)
    for i, (b, y, x, r) in enumerate(panels):
        ax = fig.add_subplot(gs[i // 2, i % 2])
        ax.plot(COMMON_FREQ, y, color=COLORS[b], **measured)
        ax.plot(COMMON_FREQ, x, **recon)
        ax.set_title(f"({chr(97 + i)}) {DISPLAY[b]} | Pearson r = {r:.3f}", fontsize=26, pad=12, loc="center")
        ax.set_xlim(FMIN, FMAX); ax.set_ylim(0, 1.05); ax.set_yticks([0.0, 0.3, 0.6, 0.9])
        ax.xaxis.set_major_locator(MultipleLocator(5.0))
        if i // 2 == 2:
            ax.set_xlabel("f (Hz)", fontsize=32, labelpad=10)
        if i % 2 == 0:
            ax.set_ylabel("Norm. SV (dB)", fontsize=32, labelpad=10)
        for s in ("left", "bottom"):
            ax.spines[s].set_linewidth(3.0)
        ax.xaxis.set_minor_locator(AutoMinorLocator(5)); ax.yaxis.set_minor_locator(AutoMinorLocator(5))
        ax.tick_params(which="major", length=7, width=3.0, pad=6, labelsize=30)
        ax.tick_params(which="minor", length=4, width=3.0)
    fig.legend([tuple(Line2D([], [], color=COLORS[b], **measured) for b in BRIDGE_NAMES), Line2D([], [], **recon)],
               [measured_label, reconstructed_label], loc="upper center", ncol=1, fontsize=28, handlelength=6.5,
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0.0)}, bbox_to_anchor=(0.5, 1.0 - 0.15 / H))
    with plt.rc_context({"savefig.bbox": "standard"}):
        fig.savefig(path, dpi=220)
    plt.close(fig)
    print("Saved:", path)


def heldout_and_center_reconstruction():
    """Held-out windows from their own 6D latents and spectra at the bridge centers, for the training-only quality filter
    (Tables 2 and 6, Figs. 6 and 7) and, for comparison, for the all-window filter and no filter."""
    modes, seeds = (FILTER_MODES, SEEDS) if RUN_SUPPORTING_ANALYSES else (FILTER_MODES[:1], [MAIN_SEED])
    all_t6, all_centers, tables = [], [], []
    for mode in modes:
        folder = out_dir(EXP1, "heldout_and_centers", mode)
        P, atlases = load_atlases(seeds, mode)
        P["roles"].to_csv(os.path.join(folder, "window_index_and_roles.csv"), index=False)
        table2 = split_summary_table(P["roles"], mode)
        table2.to_csv(os.path.join(folder, "table2_split_summary.csv"), index=False)
        tables.append(table2)
        print(f"\n##### quality filter: {mode} #####\n", table2.to_string(index=False))
        if mode == "train_only":
            filter_diagnostics(P["curves"], P["roles"], folder)
        for seed, A in atlases.items():
            run = out_dir(EXP1, "heldout_and_centers", mode, f"seed_{seed}")
            M, rec = evaluate_heldout(A)
            T6 = summarize_heldout(M)
            CE, bands, center_rec = evaluate_centers(A)
            M.to_csv(os.path.join(run, "heldout_window_metrics.csv"), index=False)
            T6.to_csv(os.path.join(run, "table6_heldout_summary.csv"), index=False)
            CE.to_csv(os.path.join(run, "center_reconstruction.csv"), index=False)
            bands.to_csv(os.path.join(run, "center_band_differences.csv"), index=False)
            pd.DataFrame({"explained_variance_ratio": A.pca.explained_variance_ratio_}).to_csv(
                os.path.join(run, "pca_explained_variance.csv"), index=False)
            for label, names, Y in (("train", A.ntr, A.Ytr), ("test", A.nte, A.Yte)):
                pd.DataFrame({"bridge": names, "x": Y[:, 0], "y": Y[:, 1]}).to_csv(os.path.join(run, f"latent_2d_{label}.csv"), index=False)
            print(f"\n{mode}, seed {seed}\n", T6[T6.test_set == "all test windows"][["bridge", "n", "TCFM_r_median", "bridge_median_r_median"]]
                  .to_string(index=False, float_format=lambda x: f"{x:.3f}"))
            for df, lst in ((T6, all_t6), (CE, all_centers)):
                df = df.copy(); df.insert(0, "seed", seed); df.insert(0, "mode", mode); lst.append(df)
            if mode == "train_only" and seed == MAIN_SEED:
                panels = []
                for b in BRIDGE_NAMES:                       # the window whose r is closest to the bridge's median r
                    idx = np.where(A.nte == b)[0]
                    r = M.Pearson_r.to_numpy()[idx]
                    j = idx[int(np.argmin(np.abs(r - np.median(r))))]
                    panels.append((b, A.ds["test_curves"][j], rec[j], M.Pearson_r[j]))
                draw_reconstructions(panels, "Measured: held-out window (color = bridge)", "Reconstructed: TCFM from the window's 6D latent",
                                     os.path.join(out_dir(EXP1), "Fig6_heldout_reconstruction.png"))
                panels = [(b, A.refs[j], center_rec[j], CE.center_r_vs_all_test_windows[j]) for j, b in enumerate(BRIDGE_NAMES)]
                draw_reconstructions(panels, "Measured: bridge reference spectrum (color = bridge)", "Reconstructed: TCFM at the bridge center",
                                     os.path.join(out_dir(EXP1), "Fig7_center_reconstruction.png"))
    S, CE = pd.concat(all_t6, ignore_index=True), pd.concat(all_centers, ignore_index=True)
    folder = out_dir(EXP1, "heldout_and_centers")
    S.to_csv(os.path.join(folder, "heldout_all_filters_and_seeds.csv"), index=False)
    CE.to_csv(os.path.join(folder, "centers_all_filters_and_seeds.csv"), index=False)
    pd.concat(tables, ignore_index=True).to_csv(os.path.join(folder, "table2_all_filters.csv"), index=False)
    print("\nMedian held-out r (TCFM) per filter, seed and test set\n",
          S.pivot_table(index=["mode", "seed", "test_set"], columns="bridge", values="TCFM_r_median").round(3).to_string())
    print("\nr at the bridge centers\n", CE.pivot_table(index=["mode", "seed"], columns="bridge", values="center_r_vs_all_test_windows").round(3).to_string())


# ---------------- 1.2 Comparison with simpler mappings and without single components ----------------
METHODS = {
    "full": "(i) Full pathway (lifting, TCFM, anchoring)", "no_anchor": "(ii) Without anchoring",
    "anchor_only": "(iii) Anchoring only (no TCFM)", "no_center": "(iv) Without center blending",
    "vae_lift": "(v) VAE decoder at the lifted latent", "knn2d": "(vi) Neighbor-based interpolation",
    "nn2d": "(vii) Nearest training window", "center_median": "(viii) Median of nearest bridge",
    "tcfm6d": "6D latent: TCFM", "tcfm6d_anchor": "6D latent: TCFM and anchoring", "anchor6d": "6D latent: anchoring only",
    "vae6d": "6D latent: VAE decoder", "nn6d": "6D latent: nearest training window",
    "bridge_median": "Median training spectrum of the true bridge", "pca50": "PCA projection (upper bound)"}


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


def map_heldout(A):
    """The held-out windows reconstructed by all mappings of METHODS, before clipping, and their lifted latents."""
    inv, lam, curves = A.pca.inverse_transform, COEFF_ANCHOR_BLEND, A.ds["train_curves"]
    raw, Z = map_from_2d(A, A.Yte)
    c6, a6 = A.tcfm(A.Zte), A.anchor(A.Zte)[0]
    nn6 = np.linalg.norm(A.Zte[:, None] - A.Ztr[None], axis=2).argmin(1)
    raw.update({"tcfm6d": inv(c6), "tcfm6d_anchor": inv((1 - lam) * c6 + lam * a6), "anchor6d": inv(a6),
                "vae6d": decode_curves(A.vae, A.Zte), "nn6d": curves[nn6],
                "bridge_median": np.vstack([np.median(curves[A.ntr == b], axis=0) for b in A.nte]),
                "pca50": inv(A.pca.transform(A.ds["test_curves"]))})
    return raw, Z


def mapping_comparison():
    """Each held-out window reconstructed from its 2D map position by the full pathway, without single components, and by
    simpler mappings, and from its 6D latent."""
    P, atlases = load_atlases(SEEDS)
    all_m = []
    for seed, A in atlases.items():
        run, true = out_dir(EXP1, "mapping_comparison", f"seed_{seed}"), A.ds["test_curves"]
        raw, Z = map_heldout(A)
        rows = []
        for m in METHODS:
            x = np.clip(raw[m], 0, 1)
            for i, b in enumerate(A.nte):
                rows.append({"bridge": b, "test_window_index": i, "window_id": int(A.ds["test_window_ids"][i]), "method": m,
                             "Pearson_r": pearson_corr(true[i], x[i]), "RMSE": rmse(true[i], x[i]),
                             "peak_error_Hz": abs(peak_frequency(raw[m][i], COMMON_FREQ) - peak_frequency(true[i], COMMON_FREQ))})
        M = pd.DataFrame(rows)
        M.to_csv(os.path.join(run, "window_metrics.csv"), index=False)
        pd.DataFrame({"bridge": A.nte, "lifting_error_6d": np.linalg.norm(Z - A.Zte, axis=1),
                      "projection_discrepancy_2d": np.linalg.norm(project_2d(A.vae, Z) - A.Yte, axis=1)}).to_csv(
            os.path.join(run, "lifting_diagnostics.csv"), index=False)
        all_m.append(M.assign(seed=seed))
    out = out_dir(EXP1, "mapping_comparison")
    med = pd.concat(all_m, ignore_index=True).groupby(["seed", "method", "bridge"]).Pearson_r.median().unstack("bridge")
    med.to_csv(os.path.join(out, "median_r_all_methods_and_seeds.csv"))
    T = med.loc[MAIN_SEED].reindex(list(METHODS))
    T.insert(0, "mapping", list(METHODS.values()))
    T.to_csv(os.path.join(out, f"median_r_seed_{MAIN_SEED}.csv"), index=False)
    print(f"\nMedian r on the held-out windows (seed {MAIN_SEED})\n", T.round(3).to_string(index=False))
    diff = med.xs("knn2d", level="method") - med.xs("full", level="method")
    diff.to_csv(os.path.join(out, "neighbor_interpolation_minus_full_pathway.csv"))
    print("\nNeighbor-based interpolation minus full pathway\n", diff.round(4).to_string())
    print("Bridges for which neighbor-based interpolation is better, per seed:", (diff > 0).sum(axis=1).to_dict())


# ---------------- 1.3 Uncertainty of the held-out medians (95% intervals of Table 6) ----------------
N_BOOT = 4000
REFERENCES = {"TCFM": "Pearson_r", "VAE decoder": "r_VAE_decoder", "coefficient anchor": "r_coefficient_anchor", "bridge median": "r_bridge_median"}


def block_ids(g, block_s=20.0):
    """Index of the non-overlapping time block (by window center) of each held-out window of one bridge."""
    return np.floor((g.center_s - g.start_s.min()) / block_s).astype(int).values


def heldout_uncertainty():
    """Bootstrap over non-overlapping time blocks of the held-out portion and over the three seeds, because overlapping
    windows are not independent samples."""
    P, atlases = load_atlases(SEEDS)
    rng = np.random.default_rng(2027)
    HO = pd.concat([evaluate_heldout(A)[0].assign(seed=s) for s, A in atlases.items()])
    HO = HO.merge(P["roles"][["window_id", "start_s", "end_s", "center_s"]], on="window_id", how="left")

    rows = []
    for b in BRIDGE_NAMES:
        for L in (20.0, 40.0):
            g = HO[HO.bridge == b].copy()
            g["blk"] = block_ids(g, L)
            ids, by_seed = np.unique(g.blk), {s: g[g.seed == s] for s in SEEDS}
            for name, col in REFERENCES.items():
                reps = []
                for _ in range(N_BOOT):
                    gs = by_seed[rng.choice(SEEDS)]
                    pick = rng.choice(ids, size=len(ids), replace=True)
                    reps.append(np.median(np.concatenate([gs[col].values[gs.blk.values == k] for k in pick])))
                w = by_seed[MAIN_SEED][col].values
                naive = [np.median(rng.choice(w, size=len(w))) for _ in range(N_BOOT)]
                rows.append(dict(bridge=b, block_s=L, n_windows=len(w), n_blocks=len(ids), method=name,
                                 median_mean_over_seeds=np.mean([np.median(by_seed[s][col]) for s in SEEDS]),
                                 ci_lo=np.percentile(reps, 2.5), ci_hi=np.percentile(reps, 97.5),
                                 window_ci_lo=np.percentile(naive, 2.5), window_ci_hi=np.percentile(naive, 97.5)))
    BB = pd.DataFrame(rows)
    BB.to_csv(os.path.join(out_dir(EXP1, "uncertainty"), "block_bootstrap.csv"), index=False)
    print("95% intervals of the median held-out r, 20 s blocks\n", BB[(BB.block_s == 20.0) & (BB.method == "TCFM")].round(3).to_string(index=False))

    rows = []
    for b in BRIDGE_NAMES:
        g = HO[HO.bridge == b].copy()
        g["blk"] = block_ids(g, 20.0)
        ids, by_seed = np.unique(g.blk), {s: g[g.seed == s] for s in SEEDS}
        for ref in ("bridge median", "VAE decoder", "coefficient anchor"):
            col, reps = REFERENCES[ref], []
            for _ in range(N_BOOT):
                gs = by_seed[rng.choice(SEEDS)]
                pick = rng.choice(ids, size=len(ids), replace=True)
                sel = np.concatenate([np.flatnonzero(gs.blk.values == k) for k in pick])
                reps.append(np.median(gs.Pearson_r.values[sel]) - np.median(gs[col].values[sel]))
            rows.append(dict(bridge=b, reference=ref, ci_lo=np.percentile(reps, 2.5), ci_hi=np.percentile(reps, 97.5),
                             TCFM_minus_reference=np.mean([np.median(by_seed[s].Pearson_r) - np.median(by_seed[s][col]) for s in SEEDS])))
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(out_dir(EXP1, "uncertainty"), "paired_differences.csv"), index=False)
    print("\nTCFM minus reference, median r\n", D.round(4).to_string(index=False))


# ---------------- 1.4 Spectral distances and errors of the main peaks (Table 6) ----------------
DISTANCE_METHODS = {"TCFM": "tcfm6d", "VAE decoder": "vae6d", "coefficient anchor": "anchor6d", "bridge median": "bridge_median",
                    "PCA-50": "pca50", "full 2D pathway": "full", "k-NN of training spectra": "knn2d"}


def wasserstein_hz(a, b):
    """1-Wasserstein distance (Hz) between two spectra as normalized power distributions over frequency."""
    power = lambda y: 10 ** ((60 * y - 60) / 10)
    p, q = power(a), power(b)
    return np.abs(np.cumsum(p / p.sum()) - np.cumsum(q / q.sum())).sum() * float(COMMON_FREQ[1] - COMMON_FREQ[0])


def local_peaks(y):
    return signal.find_peaks(y, prominence=1 / 60)[0]             # 1 dB on the 60 dB scale


def main_peaks(ref):
    """Indices of the five most prominent peaks (at least 3 dB) of a median spectrum, in ascending order."""
    pk, pr = signal.find_peaks(ref, prominence=0.05)
    return np.sort(pk[np.argsort(pr["prominences"])[::-1][:5]])


def spectral_distances_and_peaks():
    """Log-spectral distance, Wasserstein distance, and frequency and level errors of the five main peaks of each bridge."""
    P, atlases = load_atlases(SEEDS)
    out, CF = out_dir(EXP1, "spectral_distance"), COMMON_FREQ.astype(float)
    train_med = {b: np.median(P["data"][b].train_curves.astype(np.float64), 0) for b in BRIDGE_NAMES}
    peaks_hz = {b: CF[main_peaks(train_med[b])] for b in BRIDGE_NAMES}
    names, ids = P["ds"]["test_names"], P["ds"]["test_window_ids"]

    rows, prow = [], []
    for s, A in atlases.items():
        rec = map_heldout(A)[0]
        half = lambda y: np.asarray(y).astype(np.float16).astype(np.float64)      # spectra compared in half precision (steps of about 0.03 dB)
        Y = half(A.ds["test_curves"])
        pk_y = [local_peaks(y) for y in Y]
        for name, key in DISTANCE_METHODS.items():
            X = half(np.clip(rec[key], 0, 1))
            for i, b in enumerate(names):
                y, x = Y[i], X[i]
                rows.append(dict(seed=s, method=name, bridge=b, window_id=ids[i], r=np.corrcoef(y, x)[0, 1],
                                 LSD_dB=np.sqrt(np.mean((60 * (x - y)) ** 2)), W1_Hz=wasserstein_hz(y, x)))
                pk_x = local_peaks(x)
                for f0 in peaks_hz[b]:
                    near = [p for p in pk_y[i] if abs(CF[p] - f0) <= 0.5]
                    if not near:
                        continue
                    m = min(near, key=lambda p: abs(CF[p] - f0))
                    found = [p for p in pk_x if abs(CF[p] - CF[m]) <= 0.5]
                    r = dict(seed=s, method=name, bridge=b, peak_Hz=round(float(f0), 2), resolved=bool(found))
                    if found:
                        q = min(found, key=lambda p: abs(CF[p] - CF[m]))
                        r.update(df_Hz=CF[q] - CF[m], dA_dB=60 * (x[q] - y[m]))
                    prow.append(r)
    M, PK = pd.DataFrame(rows), pd.DataFrame(prow)
    M.to_csv(os.path.join(out, "window_metrics.csv"), index=False)
    PK.to_csv(os.path.join(out, "peak_errors.csv"), index=False)

    # main peaks and the distance columns of Table 6 (seed 42, TCFM)
    absmed = lambda x: x.abs().median()
    p42 = PK[(PK.method == "TCFM") & (PK.seed == MAIN_SEED)].groupby(["bridge", "peak_Hz"]).agg(
        abs_df_median_Hz=("df_Hz", absmed), dA_median_dB=("dA_dB", "median"), abs_dA_median_dB=("dA_dB", absmed), share_resolved=("resolved", "mean")).reset_index()
    dom = {b: CF[np.argmax(train_med[b])] for b in BRIDGE_NAMES}
    p42["dominant"] = [abs(f - dom[b]) < 0.1 for b, f in zip(p42.bridge, p42.peak_Hz)]
    p42.to_csv(os.path.join(out, "main_peaks_seed42.csv"), index=False)
    T6 = M[(M.method == "TCFM") & (M.seed == MAIN_SEED)].groupby("bridge").agg(
        r_median=("r", "median"), LSD_median_dB=("LSD_dB", "median"), W1_median_Hz=("W1_Hz", "median"))
    g = p42.groupby("bridge")
    T6["peak_abs_df_max_Hz"], T6["peak_abs_dA_min_dB"], T6["peak_abs_dA_max_dB"] = g.abs_df_median_Hz.max(), g.abs_dA_median_dB.min(), g.abs_dA_median_dB.max()
    T6.to_csv(os.path.join(out, "table6_distance_columns.csv"))
    print("Table 6, distance and peak columns (seed 42)\n", T6.round(3).to_string(), "\n\nMain peaks\n", p42.round(3).to_string(index=False))
    M.groupby(["method", "bridge"]).agg(r=("r", "median"), LSD_dB=("LSD_dB", "median"), W1_Hz=("W1_Hz", "median")).reset_index().to_csv(
        os.path.join(out, "all_methods_pooled_seeds.csv"), index=False)

    # 95% intervals over the 20 s blocks of the held-out portion and the three seeds
    rng = np.random.default_rng(2028)
    T, ci = M[M.method == "TCFM"].merge(P["roles"][["window_id", "start_s", "center_s"]], on="window_id"), []
    for b in BRIDGE_NAMES:
        g = T[T.bridge == b].copy()
        g["blk"] = block_ids(g)
        blocks, by = np.unique(g.blk), {s: g[g.seed == s] for s in SEEDS}
        idx = {s: {k: np.flatnonzero(by[s].blk.values == k) for k in blocks} for s in SEEDS}
        row = dict(bridge=b)
        for col in ("LSD_dB", "W1_Hz"):
            reps = []
            for _ in range(N_BOOT):
                s = rng.choice(SEEDS)
                sel = np.concatenate([idx[s][k] for k in rng.choice(blocks, size=len(blocks))])
                reps.append(np.median(by[s][col].values[sel]))
            row[f"{col}_lo"], row[f"{col}_hi"] = np.percentile(reps, 2.5), np.percentile(reps, 97.5)
        ci.append(row)
    CI = pd.DataFrame(ci)
    CI.to_csv(os.path.join(out, "block_intervals.csv"), index=False)
    print("\n95% block intervals\n", CI.round(2).to_string(index=False))


# ---------------- 1.5 Independent recordings of Bridges 1-3 (ambient and walking) ----------------
def evaluate_new_windows(A, curves, bridge, label):
    """Windows of another recording: reconstruction from the 6D latent, and position on the map relative to the bridge's own center."""
    curves = curves.astype(np.float32)
    Z, Y = encode_latents(A.vae, curve_derivative_features(curves))
    n = len(curves)
    M, _ = evaluate_heldout(A, dict(A.ds, test_curves=curves, test_names=np.array([bridge] * n), test_flagged=np.zeros(n, bool), test_window_ids=np.arange(n)), Z)
    j = BRIDGE_NAMES.index(bridge)
    for space, q, c, tr in (("2D", Y, A.c2, A.Ytr), ("6D", Z, A.cf, A.Ztr)):
        d = np.linalg.norm(q[:, None] - c[None], axis=2)
        M[f"distance_to_own_center_over_spread_{space}"] = d[:, j] / np.linalg.norm(tr[A.ntr == bridge] - c[j], axis=1).mean()
        M[f"nearest_center_{space}"] = np.array(BRIDGE_NAMES)[d.argmin(1)]
    M.insert(0, "windows", label)
    return M, Y


def draw_new_windows_on_map(A, overlays, path):
    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    for b in BRIDGE_NAMES:
        ax.scatter(*A.Ytr[A.ntr == b].T, s=5, color=COLORS[b], alpha=0.45, linewidths=0)
        ax.scatter(*A.Yte[A.nte == b].T, s=9, color=COLORS[b], marker="x", linewidths=0.6)
        ax.text(*A.centers2d[b], b[1], fontsize=9, fontweight="bold", ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=COLORS[b], alpha=0.85))
    for (label, b), Y in overlays.items():
        ax.scatter(*Y.T, s=14, facecolors="none", edgecolors=COLORS[b], marker="o" if "ambient" in label else "s", linewidths=0.7,
                   label=f"{DISPLAY[b]}, {label}")
    ax.set_xlabel("Latent x"); ax.set_ylabel("Latent y")
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    save_figure(fig, path)


def independent_recordings():
    """Generalization to recordings that were not used for training or testing: other excitation, same bridges."""
    files = {("ambient", f"B{k}"): f"test0-free vibration-bridge{k}.csv" for k in (1, 2, 3)}
    files.update({("walking", f"B{k}"): f"test1-walking-bridge{k}.csv" for k in (1, 2, 3)})
    P, atlases = load_atlases(SEEDS)
    ds, out, new = P["ds"], out_dir(EXP1, "independent_recordings"), {}
    for (label, b), fname in files.items():
        new[(label, b)], _ = fast_window_records(*load_record(os.path.join(RETEST_FOLDER, fname)))
        print(f"  {b}, {label}: {len(new[(label, b)])} windows")
    parts = []
    for seed, A in atlases.items():
        overlays = {}
        for b in ("B1", "B2", "B3"):
            M, _ = evaluate_new_windows(A, ds["test_curves"][ds["test_names"] == b], b, "held-out, same record")
            parts.append(M.assign(seed=seed))
        for (label, b), c in new.items():
            M, overlays[(label, b)] = evaluate_new_windows(A, c, b, label)
            parts.append(M.assign(seed=seed))
        if seed == MAIN_SEED:
            draw_new_windows_on_map(A, overlays, os.path.join(out, "independent_recordings_map.png"))
    M = pd.concat(parts, ignore_index=True)
    M.to_csv(os.path.join(out, "window_metrics.csv"), index=False)
    S = M.groupby(["seed", "windows", "bridge"], sort=False).agg(
        n=("Pearson_r", "size"), TCFM_r_median=("Pearson_r", "median"), VAE_decoder_r_median=("r_VAE_decoder", "median"),
        bridge_median_r_median=("r_bridge_median", "median"), distance_over_spread_2D_median=("distance_to_own_center_over_spread_2D", "median"),
        share_nearest_B1_to_B3_2D=("nearest_center_2D", lambda x: np.isin(x, ["B1", "B2", "B3"]).mean())).reset_index()
    S.to_csv(os.path.join(out, "summary.csv"), index=False)
    for c in ("TCFM_r_median", "distance_over_spread_2D_median", "share_nearest_B1_to_B3_2D"):
        print(f"\n{c}\n", S.pivot_table(index=["windows", "bridge"], columns="seed", values=c, sort=False).round(3).to_string())


def experiment_1_reconstruction():
    run_part("1.1  Held-out and bridge-center reconstruction (Tables 2 and 6, Figs. 6 and 7)", heldout_and_center_reconstruction)
    if RUN_SUPPORTING_ANALYSES:
        run_part("1.2  Comparison with simpler mappings and without single components", mapping_comparison)
        run_part("1.3  95% intervals of the held-out medians (Table 6)", heldout_uncertainty)
        run_part("1.4  Spectral distances and errors of the main peaks (Table 6)", spectral_distances_and_peaks)
        run_part("1.5  Independent recordings of Bridges 1-3", independent_recordings)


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
    run_script("experiment 1", [experiment_1_reconstruction])
    if RUN_INTERACTIVE_MAP:
        interactive_map()
