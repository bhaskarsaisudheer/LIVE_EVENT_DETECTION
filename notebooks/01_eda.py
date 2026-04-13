# notebooks/01_eda.py
# Purpose: Phase 1 EDA for UrbanSound8K:
#   • class counts
#   • duration histogram
#   • sample-rate distribution
#   • 3–5 mel-spectrogram snapshots
#   • artifacts/eda/summary.json
#   • configs/classes.json
#
# Run from repo root:
#   python -m notebooks.01_eda

from __future__ import annotations
import json
from pathlib import Path
from collections import Counter
from typing import List, Tuple

import pandas as pd
import numpy as np
import soundfile as sf
import librosa
import librosa.display
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO / "data" / "UrbanSound8K"
META_CSV = DATA_ROOT / "metadata" / "UrbanSound8K.csv"
AUDIO_DIR = DATA_ROOT / "audio"
EDA_DIR = REPO / "artifacts" / "eda"
MEL_DIR = EDA_DIR / "mels"
EDA_DIR.mkdir(parents=True, exist_ok=True)
MEL_DIR.mkdir(parents=True, exist_ok=True)

# EDA settings (align with Phase 2 audio policy)
SAMPLE_RATE_TARGET = 16000
CLIP_SEC_DEFAULT = 4.0
N_MELS = 64
WIN_LENGTH = 1024
HOP_LENGTH = 256

def assert_dataset_layout():
    if not META_CSV.exists():
        raise FileNotFoundError(f"Missing metadata CSV: {META_CSV}")
    missing = [f"fold{i}" for i in range(1, 11) if not (AUDIO_DIR / f"fold{i}").exists()]
    if missing:
        raise FileNotFoundError(f"Missing audio folds: {missing}")

def read_metadata() -> pd.DataFrame:
    df = pd.read_csv(META_CSV)
    need = {"slice_file_name", "fold", "classID", "class"}
    miss = need - set(df.columns)
    if miss:
        raise ValueError(f"Metadata missing columns: {miss}")
    return df

def audio_path(row: pd.Series) -> Path:
    return AUDIO_DIR / f"fold{int(row['fold'])}" / str(row["slice_file_name"])

def measure_duration_sr(p: Path) -> Tuple[float, int]:
    # fast path: soundfile.info
    try:
        info = sf.info(str(p))
        if info.samplerate <= 0:
            raise RuntimeError("bad samplerate")
        return info.frames / float(info.samplerate), info.samplerate
    except Exception:
        # fallback: librosa decode
        y, sr = librosa.load(str(p), sr=None, mono=False)
        n = y.shape[-1] if y.ndim > 1 else len(y)
        return n / float(sr), int(sr)

def plot_class_counts(df: pd.DataFrame):
    ax = df["class"].value_counts().sort_index().plot(kind="bar", figsize=(10, 4),
                                                      title="Class Counts (UrbanSound8K)")
    ax.set_xlabel("Class"); ax.set_ylabel("Count")
    plt.tight_layout()
    out = EDA_DIR / "class_counts.png"
    plt.savefig(out, dpi=150); plt.close()
    print(f"[EDA] Saved {out}")

def plot_duration_hist(durs: List[float]):
    arr = np.asarray(durs, dtype=float)
    plt.figure(figsize=(8, 4)); plt.hist(arr, bins=30)
    plt.title("Clip Duration Histogram (seconds)")
    plt.xlabel("Seconds"); plt.ylabel("Count")
    plt.tight_layout()
    out = EDA_DIR / "duration_hist.png"
    plt.savefig(out, dpi=150); plt.close()
    print(f"[EDA] Saved {out}")

def plot_sr_counts(srs: List[int]):
    c = Counter(srs); items = sorted(c.items())
    labels, vals = zip(*items) if items else ([], [])
    plt.figure(figsize=(8, 4)); plt.bar([str(x) for x in labels], vals)
    plt.title("Sample Rate Distribution"); plt.xlabel("Sample Rate (Hz)"); plt.ylabel("Count")
    plt.tight_layout()
    out = EDA_DIR / "sample_rate_counts.png"
    plt.savefig(out, dpi=150); plt.close()
    print(f"[EDA] Saved {out}")

def save_mel_snapshots(paths: List[Path], k: int = 5):
    picks = paths[:k] if len(paths) >= k else paths
    for i, p in enumerate(picks, 1):
        try:
            y, sr = librosa.load(str(p), sr=SAMPLE_RATE_TARGET, mono=True)
            # clip/pad to fixed 4 s for consistent view
            target = int(CLIP_SEC_DEFAULT * SAMPLE_RATE_TARGET)
            y = y[:target] if len(y) >= target else np.pad(y, (0, target - len(y)))

            S = librosa.feature.melspectrogram(
                y=y, sr=SAMPLE_RATE_TARGET, n_mels=N_MELS,
                hop_length=HOP_LENGTH, win_length=WIN_LENGTH, power=2.0
            )
            S_db = librosa.power_to_db(S, ref=np.max)

            plt.figure(figsize=(8, 3))
            librosa.display.specshow(S_db, sr=SAMPLE_RATE_TARGET,
                                     hop_length=HOP_LENGTH, x_axis="time", y_axis="mel")
            plt.colorbar(format="%+2.0f dB"); plt.title(f"Mel-Spectrogram: {p.name}")
            plt.tight_layout()
            out = MEL_DIR / f"mel_{i:02d}_{p.stem}.png"
            plt.savefig(out, dpi=150); plt.close()
            print(f"[EDA] Saved {out}")
        except Exception as e:
            print(f"[WARN] Mel snapshot failed for {p}: {e}")

def main():
    print("[EDA] Checking dataset layout..."); assert_dataset_layout()
    print("[EDA] Reading metadata...")
    df = read_metadata()
    df["filepath"] = df.apply(audio_path, axis=1)
    df = df[df["filepath"].apply(lambda p: Path(p).exists())].reset_index(drop=True)
    # type: ignore
    df: pd.DataFrame = df
    if df.empty:
        raise RuntimeError("No audio files found; check extraction paths.")

    # Plots
    plot_class_counts(df)

    durs, srs = [], []
    for p in df["filepath"]:
        d, sr = measure_duration_sr(Path(p))
        durs.append(d); srs.append(sr)
    plot_duration_hist(durs); plot_sr_counts(srs)

    # 5 examples across classes
    examples = []
    for _, sub_df_raw in df.groupby("class", sort=True):
        # type: ignore
        sub_df: pd.DataFrame = sub_df_raw
        examples.extend(list(sub_df["filepath"].head(1)))
        if len(examples) >= 5: break
    save_mel_snapshots([Path(x) for x in examples], k=5)

    # Summary + reusable class list
    summary = {
        "num_rows": int(len(df)),
        "unique_classes": sorted(df["class"].unique().tolist()),
        "folds_present": sorted({int(x) for x in df["fold"].unique()}),
        "sr_mode": int(pd.Series(srs).mode().iloc[0]) if len(srs) else None,
        "duration_sec_min": float(np.min(durs)),
        "duration_sec_max": float(np.max(durs)),
        "duration_sec_median": float(np.median(durs)),
    }
    (EDA_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[EDA] Wrote {EDA_DIR/'summary.json'}")

    classes = sorted(df["class"].unique().tolist())
    (REPO / "configs" / "classes.json").write_text(json.dumps(classes, indent=2), encoding="utf-8")
    print(f"[EDA] Wrote {REPO/'configs/classes.json'}")

if __name__ == "__main__":
    main()
