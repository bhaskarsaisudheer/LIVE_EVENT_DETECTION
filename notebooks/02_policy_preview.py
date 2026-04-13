# notebooks/02_policy_preview.py
# Purpose: Preview the locked Phase-2 preprocessing on a handful of files.
# Produces:
#   artifacts/eda/policy_preview_wave_*.png
#   artifacts/eda/policy_preview_mel_*.png
#   Prints feature shapes and mean/std per-clip.
#
# Run from repo root:
#   python -m notebooks.02_policy_preview

from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import pandas as pd
import librosa
import librosa.display
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO / "data" / "UrbanSound8K"
META_CSV = DATA_ROOT / "metadata" / "UrbanSound8K.csv"
AUDIO_DIR = DATA_ROOT / "audio"
OUT_DIR = REPO / "artifacts" / "eda"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Load locked policy from configs (hard-coded here to avoid YAML parser for this preview)
SAMPLE_RATE = 16000
CLIP_SECONDS = 4.0
N_MELS = 64
WIN_LENGTH = 1024
HOP_LENGTH = 256
EPS = 1e-6

def waveform_policy(y, sr):
    """Resample->mono->clip/pad to fixed 4s @16k."""
    if sr != SAMPLE_RATE:
        y = librosa.resample(y, orig_sr=sr, target_sr=SAMPLE_RATE)
        sr = SAMPLE_RATE
    if y.ndim > 1:
        y = np.mean(y, axis=0)
    target_len = int(CLIP_SECONDS * SAMPLE_RATE)
    if len(y) < target_len:
        y = np.pad(y, (0, target_len - len(y)))
    else:
        y = y[:target_len]
    return y, sr

def melspec_db(y, sr):
    """Log-mel (dB) with fixed params."""
    S = librosa.feature.melspectrogram(
        y=y, sr=sr, n_mels=N_MELS, hop_length=HOP_LENGTH,
        win_length=WIN_LENGTH, window="hann", center=True, power=2.0
    )
    S_db = librosa.power_to_db(S, ref=np.max)
    return S_db

def per_clip_norm(x):
    """Per-clip mean/var normalization."""
    mu = float(np.mean(x))
    sd = float(np.std(x))
    return (x - mu) / (sd + EPS), mu, sd

def pick_examples(df, k=4):
    """Pick k files across different classes."""
    picks = []
    for _, sub in df.groupby("class", sort=True):
        for p in sub.itertuples(index=False):
            picks.append((p.classID, int(p.fold), p.slice_file_name))
            if len(picks) >= k:
                return picks
    return picks

def main():
    df = pd.read_csv(META_CSV)
    assert {"slice_file_name","fold","class"}.issubset(df.columns)
    picks = pick_examples(df, k=4)

    for i, (cls, fold, fname) in enumerate(picks, start=1):
        path = AUDIO_DIR / f"fold{fold}" / fname
        y, sr = librosa.load(path, sr=None, mono=False)
        # 1) Apply waveform policy
        y_proc, sr = waveform_policy(y, sr)
        # 2) Compute log-mel
        mel_db = melspec_db(y_proc, sr)
        # 3) Per-clip normalization (for the CNN input)
        mel_norm, mu, sd = per_clip_norm(mel_db)

        # Save waveform preview
        plt.figure(figsize=(9, 2.2))
        librosa.display.waveshow(y_proc, sr=sr)
        plt.title(f"Waveform (post-policy) • {fname} • class={cls}")
        plt.tight_layout()
        wave_out = OUT_DIR / f"policy_preview_wave_{i:02d}.png"
        plt.savefig(wave_out, dpi=150); plt.close()

        # Save mel preview
        plt.figure(figsize=(9, 3))
        librosa.display.specshow(mel_db, sr=sr, hop_length=HOP_LENGTH, x_axis="time", y_axis="mel")
        plt.colorbar(format="%+2.0f dB")
        plt.title(f"Log-Mel (dB) • {fname} • class={cls}")
        plt.tight_layout()
        mel_out = OUT_DIR / f"policy_preview_mel_{i:02d}.png"
        plt.savefig(mel_out, dpi=150); plt.close()

        # Print tensor stats (shape, mean/std before & after)
        print(f"[{i}] {fname} | class={cls} | fold={fold}")
        print(f"    waveform: {y_proc.shape} @ {sr} Hz")
        print(f"    mel_db:   {mel_db.shape}  mu={np.mean(mel_db):.3f} sd={np.std(mel_db):.3f}")
        print(f"    mel_norm: {mel_norm.shape} mu≈{np.mean(mel_norm):.3f} sd≈{np.std(mel_norm):.3f}")
        print("-"*60)

if __name__ == "__main__":
    main()
