# Audio Preprocessing Policy (Locked for MVP)

## Target I/O
- **Input**: WAV/MP3 from UrbanSound8K (various SR, mono/stereo, ≤ ~4s typical)
- **Output features**: Log-mel spectrogram tensor [n_mels, time]

## Deterministic pipeline (no randomness here)
1. **Resample** to **16,000 Hz**.
2. **Mono** mixdown.
3. **Clip / Pad** to **4.0 s** exactly (pad with zeros at end).
4. **Mel Spectrogram** (power):
   - `n_mels=64`, `win_length=1024`, `hop_length=256`, window=Hann, center=True.
   - Convert to **log-power (dB)** via `librosa.power_to_db(S, ref=max)`.
5. **Per-clip normalization**: subtract mean, divide by std (avoid div-by-zero with epsilon 1e-6).

## Minimal augmentations (OFF by default; can enable later)
- **Time shift**: ±10% of length (circular or zero-pad).
- **Gain**: ±3 dB.
- **SpecAugment** (optional): light time/freq masking during training only.
- Augmentations are **not** applied in validation/test.

## Rationale
- 16 kHz + 64 mels is a good CPU-friendly sweet spot for UrbanSound8K.
- 4 s window matches typical clip length; padding guarantees fixed shapes.
- Per-clip normalization stabilizes a small CNN.
- All choices are deterministic and reproducible.

## Repro notes
- Seed = 42 for any RNG.
- Document versions: librosa, numpy, torch in `requirements.txt` (Phase 7).
