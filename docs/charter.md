# Project Charter

## Scope (MVP)
- Use **UrbanSound8K** with a fixed preprocessing policy to train a **small 2D-CNN**.
- Export **best weights** (val macro-F1) + **label_map**.
- Ship a **single-page Streamlit** app (offline) that: uploads ≤10 s audio, shows top-3 classes + confidences, and a **Safe / Likely Unsafe** badge.

## Non-Goals
- Heavy models, cloud backends, or databases.
- Localization/source separation.
- Mobile production app.

## Acceptance
- **Training:** Best weights + metrics under `artifacts/`, reproducible.
- **App:** Runs locally; predictions + risk badge work on uploads and samples.
- **Badge policy:** `{siren, gun_shot, glass_break}` → “Likely Unsafe” if confidence ≥ threshold (tuned in Phase 5).
- **Docs:** EDA, results, runbook, demo script, and slides.

## Risk Mapping (locked, MVP)
- Unsafe labels: `siren`, `gun_shot`, `glass_break`
- Others: safe
