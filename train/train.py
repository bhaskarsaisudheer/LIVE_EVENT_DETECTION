# train/train.py
# End-to-end trainer for UrbanSound8K with fold protocol, AMP, early stopping,
# best-by-val-macroF1 selection, and artifact logging.

from __future__ import annotations
import os, json, math, random, csv
from pathlib import Path
from typing import Dict, List, Tuple, Union, TypedDict

class EvalMetrics(TypedDict):
    acc: float
    macro_f1: float
    preds: List[int]
    targets: List[int]

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.amp import autocast, GradScaler

from sklearn.metrics import f1_score, accuracy_score, confusion_matrix
import matplotlib.pyplot as plt

from dataset import build_splits, make_loaders, class_weights_from_dataset
from model_cnn import SmallAudioCNN

# ------------- Defaults (Phase 3/4) -------------
SEED = 42
BATCH_SIZE = 32
EPOCHS = 25             # recommended for baseline on L4
LR = 3e-4
WEIGHT_DECAY = 1e-4
PATIENCE = 5            # early stop
NUM_WORKERS = 2         # reduced for stability

DATA_ROOT = "data/UrbanSound8K"
ARTI_ROOT = "artifacts"

TEST_FOLD = 10
VAL_FOLD = 9

def set_seed(seed: int = 42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def load_classes(repo_root: Path) -> List[str]:
    classes_path = repo_root / "configs" / "classes.json"
    with open(classes_path, "r", encoding="utf-8") as f:
        return json.load(f)

def plot_confusion(cm: np.ndarray, classes: List[str], title: str, out_path: Path):
    plt.figure(figsize=(7.5, 6))
    plt.imshow(cm, interpolation='nearest', cmap='Blues')
    plt.title(title); plt.colorbar()
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45, ha='right')
    plt.yticks(tick_marks, classes)
    plt.ylabel('True label'); plt.xlabel('Predicted label')
    plt.tight_layout(); plt.savefig(out_path, dpi=160); plt.close()

def eval_epoch(model, loader, device) -> EvalMetrics:
    model.eval()
    all_logits, all_targets = [], []
    with torch.no_grad(), autocast(device_type="cuda"):
        for batch in loader:
            x = batch["x"].to(device, non_blocking=True)
            y = batch["y"].to(device, non_blocking=True)
            logits = model(x)
            all_logits.append(logits.float().cpu().numpy())
            all_targets.append(y.cpu().numpy())
    logits = np.concatenate(all_logits, axis=0)
    targets = np.concatenate(all_targets, axis=0)
    preds = logits.argmax(axis=1)
    acc = float(accuracy_score(targets, preds))
    macro_f1 = float(f1_score(targets, preds, average="macro"))
    return {"acc": acc, "macro_f1": macro_f1, "preds": preds.tolist(), "targets": targets.tolist()}

def train():
    # Force GPU-only mode
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available! This script requires GPU.")
    
    repo = Path(__file__).resolve().parents[1]
    arti = repo / ARTI_ROOT
    arti.mkdir(parents=True, exist_ok=True)

    set_seed(SEED)
    device = torch.device("cuda")
    print(f"[info] device = {device} (GPU-only mode)")
    print(f"[info] GPU: {torch.cuda.get_device_name(0)}")

    # ----- data -----
    classes = load_classes(repo)     # from configs/classes.json (Phase 1)
    ds_train, ds_val, ds_test = build_splits(DATA_ROOT, classes, test_fold=TEST_FOLD, val_fold=VAL_FOLD)
    train_loader, val_loader, test_loader = make_loaders(
        ds_train, ds_val, ds_test, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS
    )

    # Class weights to mitigate imbalance (macro-F1 is still the main metric)
    class_weights = class_weights_from_dataset(ds_train, num_classes=len(classes)).to(device)
    print("[info] class weights:", class_weights.cpu().numpy().round(3).tolist())

    # ----- model -----
    model = SmallAudioCNN(num_classes=len(classes)).to(device)
    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    scaler = GradScaler()

    # ----- training -----
    best_val_f1 = -1.0
    best_state = None
    best_epoch = -1
    wait = 0

    # training log CSV
    log_path = arti / "training_log.csv"
    with open(log_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "train_loss", "val_acc", "val_macro_f1"])

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        n_batches = 0

        for batch in train_loader:
            x = batch["x"].to(device, non_blocking=True)
            y = batch["y"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with autocast(device_type="cuda"):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += float(loss.item())
            n_batches += 1

        train_loss = running_loss / max(1, n_batches)

        # validation
        val_metrics = eval_epoch(model, val_loader, device)
        val_acc, val_f1 = val_metrics["acc"], val_metrics["macro_f1"]

        # write log row
        with open(log_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([epoch, f"{train_loss:.6f}", f"{val_acc:.4f}", f"{val_f1:.4f}"])

        print(f"[epoch {epoch:02d}] loss={train_loss:.4f} | val_acc={val_acc:.4f} | val_macroF1={val_f1:.4f}")

        # early stop on macro-F1
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            wait = 0
            best_state = {
                "model": model.state_dict(),
                "epoch": epoch,
                "val_macro_f1": best_val_f1,
                "classes": classes,
            }
            torch.save(best_state, arti / "best_model.pt")
        else:
            wait += 1
            if wait >= PATIENCE:
                print(f"[early stop] no improvement for {PATIENCE} epochs (best@{best_epoch}, f1={best_val_f1:.4f})")
                break

    # ----- evaluation (reload best) -----
    best = torch.load(arti / "best_model.pt", map_location="cuda")
    model.load_state_dict(best["model"])
    model.to(device)

    # Save label map for the app
    with open(arti / "label_map.json", "w", encoding="utf-8") as f:
        json.dump(best["classes"], f, indent=2)

    # Final val metrics + confusion
    val_metrics = eval_epoch(model, val_loader, device)
    cm_val = confusion_matrix(val_metrics["targets"], np.array(val_metrics["preds"]))
    plot_confusion(cm_val, classes, "Confusion (Validation)", arti / "fig_confusion_matrix_val.png")
    with open(arti / "metrics_val.json", "w", encoding="utf-8") as f:
        json.dump({"acc": val_metrics["acc"], "macro_f1": val_metrics["macro_f1"]}, f, indent=2)

    # One-time test evaluation (no hyperparam fishing)
    test_metrics = eval_epoch(model, test_loader, device)
    cm_test = confusion_matrix(test_metrics["targets"], np.array(test_metrics["preds"]))
    plot_confusion(cm_test, classes, "Confusion (Test)", arti / "fig_confusion_matrix_test.png")
    with open(arti / "metrics_test.json", "w", encoding="utf-8") as f:
        json.dump({"acc": test_metrics["acc"], "macro_f1": test_metrics["macro_f1"]}, f, indent=2)

    print(f"[done] best val macro-F1={best_val_f1:.4f} @ epoch {best_epoch}")
    print(f"[artifacts] saved to: {arti.resolve()}")

if __name__ == "__main__":
    train()