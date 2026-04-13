from __future__ import annotations
from pathlib import Path
from typing import List, Tuple
import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import librosa
import numpy as np

class UrbanSound8KDataset(Dataset):
    """
    Real UrbanSound8K dataset loader with Phase 2 preprocessing policy.
    Loads actual audio files and applies: 16kHz, mono, 4s clips, log-mel spectrograms.
    """
    
    # Phase 2 preprocessing constants (locked from data.yaml)
    SAMPLE_RATE = 16000
    CLIP_SECONDS = 4.0
    N_MELS = 64
    WIN_LENGTH = 1024
    HOP_LENGTH = 256
    EPS = 1e-6
    
    def __init__(self, data_root: str, fold: int, classes: List[str], is_train: bool):
        self.data_root = Path(data_root)
        self.fold = fold
        self.classes = classes
        self.is_train = is_train
        
        # Create class-to-index mapping
        self.class_to_idx = {cls: i for i, cls in enumerate(classes)}
        
        # Load metadata and filter for this fold
        self.metadata_path = Path(self.data_root).parent / "UrbanSound8K.csv"
        self.audio_dir = Path(self.data_root).parent
        
        # Load and filter metadata for this fold
        self.samples = self._load_fold_metadata()
        
        print(f"[info] Loaded {len(self.samples)} samples for fold {fold} (train={is_train})")
    
    def _load_fold_metadata(self) -> List[Tuple[Path, int]]:
        """Load metadata CSV and extract samples for this fold."""
        if not self.metadata_path.exists():
            raise FileNotFoundError(f"Metadata not found: {self.metadata_path}")
            
        df = pd.read_csv(self.metadata_path)
        
        # Filter for this fold
        fold_df = df[df['fold'] == self.fold].copy()
        
        samples = []
        for _, row in fold_df.iterrows():
            # Build audio file path
            audio_file = self.audio_dir / f"fold{row['fold']}" / row['slice_file_name']
            
            # Get class label
            class_name = row['class']
            if class_name in self.class_to_idx:
                class_idx = self.class_to_idx[class_name]
                
                # Verify file exists
                if audio_file.exists():
                    samples.append((audio_file, class_idx))
                else:
                    print(f"[warn] Audio file not found: {audio_file}")
            else:
                print(f"[warn] Unknown class: {class_name}")
        
        return samples

    def _waveform_policy(self, y: np.ndarray, sr: int) -> np.ndarray:
        """Apply Phase 2 waveform preprocessing: resample->mono->clip/pad to 4s@16kHz."""
        # Resample to target sample rate
        if sr != self.SAMPLE_RATE:
            y = librosa.resample(y, orig_sr=sr, target_sr=self.SAMPLE_RATE)
        
        # Convert to mono if stereo
        if y.ndim > 1:
            y = np.mean(y, axis=0)
        
        # Clip or pad to fixed length (4 seconds)
        target_len = int(self.CLIP_SECONDS * self.SAMPLE_RATE)
        if len(y) < target_len:
            # Pad with zeros
            y = np.pad(y, (0, target_len - len(y)))
        else:
            # Clip to target length
            y = y[:target_len]
            
        return y

    def _melspec_db(self, y: np.ndarray) -> np.ndarray:
        """Convert waveform to log-mel spectrogram (dB scale)."""
        S = librosa.feature.melspectrogram(
            y=y,
            sr=self.SAMPLE_RATE,
            n_mels=self.N_MELS,
            hop_length=self.HOP_LENGTH,
            win_length=self.WIN_LENGTH,
            window="hann",
            center=True,
            power=2.0
        )
        # Convert to dB scale
        S_db = librosa.power_to_db(S, ref=np.max)
        return S_db

    def _per_clip_norm(self, x: np.ndarray) -> np.ndarray:
        """Per-clip mean/variance normalization."""
        mu = float(np.mean(x))
        sd = float(np.std(x))
        return (x - mu) / (sd + self.EPS)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        audio_path, class_idx = self.samples[idx]
        
        try:
            # Load audio file
            y, sr = librosa.load(str(audio_path), sr=None, mono=False)
            
            # Apply Phase 2 preprocessing pipeline
            y_processed = self._waveform_policy(y, sr)
            mel_db = self._melspec_db(y_processed)
            mel_norm = self._per_clip_norm(mel_db)
            
            # Convert to tensor and add channel dimension: (1, n_mels, time_frames)
            x = torch.from_numpy(mel_norm).float().unsqueeze(0)
            y = torch.tensor(class_idx, dtype=torch.long)
            
            return {"x": x, "y": y}
            
        except Exception as e:
            print(f"[error] Failed to load {audio_path}: {e}")
            # Return a dummy tensor to avoid crashing
            dummy_x = torch.zeros(1, self.N_MELS, int(self.CLIP_SECONDS * self.SAMPLE_RATE // self.HOP_LENGTH) + 1)
            return {"x": dummy_x, "y": torch.tensor(class_idx, dtype=torch.long)}


def build_splits(data_root: str, classes: List[str], test_fold: int, val_fold: int) -> Tuple[Dataset, Dataset, Dataset]:
    """
    Build dataset splits using UrbanSound8K's fold structure.
    - Test: test_fold (typically fold 10)
    - Val: val_fold (typically fold 9) 
    - Train: all remaining folds (1-8)
    """
    print(f"[info] Building dataset splits for data_root: {data_root}")
    print(f"[info] Test fold: {test_fold}, Val fold: {val_fold}")
    
    # Training folds = all folds except test and val
    all_folds = set(range(1, 11))  # folds 1-10
    train_folds = all_folds - {test_fold, val_fold}
    
    print(f"[info] Train folds: {sorted(train_folds)}")
    
    # Create datasets for each split
    # For training, we need to combine multiple folds
    train_datasets = [UrbanSound8KDataset(data_root, fold, classes, is_train=True) for fold in train_folds]
    
    # Combine all training datasets
    if len(train_datasets) == 1:
        ds_train = train_datasets[0]
    else:
        # Create a combined dataset
        ds_train = CombinedDataset(train_datasets)
    
    ds_val = UrbanSound8KDataset(data_root, fold=val_fold, classes=classes, is_train=False)
    ds_test = UrbanSound8KDataset(data_root, fold=test_fold, classes=classes, is_train=False)
    
    return ds_train, ds_val, ds_test


class CombinedDataset(Dataset):
    """Combines multiple datasets into one (for training on multiple folds)."""
    
    def __init__(self, datasets: List[Dataset]):
        self.datasets = datasets
        self.cumulative_sizes = self._get_cumulative_sizes()
        
    def _get_cumulative_sizes(self):
        sizes = [len(ds) for ds in self.datasets]
        cumulative = []
        total = 0
        for size in sizes:
            total += size
            cumulative.append(total)
        return cumulative
    
    def __len__(self):
        return self.cumulative_sizes[-1] if self.cumulative_sizes else 0
    
    def __getitem__(self, idx):
        # Find which dataset this index belongs to
        dataset_idx = 0
        for i, cumulative_size in enumerate(self.cumulative_sizes):
            if idx < cumulative_size:
                dataset_idx = i
                break
        
        # Calculate local index within that dataset
        if dataset_idx == 0:
            local_idx = idx
        else:
            local_idx = idx - self.cumulative_sizes[dataset_idx - 1]
            
        return self.datasets[dataset_idx][local_idx]


def make_loaders(ds_train: Dataset, ds_val: Dataset, ds_test: Dataset, batch_size: int, num_workers: int) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create PyTorch DataLoaders with appropriate settings.
    """
    print(f"[info] Creating data loaders with batch_size={batch_size}, num_workers={num_workers}")
    
    train_loader = DataLoader(
        ds_train, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True  # Ensure consistent batch sizes for training
    )
    
    val_loader = DataLoader(
        ds_val, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        ds_test, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader


def class_weights_from_dataset(dataset: Dataset, num_classes: int) -> torch.Tensor:
    """
    Calculate class weights for handling class imbalance.
    Uses inverse frequency weighting.
    """
    print(f"[info] Calculating class weights for {num_classes} classes.")
    
    # Count samples per class
    class_counts = torch.zeros(num_classes)
    
    # Handle both single datasets and combined datasets
    if isinstance(dataset, CombinedDataset):
        # For combined datasets, iterate through all sub-datasets
        for sub_dataset in dataset.datasets:
            for i in range(len(sub_dataset)):
                try:
                    sample = sub_dataset[i]
                    class_idx = sample["y"].item()
                    class_counts[class_idx] += 1
                except:
                    continue
    else:
        # For single datasets
        for i in range(len(dataset)):
            try:
                sample = dataset[i]
                class_idx = sample["y"].item()
                class_counts[class_idx] += 1
            except:
                continue
    
    # Calculate weights (inverse frequency)
    total_samples = class_counts.sum()
    class_weights = total_samples / (num_classes * class_counts + 1e-6)  # Add epsilon to avoid division by zero
    
    print(f"[info] Class counts: {class_counts.numpy()}")
    print(f"[info] Class weights: {class_weights.numpy().round(3)}")
    
    return class_weights