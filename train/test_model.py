#!/usr/bin/env python3
"""
Test script to verify trained UrbanSound8K model predictions.
Tests model loading, preprocessing, and prediction pipeline.

Usage:
    python test_model.py [audio_file_path]
    
Example:
    python test_model.py data/UrbanSound8K/audio/fold10/7062-6-0-0.wav
"""

import sys
import json
from pathlib import Path
import torch
import torch.nn.functional as F
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt

# Import your model and preprocessing
from model_cnn import SmallAudioCNN

class AudioPreprocessor:
    """Preprocessing pipeline matching Phase 2 policy (same as dataset.py)"""
    
    SAMPLE_RATE = 16000
    CLIP_SECONDS = 4.0
    N_MELS = 64
    WIN_LENGTH = 1024
    HOP_LENGTH = 256
    EPS = 1e-6
    
    def __init__(self):
        pass
    
    def waveform_policy(self, y: np.ndarray, sr: int) -> np.ndarray:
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

    def melspec_db(self, y: np.ndarray) -> np.ndarray:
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

    def per_clip_norm(self, x: np.ndarray) -> np.ndarray:
        """Per-clip mean/variance normalization."""
        mu = float(np.mean(x))
        sd = float(np.std(x))
        return (x - mu) / (sd + self.EPS)
    
    def process_audio_file(self, audio_path: str) -> torch.Tensor:
        """Complete preprocessing pipeline: audio file → model input tensor"""
        # Load audio
        y, sr = librosa.load(audio_path, sr=None, mono=False)
        print(f"[info] Loaded audio: {len(y)} samples @ {sr}Hz")
        
        # Apply preprocessing
        y_processed = self.waveform_policy(y, sr)
        mel_db = self.melspec_db(y_processed)
        mel_norm = self.per_clip_norm(mel_db)
        
        # Convert to tensor: (1, n_mels, n_frames) → (1, 1, n_mels, n_frames) for batch
        tensor = torch.from_numpy(mel_norm).float().unsqueeze(0).unsqueeze(0)
        
        print(f"[info] Preprocessed shape: {tensor.shape}")
        return tensor, y_processed, mel_db


def load_model_and_classes(model_path: str):
    """Load trained model and class labels"""
    print(f"[info] Loading model from: {model_path}")
    
    # Load checkpoint
    checkpoint = torch.load(model_path, map_location='cpu')
    
    # Get classes and model info
    classes = checkpoint['classes']
    epoch = checkpoint['epoch']
    val_f1 = checkpoint['val_macro_f1']
    
    print(f"[info] Model from epoch {epoch}, val macro-F1: {val_f1:.4f}")
    print(f"[info] Classes: {classes}")
    
    # Create model and load weights
    model = SmallAudioCNN(num_classes=len(classes))
    model.load_state_dict(checkpoint['model'])
    model.eval()
    
    return model, classes


def predict_audio(model, tensor, classes, show_all=True):
    """Run prediction and display results"""
    with torch.no_grad():
        logits = model(tensor)
        probs = F.softmax(logits, dim=1)
        
    # Get predictions
    probs_np = probs[0].cpu().numpy()  # Remove batch dimension
    top_indices = np.argsort(probs_np)[::-1]  # Sort descending
    
    print("\n" + "="*60)
    print("PREDICTION RESULTS")
    print("="*60)
    
    # Show top 3 predictions
    print("\nTop 3 Predictions:")
    for i in range(min(3, len(classes))):
        idx = top_indices[i]
        class_name = classes[idx]
        confidence = probs_np[idx]
        print(f"  {i+1}. {class_name:<15} : {confidence:.4f} ({confidence*100:.1f}%)")
    
    # Show all classes if requested
    if show_all:
        print(f"\nAll {len(classes)} Class Probabilities:")
        for i, class_name in enumerate(classes):
            confidence = probs_np[i]
            marker = " ⭐" if i == top_indices[0] else ""
            print(f"  {class_name:<15} : {confidence:.4f} ({confidence*100:.1f}%){marker}")
    
    return probs_np, classes


def check_safety_risk(probs_np, classes, threshold=0.60):
    """Phase 5 preview: Check for unsafe classes"""
    unsafe_classes = ["siren", "gun_shot", "glass_breaking"]  # From data.yaml
    
    print(f"\n" + "="*60)
    print("SAFETY RISK ASSESSMENT (Phase 5 Preview)")
    print("="*60)
    
    max_unsafe_prob = 0.0
    detected_unsafe = []
    
    for i, class_name in enumerate(classes):
        if any(unsafe in class_name.lower() for unsafe in ["siren", "gun_shot", "glass"]):
            prob = probs_np[i]
            if prob >= threshold:
                detected_unsafe.append((class_name, prob))
            max_unsafe_prob = max(max_unsafe_prob, prob)
            print(f"  {class_name:<15} : {prob:.4f} {'⚠️  DETECTED' if prob >= threshold else ''}")
    
    # Safety badge decision
    if detected_unsafe:
        print(f"\n🚨 SAFETY BADGE: LIKELY UNSAFE")
        print(f"   Detected: {', '.join([f'{cls}({prob:.3f})' for cls, prob in detected_unsafe])}")
    else:
        print(f"\n✅ SAFETY BADGE: SAFE")
        print(f"   Max unsafe probability: {max_unsafe_prob:.3f} (threshold: {threshold})")
    
    return detected_unsafe


def plot_waveform_and_mel(y_processed, mel_db, output_path=None):
    """Visualize preprocessing results"""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6))
    
    # Waveform
    time = np.linspace(0, 4.0, len(y_processed))
    ax1.plot(time, y_processed)
    ax1.set_title('Processed Waveform (4s @ 16kHz)')
    ax1.set_xlabel('Time (s)')
    ax1.set_ylabel('Amplitude')
    
    # Mel spectrogram
    librosa.display.specshow(mel_db, sr=16000, hop_length=256, 
                            x_axis='time', y_axis='mel', ax=ax2)
    ax2.set_title('Log-Mel Spectrogram (64 mels)')
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"[info] Saved visualization: {output_path}")
    else:
        plt.show()
    
    plt.close()


def main():
    # Default test file
    default_file = "data/UrbanSound8K/audio/fold10/7062-6-0-0.wav"
    
    # Get audio file path
    if len(sys.argv) > 1:
        audio_file = sys.argv[1]
    else:
        audio_file = default_file
        print(f"[info] No audio file specified, using default: {audio_file}")
    
    # Verify file exists
    if not Path(audio_file).exists():
        print(f"[error] Audio file not found: {audio_file}")
        print(f"[info] Make sure you're running from the project root directory")
        return
    
    print(f"[info] Testing model with: {audio_file}")
    
    try:
        # Load model
        model_path = "artifacts/best_model.pt"
        model, classes = load_model_and_classes(model_path)
        
        # Preprocess audio
        preprocessor = AudioPreprocessor()
        tensor, y_processed, mel_db = preprocessor.process_audio_file(audio_file)
        
        # Run prediction
        probs_np, classes = predict_audio(model, tensor, classes)
        
        # Check safety risk (Phase 5 preview)
        unsafe_detected = check_safety_risk(probs_np, classes, threshold=0.60)
        
        # Create visualization
        vis_path = f"test_output_{Path(audio_file).stem}.png"
        plot_waveform_and_mel(y_processed, mel_db, vis_path)
        
        print(f"\n" + "="*60)
        print("TEST COMPLETED SUCCESSFULLY ✅")
        print("="*60)
        
    except Exception as e:
        print(f"[error] Test failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()