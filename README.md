<div align="center">

# 🔊 Real-Time Environmental Sound Detection

### An End-to-End Deep Learning System for Urban Audio Classification & Safety Alerting

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch)](https://pytorch.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?logo=streamlit)](https://streamlit.io)
[![Dataset](https://img.shields.io/badge/Dataset-UrbanSound8K-green)](https://urbansounddataset.weebly.com/urbansound8k.html)
[![License](https://img.shields.io/badge/Dataset%20License-CC%20BY--NC%204.0-lightgrey)](https://creativecommons.org/licenses/by-nc/4.0/)
[![Model F1](https://img.shields.io/badge/Test%20Macro--F1-79.27%25-brightgreen)]()

<br/>

> **A BTech MVP project** — Upload or record an urban sound, and the system instantly tells you *what* sound it is and whether it poses a **safety risk** (e.g., gunshots, sirens).

<br/>

![Demo Banner](realtime-env-sound-mvp/artifacts/eda/mels/mel_0.png)

</div>

---

## 📖 Table of Contents

1. [What Is This Project?](#-what-is-this-project)
2. [Why Does This Matter?](#-why-does-this-matter)
3. [System Architecture](#-system-architecture)
4. [UML Diagrams](#-uml-diagrams)
5. [Dataset](#-dataset)
6. [Algorithms & Why We Chose Them](#-algorithms--why-we-chose-them)
7. [Core Code Files](#-core-code-files)
8. [Project Structure](#-project-structure)
9. [Installation & Setup](#-installation--setup)
10. [How to Run](#-how-to-run)
11. [Dry Run — Expected Input & Output](#-dry-run--expected-input--output)
12. [Model Performance](#-model-performance)
13. [Configuration Files](#-configuration-files)
14. [Project Roadmap](#-project-roadmap)
15. [Glossary for Beginners](#-glossary-for-beginners)
16. [Dataset Citation & License](#-dataset-citation--license)

---

## 🧠 What Is This Project?

Imagine you are in a smart city. Microphones placed around the city constantly pick up sounds — a dog barking, traffic noise, children playing, or suddenly a **gunshot** or a **police siren**. A computer needs to instantly understand what sound it just heard and decide if it is dangerous.

**That is exactly what this project does.**

We built a system that:

1. **Listens** to an audio clip (WAV, MP3, etc.)
2. **Converts** the sound into a visual fingerprint called a **Mel Spectrogram** (like a picture of sound)
3. **Feeds** that image into a small but powerful **Convolutional Neural Network (CNN)**
4. **Predicts** which of 10 urban sound categories the audio belongs to
5. **Raises an alert** if the sound is potentially unsafe (gunshot, siren)
6. **Explains** the result through a conversational AI assistant (powered by Google Gemini)

---

### The 10 Sound Categories

| # | Sound Class | Safety Status |
|---|-------------|---------------|
| 1 | 🌀 Air Conditioner | ✅ Safe |
| 2 | 📯 Car Horn | ✅ Safe |
| 3 | 👶 Children Playing | ✅ Safe |
| 4 | 🐕 Dog Bark | ✅ Safe |
| 5 | 🔧 Drilling | ✅ Safe |
| 6 | 🚗 Engine Idling | ✅ Safe |
| 7 | 🔫 Gun Shot | 🚨 **Unsafe** |
| 8 | 🔨 Jackhammer | ✅ Safe |
| 9 | 🚨 Siren | 🚨 **Unsafe** |
| 10 | 🎸 Street Music | ✅ Safe |

---

## 💡 Why Does This Matter?

| Use Case | Description |
|----------|-------------|
| **Smart Surveillance** | Automatically detect dangerous sounds without human monitoring |
| **Emergency Response** | Alert authorities the moment a gunshot or distress siren is detected |
| **Accessibility** | Help hearing-impaired people understand their environment |
| **Urban Planning** | Analyze noise patterns in city neighborhoods |
| **Education** | A complete example of end-to-end machine learning for students |

---

## 🏗️ System Architecture

The system is built in **6 layers**, from raw audio to web interface:

```
┌─────────────────────────────────────────────────────────────────┐
│                        USER INTERFACE                           │
│              Streamlit Web App  +  Gemini AI Chat               │
└───────────────────────────┬─────────────────────────────────────┘
                            │
┌───────────────────────────▼─────────────────────────────────────┐
│                      RISK ASSESSMENT                            │
│           Safety Thresholds  +  Badge Generation                │
└───────────────────────────┬─────────────────────────────────────┘
                            │
┌───────────────────────────▼─────────────────────────────────────┐
│                     INFERENCE ENGINE                            │
│           SmallAudioCNN  +  Softmax Predictions                 │
└───────────────────────────┬─────────────────────────────────────┘
                            │
┌───────────────────────────▼─────────────────────────────────────┐
│                   AUDIO PREPROCESSING                           │
│    Resample → Mono → Clip/Pad → Mel Spectrogram → Normalize     │
└───────────────────────────┬─────────────────────────────────────┘
                            │
┌───────────────────────────▼─────────────────────────────────────┐
│                     TRAINED MODEL                               │
│         best_model.pt  (PyTorch checkpoint, val F1=76%)         │
└───────────────────────────┬─────────────────────────────────────┘
                            │
┌───────────────────────────▼─────────────────────────────────────┐
│                    TRAINING PIPELINE                            │
│        UrbanSound8K Dataset  →  DataLoader  →  CNN Training     │
└─────────────────────────────────────────────────────────────────┘
```

---

## 📐 UML Diagrams

> All diagrams use [Mermaid](https://mermaid.js.org/) syntax which renders automatically on GitHub.

---

### Diagram 1 — Use Case Diagram

> *Who uses the system and what they can do.*

```mermaid
flowchart TD
    User(["👤 End User"])
    Admin(["🛠️ Developer / Admin"])

    UC1["Upload Audio File"]
    UC2["Select Sample Audio"]
    UC3["View Waveform & Mel Spectrogram"]
    UC4["Get Sound Classification"]
    UC5["Get Safety Badge (Safe / Unsafe)"]
    UC6["Adjust Risk Threshold"]
    UC7["Chat with AI Assistant"]
    UC8["View Technical Details"]

    UC9["Run Training Script"]
    UC10["Run EDA Notebooks"]
    UC11["Configure Thresholds & Policies"]
    UC12["Evaluate Model (Test Metrics)"]

    User --> UC1
    User --> UC2
    User --> UC3
    User --> UC4
    User --> UC5
    User --> UC6
    User --> UC7
    User --> UC8

    Admin --> UC9
    Admin --> UC10
    Admin --> UC11
    Admin --> UC12
```

---

### Diagram 2 — System Component Diagram

> *All software components and how they connect.*

```mermaid
graph TB
    subgraph Frontend["🖥️ Frontend  (Streamlit)"]
        UI["main.py\nWeb Interface"]
        CHAT["chat_ai.py\nAI Chat Assistant"]
    end

    subgraph Config["⚙️ Configuration Layer"]
        CLS["classes.json\n10 Class Names"]
        DY["data.yaml\nPreprocessing Policy"]
        TH["thresholds.yaml\nSafety Thresholds"]
        RA["risk_assessment.py\nRisk Logic"]
    end

    subgraph Model["🧠 Model Layer"]
        CNN["model_cnn.py\nSmallAudioCNN"]
        CKPT["best_model.pt\nTrained Weights"]
    end

    subgraph Training["🏋️ Training Pipeline"]
        DS["dataset.py\nUrbanSound8K Loader"]
        TR["train.py\nTraining Loop"]
        TST["test_model.py\nEvaluation"]
    end

    subgraph Data["💾 Data Layer"]
        RAW["data/fold1-10/\nAudio WAV Files"]
        META["UrbanSound8K.csv\nMetadata"]
    end

    subgraph Artifacts["📦 Artifacts"]
        METRICS["metrics_val.json\nmetrics_test.json"]
        LOG["training_log.csv"]
        PLOTS["Confusion Matrix PNGs"]
    end

    UI --> CHAT
    UI --> RA
    UI --> CNN
    UI --> CKPT
    RA --> TH
    RA --> CLS
    CNN --> CKPT
    TR --> DS
    TR --> CNN
    TR --> CKPT
    TR --> METRICS
    TR --> LOG
    DS --> RAW
    DS --> META
    DS --> DY
    TST --> CNN
    TST --> CKPT
    TST --> PLOTS
```

---

### Diagram 3 — Class Diagram

> *The main Python classes and their relationships.*

```mermaid
classDiagram
    class SmallAudioCNN {
        +num_classes : int
        +features : Sequential
        +pool : AdaptiveAvgPool2d
        +classifier : Sequential
        +forward(x: Tensor) Tensor
    }

    class UrbanSound8KDataset {
        +metadata : DataFrame
        +data_root : Path
        +config : dict
        +class_to_idx : dict
        +__len__() int
        +__getitem__(idx) Tuple
        -_load_audio(path) Tensor
        -_preprocess(waveform, sr) Tensor
    }

    class CombinedDataset {
        +datasets : List
        +__len__() int
        +__getitem__(idx) Tuple
    }

    class RiskAssessment {
        +config : dict
        +unsafe_labels : List
        +threshold : float
        +assess(probs, classes) dict
        +get_badge(result) str
        +get_safety_tips(label) str
    }

    class AudioAnalysisChat {
        +model : GenerativeModel
        +history : List
        +context : dict
        +chat(message) str
        +set_audio_context(prediction, probs) void
        +reset() void
    }

    class AudioPreprocessor {
        +sample_rate : int
        +clip_seconds : float
        +n_mels : int
        +hop_length : int
        +win_length : int
        +process(file_path) Tensor
        -resample(waveform, orig_sr) Tensor
        -to_mono(waveform) Tensor
        -pad_or_clip(waveform) Tensor
        -mel_spectrogram(waveform) Tensor
        -normalize(mel) Tensor
    }

    UrbanSound8KDataset --> AudioPreprocessor : uses
    CombinedDataset --> UrbanSound8KDataset : contains
    SmallAudioCNN --> AudioPreprocessor : input from
    RiskAssessment --> SmallAudioCNN : reads output of
    AudioAnalysisChat --> RiskAssessment : reads result from
```

---

### Diagram 4 — Sequence Diagram (Inference Flow)

> *What happens step-by-step when a user uploads audio.*

```mermaid
sequenceDiagram
    actor User
    participant UI as Streamlit App<br/>(main.py)
    participant Pre as Audio Preprocessor
    participant CNN as SmallAudioCNN
    participant Risk as RiskAssessment
    participant AI as Gemini AI Chat

    User->>UI: Upload audio file (WAV/MP3)
    UI->>Pre: send raw audio bytes
    Pre->>Pre: Resample to 16,000 Hz
    Pre->>Pre: Convert to Mono
    Pre->>Pre: Pad / Clip to 4 seconds
    Pre->>Pre: Compute Mel Spectrogram (64×251)
    Pre->>Pre: Normalize per-clip
    Pre-->>UI: return tensor [1, 64, 251]
    UI->>CNN: forward(tensor)
    CNN->>CNN: 4× Conv+BN+ReLU+Pool
    CNN->>CNN: AdaptiveAvgPool → Flatten
    CNN->>CNN: Dropout → Linear(256→10)
    CNN-->>UI: raw logits [10]
    UI->>UI: Softmax → probabilities [10]
    UI->>Risk: assess(probs, class_names)
    Risk->>Risk: check unsafe labels vs threshold
    Risk-->>UI: safety badge + tips
    UI->>User: Show waveform, mel-spec,<br/>top-3 predictions, safety badge
    User->>AI: "Why is this a gunshot?"
    AI->>AI: Build context (prediction + probs)
    AI-->>User: Conversational explanation
```

---

### Diagram 5 — Activity Diagram (Training Pipeline)

> *The full machine learning training workflow.*

```mermaid
flowchart TD
    A([▶ Start Training]) --> B[Load data.yaml config]
    B --> C[Read UrbanSound8K.csv metadata]
    C --> D[Create Train Dataset\nFolds 1–8]
    D --> E[Create Val Dataset\nFold 9]
    E --> F[Create Test Dataset\nFold 10]
    F --> G[Compute Class Weights\ninverse frequency]
    G --> H[Build SmallAudioCNN\nnum_classes=10]
    H --> I[Setup Adam Optimizer\nlr=3e-4, wd=1e-4]
    I --> J[Setup CrossEntropyLoss\nwith class weights]
    J --> K{Epoch ≤ 25?}

    K -->|Yes| L[Train on Batches of 32\nwith AMP mixed precision]
    L --> M[Validate on Fold 9]
    M --> N[Compute val accuracy\n& macro-F1 score]
    N --> O{val macro-F1\n> best so far?}
    O -->|Yes| P[Save best_model.pt\nreset patience counter]
    O -->|No| Q[Increment patience counter]
    P --> R{Patience ≥ 5?}
    Q --> R
    R -->|No| K
    R -->|Yes| S[Early Stop]

    K -->|No — 25 epochs done| S
    S --> T[Load best_model.pt]
    T --> U[Evaluate on Test Fold 10\nOne-time final evaluation]
    U --> V[Save metrics_test.json\nPlot confusion matrix]
    V --> W([✅ Training Complete])
```

---

### Diagram 6 — Data Flow Diagram

> *How data is transformed at each stage.*

```mermaid
flowchart LR
    subgraph Input["📥 Raw Input"]
        A1["Audio File\n.wav / .mp3\nAny sample rate\nStereo or Mono"]
    end

    subgraph Stage1["Stage 1: Standardize"]
        B1["Resample\n→ 16,000 Hz"]
        B2["Mix to Mono\n→ 1 channel"]
    end

    subgraph Stage2["Stage 2: Normalize Length"]
        C1["Clip if > 4s\nPad zeros if < 4s\n→ exactly 64,000 samples"]
    end

    subgraph Stage3["Stage 3: Feature Extraction"]
        D1["STFT\nShort-Time Fourier Transform\nwindow=1024, hop=256"]
        D2["Mel Filter Bank\n64 frequency bins\n→ shape: 64 × 251"]
        D3["Power to dB\nlog scale conversion"]
        D4["Per-clip Normalize\n(x - mean) / std"]
    end

    subgraph Stage4["Stage 4: CNN Inference"]
        E1["Conv Block 1\n1→32 channels"]
        E2["Conv Block 2\n32→64 channels"]
        E3["Conv Block 3\n64→128 channels"]
        E4["Conv Block 4\n128→256 channels"]
        E5["Global Pool\n→ 256-dim vector"]
        E6["Classifier\n→ 10 logits"]
        E7["Softmax\n→ 10 probabilities"]
    end

    subgraph Output["📤 Output"]
        F1["Top Prediction\ne.g. gun_shot 94.2%"]
        F2["Safety Badge\n🚨 Likely Unsafe"]
        F3["All 10 class\nprobabilities"]
    end

    A1 --> B1 --> B2 --> C1 --> D1 --> D2 --> D3 --> D4
    D4 --> E1 --> E2 --> E3 --> E4 --> E5 --> E6 --> E7
    E7 --> F1
    E7 --> F2
    E7 --> F3
```

---

### Diagram 7 — Deployment Architecture Diagram

> *How the app runs on a machine.*

```mermaid
graph TB
    subgraph UserDevice["👤 User's Browser"]
        BR["Web Browser\nlocalhost:8501"]
    end

    subgraph Server["💻 Local Machine / Studio"]
        subgraph StreamlitServer["Streamlit Server"]
            SL["streamlit run main.py"]
        end

        subgraph AppLayer["Application Layer"]
            MA["main.py\nOrchestrator"]
            CH["chat_ai.py\nAI Handler"]
            RA2["risk_assessment.py\nSafety Engine"]
        end

        subgraph MLLayer["ML Inference Layer"]
            MC["model_cnn.py\nCNN Definition"]
            MP["best_model.pt\nPre-trained Weights"]
            LB["librosa\nAudio Processing"]
            PT["PyTorch\nInference Engine"]
        end

        subgraph ConfigLayer["Config Layer"]
            CF1["data.yaml"]
            CF2["thresholds.yaml"]
            CF3["classes.json"]
        end
    end

    subgraph Cloud["☁️ External Cloud API"]
        GM["Google Gemini API\nConversational AI"]
    end

    BR <-->|"HTTP"| SL
    SL --> MA
    MA --> CH
    MA --> RA2
    MA --> MC
    MA --> LB
    MC --> MP
    MC --> PT
    RA2 --> CF2
    MA --> CF1
    MA --> CF3
    CH <-->|"HTTPS API Call"| GM
```

---

## 📊 Dataset

### UrbanSound8K

| Property | Details |
|----------|---------|
| **Name** | UrbanSound8K |
| **Authors** | Salamon, Jacoby, Bello (NYU, 2014) |
| **Size** | 8,732 labeled audio clips |
| **Duration** | 0.05s to 4.04s per clip (median: 4.0s) |
| **Sample Rate** | Primarily 44,100 Hz |
| **Audio Format** | WAV files |
| **Classes** | 10 urban sound categories |
| **Organization** | 10 pre-defined folds (for cross-validation) |
| **License** | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) (non-commercial) |
| **Download** | [urbansounddataset.weebly.com](https://urbansounddataset.weebly.com/urbansound8k.html) |

### Why UrbanSound8K?

- It is the **standard benchmark** for urban audio classification research
- It comes with **pre-made 10 folds** for proper cross-validation (no data leakage)
- It is **diverse** — recorded from real city environments worldwide
- It has **class imbalance** (real-world challenge) — ideal for learning robust training techniques

### Dataset Split Used

| Split | Folds | Samples | Purpose |
|-------|-------|---------|---------|
| **Train** | 1 – 8 | ~6,979 | Model training |
| **Validation** | 9 | ~876 | Hyperparameter tuning & early stopping |
| **Test** | 10 | ~877 | Final one-time evaluation |

---

## ⚙️ Algorithms & Why We Chose Them

### 1. Mel Spectrogram (Audio Feature Extraction)

**What it is:** A Mel Spectrogram converts a raw audio waveform into a 2D image that shows how sound frequencies change over time — but on a scale that matches *human hearing* (the "Mel" scale).

**Why we used it:**
- Sound is hard to process as a raw waveform (millions of numbers per second)
- A mel spectrogram compresses audio into a compact **64 × 251 image**
- CNNs are excellent at finding patterns in images — so we treat sound *as an image*
- The Mel scale emphasizes frequencies humans (and microphones) care about most

```
Raw Audio (64,000 numbers) → Mel Spectrogram (64 × 251 = 16,064 numbers)
                                                         ↓
                                              ~4× smaller, richer features
```

---

### 2. Convolutional Neural Network (SmallAudioCNN)

**What it is:** A CNN is a type of neural network designed to find **local patterns** in data arranged in a grid (like images). Each "Conv layer" acts like a sliding filter that detects edges, textures, or frequency patterns.

**Why we used it:**
- Mel spectrograms are 2D grids — perfect for CNNs
- CNNs automatically learn *which frequency patterns* distinguish a dog bark from a gunshot
- Our model is deliberately **small** (~173,000 parameters) so it runs fast on a laptop CPU
- Proven architecture used in academic audio classification since 2014

**Architecture Summary:**

```
Input Mel Spectrogram: [1 channel, 64 frequencies, 251 time-steps]
      │
      ▼
┌─────────────────────────────────┐
│ Conv2D(1→32)  BatchNorm  ReLU   │ ← Detects basic frequency edges
│ MaxPool(2×2) → shape: 32×32×125 │
├─────────────────────────────────┤
│ Conv2D(32→64) BatchNorm  ReLU   │ ← Detects frequency combinations
│ MaxPool(2×2) → shape: 64×16×62  │
├─────────────────────────────────┤
│ Conv2D(64→128) BatchNorm ReLU   │ ← Detects temporal patterns
│ MaxPool(2×2) → shape: 128×8×31  │
├─────────────────────────────────┤
│ Conv2D(128→256) BatchNorm ReLU  │ ← High-level sound features
│ AdaptiveAvgPool → shape: 256×1×1│
├─────────────────────────────────┤
│ Flatten → 256 features          │
│ Dropout(0.3)                    │ ← Prevents overfitting
│ Linear(256 → 10)                │ ← One score per sound class
└─────────────────────────────────┘
      │
      ▼
Softmax → 10 probabilities (must sum to 1.0)
```

---

### 3. Adam Optimizer

**What it is:** Adam is an algorithm that adjusts the model's internal numbers (weights) after each training batch to reduce prediction errors.

**Why we used it:**
- Adapts its learning rate **per parameter** — converges faster than plain SGD
- Works well with audio data (sparse, varied frequency patterns)
- Standard choice for CNN training in research and industry
- Settings: learning rate = 0.0003, weight decay = 0.0001

---

### 4. Cross-Entropy Loss with Class Weights

**What it is:** Cross-Entropy measures how wrong the model's probability prediction is. Class weights penalize mistakes on **rare classes** more than mistakes on common classes.

**Why we used it:**
- UrbanSound8K has unequal class sizes (e.g., more engine idling clips than gunshots)
- Without class weights, the model would ignore rare classes
- Inverse-frequency weighting ensures every class gets fair attention during training

---

### 5. Early Stopping (Patience = 5)

**What it is:** We stop training automatically when performance on the validation set stops improving for 5 consecutive epochs. The best model checkpoint is saved.

**Why we used it:**
- Prevents **overfitting** (memorizing training data instead of learning real patterns)
- Saves compute time
- Guarantees the saved model is the best-performing one, not just the last one

---

### 6. Automatic Mixed Precision (AMP)

**What it is:** Trains using 16-bit floating point numbers instead of 32-bit where safe, and 32-bit where accuracy matters.

**Why we used it:**
- **2× faster training** on GPU
- **50% less GPU memory** used
- Zero accuracy loss with modern hardware

---

### 7. Macro-F1 Score (Evaluation Metric)

**What it is:** F1 score balances precision and recall. "Macro" averages equally across all classes regardless of size.

**Why we used it:**
- Accuracy alone is misleading with imbalanced classes
- Macro-F1 gives every class (rare or common) equal weight
- Standard metric in audio classification papers for fair comparison

---

## 📁 Core Code Files

| File | Location | What It Does |
|------|----------|---------------|
| `model_cnn.py` | `train/model_cnn.py` | Defines the SmallAudioCNN neural network architecture |
| `dataset.py` | `train/dataset.py` | Loads UrbanSound8K audio files, applies preprocessing, returns tensors |
| `train.py` | `train/train.py` | Full training loop: optimizer, loss, early stopping, saves best model |
| `test_model.py` | `train/test_model.py` | Loads trained model, runs inference, generates confusion matrix |
| `main.py` | `realtime-env-sound-mvp/main.py` | Streamlit web app: upload → preprocess → predict → display |
| `chat_ai.py` | `realtime-env-sound-mvp/chat_ai.py` | Connects to Google Gemini API for AI-powered audio explanation |
| `risk_assessment.py` | `configs/risk_assessment.py` | Determines if a sound is safe or unsafe based on configured thresholds |
| `01_eda.py` | `notebooks/01_eda.py` | Explores dataset: class counts, durations, sample rates, mel samples |
| `02_policy_preview.py` | `notebooks/02_policy_preview.py` | Visualizes preprocessing pipeline: waveforms → mel spectrograms |

---

## 📂 Project Structure

```
realtime-env-sound-mvp/
│
├── 📄 main.py                     # Streamlit web application (entry point)
├── 📄 chat_ai.py                  # Gemini AI conversational assistant
│
├── 📁 train/
│   ├── 📄 model_cnn.py            # SmallAudioCNN architecture
│   ├── 📄 dataset.py              # Data loader for UrbanSound8K
│   ├── 📄 train.py                # Training script
│   └── 📄 test_model.py           # Inference and evaluation
│
├── 📁 configs/
│   ├── 📄 classes.json            # List of 10 class names
│   ├── 📄 data.yaml               # Locked preprocessing parameters
│   ├── 📄 thresholds.yaml         # Safety risk thresholds and tips
│   └── 📄 risk_assessment.py      # Safety classification logic
│
├── 📁 notebooks/
│   ├── 📄 01_eda.py               # Exploratory Data Analysis
│   └── 📄 02_policy_preview.py    # Preprocessing policy visualization
│
├── 📁 docs/
│   ├── 📄 charter.md              # Project scope and goals
│   ├── 📄 dataset.md              # Dataset details
│   └── 📄 audio_policy.md        # Preprocessing pipeline documentation
│
├── 📁 artifacts/
│   ├── 🧠 best_model.pt           # Trained model weights (PyTorch)
│   ├── 📄 label_map.json          # Class index to name mapping
│   ├── 📄 metrics_val.json        # Validation metrics
│   ├── 📄 metrics_test.json       # Test metrics (final)
│   ├── 📄 training_log.csv        # Epoch-by-epoch training history
│   ├── 🖼️ fig_confusion_matrix_val.png
│   ├── 🖼️ fig_confusion_matrix_test.png
│   └── 📁 eda/                    # EDA visualizations & mel spectrogram samples
│
data/
├── 📄 UrbanSound8K.csv            # Dataset metadata (8,732 rows)
├── 📁 fold1/ … fold10/            # Audio WAV files
└── 📦 urbansound8k.zip            # Original dataset archive

requirements.txt                   # Python dependencies
```

---

## 🛠️ Installation & Setup

### Prerequisites

- Python 3.8 or higher
- pip package manager
- ~8 GB disk space for the dataset
- (Optional) CUDA-compatible GPU for faster training

### Step 1 — Clone the Repository

```bash
git clone https://github.com/<your-username>/realtime-env-sound-detection.git
cd realtime-env-sound-detection
```

### Step 2 — Create a Virtual Environment

```bash
# Create environment
python -m venv venv

# Activate on Linux/Mac
source venv/bin/activate

# Activate on Windows
venv\Scripts\activate
```

### Step 3 — Install Dependencies

```bash
pip install -r requirements.txt
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install streamlit scikit-learn google-generativeai pyyaml
```

### Step 4 — Download the Dataset

Download UrbanSound8K from the official source:
- Go to: https://urbansounddataset.weebly.com/urbansound8k.html
- Fill in the request form to get the download link
- Extract the ZIP into the `data/` folder

Expected structure after extraction:
```
data/
├── UrbanSound8K.csv
├── fold1/  fold2/  ... fold10/
```

### Step 5 — (Optional) Set Gemini API Key

The AI chat assistant requires a Google Gemini API key. Create a `.env` file inside `realtime-env-sound-mvp/`:

```bash
# realtime-env-sound-mvp/.env
GEMINI_API_KEY=your_api_key_here
```

> Get a free API key at: https://aistudio.google.com/app/apikey

> The `.env` file is already listed in `.gitignore` — your key will never be accidentally committed.

---

## ▶️ How to Run

### Option A — Run the Web App (Recommended for Beginners)

> ⚡ The trained model `best_model.pt` is already included. You can skip training.

```bash
cd realtime-env-sound-mvp
streamlit run main.py
```

Open your browser at **http://localhost:8501**

---

### Option B — Run Exploratory Data Analysis

```bash
cd realtime-env-sound-mvp
python -m notebooks.01_eda
python -m notebooks.02_policy_preview
```

Outputs are saved in `artifacts/eda/`.

---

### Option C — Train the Model from Scratch

```bash
cd realtime-env-sound-mvp
python train/train.py
```

This will:
1. Load all audio from `data/fold1` through `fold8`
2. Train SmallAudioCNN for up to 25 epochs
3. Validate on `fold9` after each epoch
4. Save the best model to `artifacts/best_model.pt`
5. Log all metrics to `artifacts/training_log.csv`

> ⏱️ Training takes approximately 30–60 minutes on a CPU, 10–15 minutes on a GPU.

---

### Option D — Test the Model on a Single File

```bash
cd realtime-env-sound-mvp
python train/test_model.py /path/to/your/audio.wav
```

---

## 🧪 Dry Run — Expected Input & Output

### Input

Upload or provide any audio file in these formats:
- `.wav`, `.mp3`, `.m4a`, `.flac`
- Duration: any (will be padded/clipped to 4 seconds)
- Sample Rate: any (will be resampled to 16,000 Hz)
- Channels: mono or stereo (will be converted to mono)

**Example dry-run input:** A 3-second WAV recording of a police siren.

---

### What Happens Inside (Step by Step)

```
1. Read audio file
   Input:  siren.wav (3s, 44,100 Hz, stereo)

2. Resample
   Before: 44,100 Hz × 3s = 132,300 samples
   After:  16,000 Hz × 3s = 48,000 samples

3. Mix to Mono
   Before: 2 channels (left + right)
   After:  1 channel (averaged)

4. Pad to 4 seconds
   Before: 48,000 samples
   After:  64,000 samples (zeros appended)

5. Mel Spectrogram
   Shape:  [1, 64, 251]   ← 1 channel, 64 frequency bins, 251 time steps

6. Normalize
   Mean:  ~-30 dB  →  0.0
   Std:   ~15 dB   →  1.0
   Shape: [1, 64, 251] (same shape, normalized values)

7. CNN Inference
   Input:  tensor shape [1, 1, 64, 251]
   Output: tensor shape [1, 10]  ← raw scores for 10 classes

8. Softmax
   Output: [0.01, 0.02, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.89, 0.02]
                                                                  ^^^^
                                                              siren = 89%
```

---

### Expected Output (Web App)

```
┌─────────────────────────────────────────────────────┐
│  🎵 Waveform Plot                                   │
│  [visual: 4-second audio wave]                      │
│                                                     │
│  🔥 Mel Spectrogram                                 │
│  [visual: colorful 64×251 frequency heatmap]        │
│                                                     │
│  📊 Top Predictions                                 │
│  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━     │
│  🥇 siren           ████████████████ 89.4%         │
│  🥈 car_horn        ██               6.1%           │
│  🥉 engine_idling   █                2.8%           │
│                                                     │
│  🚨 SAFETY ALERT: Likely Unsafe                     │
│  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━     │
│  ⚠️  Detected Risk: siren (89.4%)                   │
│  💡 Tip: This could indicate an emergency vehicle.  │
│      Move to the side of the road if driving.       │
│                                                     │
│  🤖 AI Assistant                                    │
│  "The model detected a siren with high confidence.  │
│   Sirens are used by emergency vehicles. Would you  │
│   like to know how the model distinguished it from  │
│   similar sounds like car horns?"                   │
└─────────────────────────────────────────────────────┘
```

### Expected Output (Command Line — `test_model.py`)

```
Loading model from artifacts/best_model.pt...
Model loaded. Best val macro-F1: 0.7608 (epoch 23)

Processing: siren_test.wav
  Sample rate: 44100 Hz → resampled to 16000 Hz
  Channels: 2 → mono
  Duration: 3.00s → padded to 4.00s
  Mel shape: torch.Size([1, 64, 251])

Predictions:
  siren          : 89.4% ████████████████████
  car_horn       :  6.1% █████
  engine_idling  :  2.8% ██
  drilling       :  0.7% ▌
  jackhammer     :  0.5% ▌
  ...

Top Prediction: siren (89.4%)
Safety Status:  🚨 LIKELY UNSAFE
Detected Risk:  siren exceeded threshold (0.894 > 0.600)
```

---

## 📈 Model Performance

| Metric | Validation (Fold 9) | Test (Fold 10) |
|--------|--------------------:|---------------:|
| **Accuracy** | 74.75% | **78.38%** |
| **Macro-F1** | 0.7608 | **0.7927** |
| **Best Epoch** | 23 / 25 | — |
| **Stopped Early** | No (ran full 25) | — |

### Training Progress

The model was trained for 25 epochs. Key observations:
- Validation accuracy steadily improved from ~40% (epoch 1) to ~75% (epoch 23)
- Class weighting helped the model learn rare classes (gun_shot, car_horn)
- Test performance (78.38%) exceeded validation (74.75%), indicating no overfitting

---

## 🔧 Configuration Files

### `configs/data.yaml` — Preprocessing Settings (Locked)

```yaml
sample_rate: 16000        # All audio resampled to 16 kHz
clip_seconds: 4.0         # Fixed clip length in seconds
n_mels: 64                # Number of mel frequency bins
win_length: 1024          # FFT window size in samples
hop_length: 256           # Step size between windows
mono: true                # Convert stereo to mono
normalize: true           # Per-clip mean/std normalization
unsafe_labels:            # Classes that trigger safety alerts
  - siren
  - gun_shot
  - glass_break
```

### `configs/thresholds.yaml` — Safety Settings

```yaml
risk_threshold_default: 0.60    # Minimum confidence to trigger alert
risk_threshold_range:
  min: 0.40
  max: 0.80
  step: 0.05
```

> You can adjust the threshold in the web app using a live slider.

---

## 🗺️ Project Roadmap

```
Phase 0  ✅  Repository & admin setup
Phase 1  ✅  Exploratory Data Analysis (EDA)
Phase 2  ✅  Audio preprocessing policy (locked)
Phase 3  ✅  Model architecture design
Phase 4  ✅  Model training & selection (best_model.pt)
Phase 5  ✅  Risk threshold configuration
Phase 6  ✅  Streamlit web app + AI chat assistant
Phase 7  🔄  Packaging & containerization
Phase 8  🔄  System testing & demo preparation
Phase 9  📋  Final report
```

---

## 📚 Glossary for Beginners

| Term | Plain English Explanation |
|------|--------------------------|
| **CNN** | Convolutional Neural Network — a type of AI that finds patterns in images (we treat audio as an image) |
| **Mel Spectrogram** | A picture of sound showing how different frequencies change over time, scaled to match human hearing |
| **Training** | Showing the AI thousands of labeled examples so it learns to recognize patterns |
| **Epoch** | One complete pass through all training data |
| **Loss** | A score measuring how wrong the AI's predictions are (lower = better) |
| **Overfitting** | When AI memorizes training examples instead of learning general rules |
| **F1 Score** | A balanced measure of accuracy that accounts for class imbalance (0–1, higher = better) |
| **Softmax** | Converts raw model scores into probabilities that sum to 100% |
| **Batch Size** | Number of audio clips processed together before updating model weights |
| **Early Stopping** | Automatically stop training when the model stops improving |
| **Adam** | A smart algorithm that adjusts how quickly the model learns from each mistake |
| **Dropout** | Randomly turning off neurons during training to prevent overfitting |
| **BatchNorm** | Normalizing layer outputs so training is more stable and fast |
| **ResampleRate** | Converting audio from one speed (Hz) to another for consistency |
| **Inference** | Running a trained model on new data to get predictions |
| **Fold** | A pre-split portion of the dataset used for cross-validation |
| **Cross-Validation** | Using different data portions for training/testing to get reliable accuracy estimates |
| **AMP** | Automatic Mixed Precision — speeds up training by using 16-bit numbers where safe |

---

## 📜 Dataset Citation & License

If you use UrbanSound8K in your work, please cite:

```bibtex
@inproceedings{salamon2014dataset,
  title     = {A Dataset and Taxonomy for Urban Sound Research},
  author    = {Salamon, Justin and Jacoby, Christopher and Bello, Juan Pablo},
  booktitle = {22nd ACM International Conference on Multimedia},
  pages     = {1041--1044},
  year      = {2014},
  organization = {ACM}
}
```

**Dataset License:** [Creative Commons Attribution Non-Commercial 4.0 (CC BY-NC 4.0)](https://creativecommons.org/licenses/by-nc/4.0/)
- ✅ Free for academic and personal use
- ❌ Commercial use requires explicit permission from the authors

---

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature-name`
3. Commit your changes: `git commit -m "Add some feature"`
4. Push to the branch: `git push origin feature/your-feature-name`
5. Open a Pull Request

---

## ⚠️ Known Limitations

- The model was trained only on **UrbanSound8K** — it may not generalize well to non-urban sounds
- `glass_break` is listed as unsafe in config but is **not** in the 10 training classes (future extension)
- The Gemini AI assistant requires an **active internet connection** and API key
- Very short audio clips (< 0.1s) may produce unreliable predictions due to extreme zero-padding

---

## 📬 Contact

Built as a BTech MVP project.

For questions or feedback, please open a [GitHub Issue](../../issues).

---

<div align="center">

**Made with PyTorch · librosa · Streamlit · Google Gemini**

</div>
