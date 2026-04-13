"""
Enhanced Streamlit App with Conversational AI
Phase 6+ Enhancement: Audio Classification + AI Assistant
"""

import streamlit as st
import torch
import torch.nn.functional as F
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
import io
import json
import yaml
from pathlib import Path
from typing import Dict, List, Tuple
import tempfile
import os
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from dotenv import load_dotenv

load_dotenv()

# ─── Email alert configuration ───────────────────────────────────────────────
SMTP_HOST = "smtp.gmail.com"
SMTP_PORT = 587
SMTP_USER = "bevaragowtham02@gmail.com"
SMTP_PASS = "tqqg vuhv rhvh jybp"
MAIL_FROM = "bevaragowtham02@gmail.com"
MAIL_TO   = "saisudheer5020@gmail.com"

# Custom alert content per dangerous sound class
SOUND_ALERT_TEMPLATES = {
    "gun_shot": {
        "subject": "🚨 ALERT: Gunshot Sound Detected!",
        "body": (
            "WARNING: A GUNSHOT sound has been detected in your environment!\n\n"
            "This may indicate a dangerous situation involving firearms.\n\n"
            "Recommended actions:\n"
            "  • Immediately take cover and stay low\n"
            "  • Do NOT approach the source of the sound\n"
            "  • Call emergency services (100 / 112) right away\n"
            "  • Alert others nearby to seek shelter\n\n"
            "Stay safe and wait for authorities to give the all-clear.\n\n"
            "— Environmental Sound Detection System"
        ),
    },
    "siren": {
        "subject": "🚨 ALERT: Siren / Emergency Vehicle Detected!",
        "body": (
            "WARNING: A SIREN sound has been detected near your location!\n\n"
            "This likely indicates emergency vehicles (police, ambulance, or fire brigade) in the vicinity.\n\n"
            "Recommended actions:\n"
            "  • If driving, pull over safely to let the vehicle pass\n"
            "  • Keep roads and emergency paths clear\n"
            "  • Stay alert and follow instructions from emergency personnel\n"
            "  • If you are the person in distress, help is on the way\n\n"
            "— Environmental Sound Detection System"
        ),
    },
    "glass_breaking": {
        "subject": "🚨 ALERT: Glass Breaking Sound Detected!",
        "body": (
            "WARNING: A GLASS BREAKING sound has been detected!\n\n"
            "This could indicate a break-in, accident, or structural damage.\n\n"
            "Recommended actions:\n"
            "  • Do NOT enter the affected area immediately\n"
            "  • Check for signs of forced entry or an intruder\n"
            "  • Call the police (100 / 112) if you suspect a break-in\n"
            "  • If it is an accident, ensure no one is injured and provide first aid if safe\n"
            "  • Secure the area to prevent further injury from broken glass\n\n"
            "— Environmental Sound Detection System"
        ),
    },
}

# Fallback template for any unlisted unsafe class
DEFAULT_ALERT_TEMPLATE = {
    "subject": "🚨 ALERT: Dangerous Sound Detected!",
    "body": (
        "WARNING: A potentially dangerous sound has been detected in your environment!\n\n"
        "Please be aware of your surroundings and take appropriate precautions.\n"
        "If in doubt, contact local emergency services (100 / 112).\n\n"
        "— Environmental Sound Detection System"
    ),
}


def send_alert_email(sound_class: str, confidence: float) -> bool:
    """Send a danger-alert email customised for the detected sound class.

    Returns True on success, False on failure.
    """
    template = SOUND_ALERT_TEMPLATES.get(sound_class, DEFAULT_ALERT_TEMPLATE)

    subject = template["subject"]
    body = (
        f"Detected sound  : {sound_class.replace('_', ' ').title()}\n"
        f"Confidence level: {confidence:.1%}\n\n"
        + template["body"]
    )

    msg = MIMEMultipart()
    msg["From"]    = MAIL_FROM
    msg["To"]      = MAIL_TO
    msg["Subject"] = subject
    msg.attach(MIMEText(body, "plain"))

    try:
        with smtplib.SMTP(SMTP_HOST, SMTP_PORT) as server:
            server.ehlo()
            server.starttls()
            server.login(SMTP_USER, SMTP_PASS)
            server.sendmail(MAIL_FROM, MAIL_TO, msg.as_string())
        return True
    except Exception as exc:
        st.warning(f"Email alert could not be sent: {exc}")
        return False


# ─────────────────────────────────────────────────────────────────────────────

# Import the chat AI system
from chat_ai import add_chat_interface, AudioAnalysisChat

# Set page config first
st.set_page_config(
    page_title="AI-Powered Environmental Sound Detection",
    page_icon="🤖🔊",
    layout="wide"
)

# Import your modules (adjust paths as needed)
from train.model_cnn import SmallAudioCNN

class AudioPreprocessor:
    """Audio preprocessing matching your training pipeline"""
    SAMPLE_RATE = 16000
    CLIP_SECONDS = 4.0
    N_MELS = 64
    WIN_LENGTH = 1024
    HOP_LENGTH = 256
    EPS = 1e-6
    
    def waveform_policy(self, y: np.ndarray, sr: int) -> np.ndarray:
        if sr != self.SAMPLE_RATE:
            y = librosa.resample(y, orig_sr=sr, target_sr=self.SAMPLE_RATE)
        if y.ndim > 1:
            y = np.mean(y, axis=0)
        target_len = int(self.CLIP_SECONDS * self.SAMPLE_RATE)
        if len(y) < target_len:
            y = np.pad(y, (0, target_len - len(y)))
        else:
            y = y[:target_len]
        return y

    def melspec_db(self, y: np.ndarray) -> np.ndarray:
        S = librosa.feature.melspectrogram(
            y=y, sr=self.SAMPLE_RATE, n_mels=self.N_MELS,
            hop_length=self.HOP_LENGTH, win_length=self.WIN_LENGTH,
            window="hann", center=True, power=2.0
        )
        S_db = librosa.power_to_db(S, ref=np.max)
        return S_db

    def per_clip_norm(self, x: np.ndarray) -> np.ndarray:
        mu, sd = float(np.mean(x)), float(np.std(x))
        return (x - mu) / (sd + self.EPS)
    
    def process_audio_file(self, audio_data, sr) -> Tuple[torch.Tensor, np.ndarray, np.ndarray]:
        y_processed = self.waveform_policy(audio_data, sr)
        mel_db = self.melspec_db(y_processed)
        mel_norm = self.per_clip_norm(mel_db)
        tensor = torch.from_numpy(mel_norm).float().unsqueeze(0).unsqueeze(0)
        return tensor, y_processed, mel_db

class RiskAssessment:
    """Simple risk assessment for the app"""
    def __init__(self):
        self.unsafe_labels = ["siren", "gun_shot", "glass_breaking"]
        self.default_threshold = 0.60
        
    def assess_risk(self, predictions: np.ndarray, class_names: List[str], threshold: float = 0.60):
        detected_risks = []
        max_unsafe_prob = 0.0
        
        for i, class_name in enumerate(class_names):
            if class_name in self.unsafe_labels:
                prob = float(predictions[i])
                max_unsafe_prob = max(max_unsafe_prob, prob)
                if prob >= threshold:
                    detected_risks.append((class_name, prob))
        
        is_unsafe = len(detected_risks) > 0
        
        if is_unsafe:
            return {
                "is_unsafe": True,
                "badge_text": "⚠️ Likely Unsafe",
                "badge_color": "red",
                "detected_risks": detected_risks,
                "safety_message": "Potentially dangerous sound detected. Please be aware of your surroundings.",
                "threshold_used": threshold
            }
        else:
            return {
                "is_unsafe": False,
                "badge_text": "✅ Safe",
                "badge_color": "green", 
                "detected_risks": [],
                "safety_message": "",
                "threshold_used": threshold
            }

@st.cache_resource
def load_model():
    """Load the trained model (cached for performance)"""
    try:
        model_path = Path(__file__).parent / "artifacts" / "best_model.pt"
        checkpoint = torch.load(model_path, map_location='cpu')
        
        classes = checkpoint['classes']
        model = SmallAudioCNN(num_classes=len(classes))
        model.load_state_dict(checkpoint['model'])
        model.eval()
        
        return model, classes, checkpoint.get('val_macro_f1', 0.0)
    except Exception as e:
        st.error(f"Failed to load model: {e}")
        return None, None, 0.0

def create_waveform_plot(y, sr=16000):
    """Create waveform visualization"""
    fig, ax = plt.subplots(figsize=(10, 3))
    time = np.linspace(0, len(y)/sr, len(y))
    ax.plot(time, y, color='blue', alpha=0.8)
    ax.set_xlabel('Time (seconds)')
    ax.set_ylabel('Amplitude')
    ax.set_title('Audio Waveform (4 seconds @ 16kHz)')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig

def create_spectrogram_plot(mel_db, sr=16000, hop_length=256):
    """Create mel-spectrogram visualization"""
    fig, ax = plt.subplots(figsize=(10, 4))
    img = librosa.display.specshow(mel_db, sr=sr, hop_length=hop_length, 
                                  x_axis='time', y_axis='mel', ax=ax, cmap='viridis')
    ax.set_title('Log-Mel Spectrogram (64 mel filters)')
    fig.colorbar(img, ax=ax, format='%+2.0f dB')
    plt.tight_layout()
    return fig

def predict_audio(model, tensor, classes):
    """Run prediction on audio tensor"""
    with torch.no_grad():
        logits = model(tensor)
        probs = F.softmax(logits, dim=1)
    return probs[0].cpu().numpy()

def main():
    # Header
    st.title("🤖🔊 AI-Powered Environmental Sound Detection")
    st.markdown("**Enhanced BTech MVP** - Audio Classification + Conversational AI Assistant")
    
    # Gemini API Key input
    api_key = os.getenv("GEMINI_API_KEY", "")
    
    if not api_key:
        st.error("Gemini API key is required for the AI assistant feature.")
        st.stop()
    
    # Load model
    model, classes, val_f1 = load_model()
    
    if model is None:
        st.error("Cannot load model. Please check if artifacts/best_model.pt exists.")
        return
    
    # Sidebar - Model Info & Settings
    with st.sidebar:
        st.header("🎛️ Model Info")
        st.metric("Validation Macro-F1", f"{val_f1:.3f}")
        if classes is not None:
            st.metric("Classes", len(classes))
        
        st.header("⚙️ Settings")
        risk_threshold = st.slider(
            "Risk Detection Threshold",
            min_value=0.4, max_value=0.8, value=0.6, step=0.05,
            help="Confidence threshold for unsafe sound detection"
        )
        
        show_technical = st.checkbox("Show Technical Details", value=False)
        
        st.header("📊 Class List")
        if classes is not None:
            for i, cls in enumerate(classes):
                emoji = "⚠️" if cls in ["siren", "gun_shot"] else "🔊"
                st.write(f"{emoji} {cls}")
        
        # AI Assistant toggle
        st.header("🤖 AI Assistant")
        ai_enabled = st.checkbox("Enable AI Chat", value=True, help="Turn on/off the conversational AI assistant")
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header("🎵 Audio Input")
        
        # Audio upload
        uploaded_file = st.file_uploader(
            "Choose an audio file",
            type=['wav', 'mp3', 'm4a', 'flac'],
            help="Upload audio file (max 10MB, ≤10 seconds recommended)"
        )
        
        # Sample audio selector
        st.subheader("📁 Or try sample audios")
        sample_choice = st.selectbox(
            "Select a demo audio:",
            ["None"] + [
                "Sample Gun Shot", "Sample Siren", "Sample Dog Bark",
                "Sample Car Horn", "Sample Street Music"
            ]
        )
        
        # Process audio input
        audio_data = None
        sr = None
        filename = ""
        
        if uploaded_file is not None:
            # Read uploaded file
            try:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
                    tmp_file.write(uploaded_file.read())
                    tmp_path = tmp_file.name
                
                audio_data, sr = librosa.load(tmp_path, sr=None)
                filename = uploaded_file.name
                os.unlink(tmp_path)  # Clean up temp file
                
                st.success(f"✅ Loaded: {filename}")
                st.audio(uploaded_file.getvalue())
                
            except Exception as e:
                st.error(f"Error loading audio: {e}")
                
        elif sample_choice and sample_choice != "None":
            # For demo purposes, create sample data
            st.info(f"🎵 Demo: {sample_choice}")
            # In a real app, you'd load actual sample files
            if "Gun Shot" in sample_choice:
                audio_data = np.random.randn(32000)
                sr = 16000
                filename = "demo_gun_shot.wav"
            else:
                audio_data = np.random.randn(32000) * 0.1
                sr = 16000
                filename = f"demo_{sample_choice.lower().replace(' ', '_')}.wav"
        
        # Process and predict
        if audio_data is not None and classes is not None:
            st.header("🧠 Analysis Results")
            
            try:
                # Preprocess audio
                preprocessor = AudioPreprocessor()
                tensor, y_processed, mel_db = preprocessor.process_audio_file(audio_data, sr)
                
                # Run prediction
                predictions = predict_audio(model, tensor, classes)
                
                # Risk assessment
                risk_assessor = RiskAssessment()
                risk_result = risk_assessor.assess_risk(predictions, classes, risk_threshold)
                
                # Display results in columns
                pred_col, risk_col = st.columns([3, 2])
                
                with pred_col:
                    st.subheader("🎯 Top Predictions")
                    
                    # Get top 3 predictions
                    top_indices = np.argsort(predictions)[::-1][:3]
                    top_predictions_data = []
                    
                    for i, idx in enumerate(top_indices):
                        confidence = predictions[idx]
                        class_name = classes[idx]
                        
                        top_predictions_data.append({
                            "class": class_name,
                            "confidence": float(confidence),
                            "percentage": float(confidence) * 100,
                            "is_unsafe": class_name in ["siren", "gun_shot"]
                        })
                        
                        # Color code based on confidence
                        if confidence > 0.5:
                            conf_color = "green"
                        elif confidence > 0.2:
                            conf_color = "orange"
                        else:
                            conf_color = "gray"
                        
                        # Mark unsafe classes
                        icon = "⚠️" if class_name in ["siren", "gun_shot"] else "🔊"
                        
                        st.markdown(f"""
                        **{i+1}. {icon} {class_name}**
                        <span style='color: {conf_color}; font-size: 1.2em; font-weight: bold'>
                        {confidence:.1%}
                        </span>
                        """, unsafe_allow_html=True)
                        
                        # Progress bar
                        st.progress(float(confidence))
                
                with risk_col:
                    st.subheader("🛡️ Safety Assessment")
                    
                    # Safety badge
                    badge_color = risk_result["badge_color"]
                    badge_text = risk_result["badge_text"]
                    
                    st.markdown(f"""
                    <div style='
                        padding: 20px;
                        border-radius: 10px;
                        background-color: {"#ffebee" if badge_color == "red" else "#e8f5e8"};
                        border: 2px solid {badge_color};
                        text-align: center;
                        margin: 10px 0;
                    '>
                        <h3 style='color: {badge_color}; margin: 0;'>{badge_text}</h3>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Safety message
                    if risk_result["safety_message"]:
                        st.warning(risk_result["safety_message"])
                    
                    # Show detected risks
                    if risk_result["detected_risks"]:
                        st.subheader("⚠️ Detected Risks")
                        for risk_class, risk_prob in risk_result["detected_risks"]:
                            st.error(f"**{risk_class}**: {risk_prob:.1%} confidence")

                        # ── Send email alert (once per unique detection) ──
                        top_risk_class, top_risk_prob = risk_result["detected_risks"][0]
                        alert_key = f"email_sent_{filename}_{top_risk_class}"
                        if not st.session_state.get(alert_key, False):
                            with st.spinner("Sending alert email…"):
                                success = send_alert_email(top_risk_class, top_risk_prob)
                            if success:
                                st.success(f"📧 Alert email sent to {MAIL_TO} for **{top_risk_class}** detection.")
                                st.session_state[alert_key] = True
                        else:
                            st.info("📧 Alert email already sent for this detection.")
                    
                    st.metric(
                        "Threshold Used",
                        f"{risk_threshold:.2f}",
                        help="Adjust in sidebar to change sensitivity"
                    )
                
                # Store data for AI chat
                if ai_enabled:
                    # Prepare data for AI assistant
                    predictions_data = {"top_predictions": top_predictions_data}
                    audio_info = {"filename": filename, "duration": "4.0"}
                    model_info = {"macro_f1": val_f1}
                    
                    # Set flag for AI context update
                    st.session_state.analysis_updated = True
                    st.session_state.current_predictions = predictions_data
                    st.session_state.current_risk = risk_result
                    st.session_state.current_audio_info = audio_info
                    st.session_state.current_model_info = model_info
                
                # Technical details section
                if show_technical:
                    with st.expander("🔧 Technical Details", expanded=False):
                        tech_col1, tech_col2 = st.columns(2)
                        
                        with tech_col1:
                            st.write("**Audio Info:**")
                            st.write(f"- Original SR: {sr} Hz")
                            st.write(f"- Processed: {len(y_processed)} samples @ 16kHz")
                            st.write(f"- Duration: 4.0 seconds")
                            st.write(f"- Tensor shape: {tensor.shape}")
                        
                        with tech_col2:
                            st.write("**Model Info:**")
                            st.write(f"- Architecture: SmallAudioCNN")
                            st.write(f"- Input: 64 mel filters")
                            if classes is not None:
                                st.write(f"- Classes: {len(classes)}")
                            st.write(f"- Val Macro-F1: {val_f1:.3f}")
                        
                        # All class probabilities
                        st.write("**All Class Probabilities:**")
                        prob_df = {
                            "Class": classes,
                            "Probability": [f"{p:.3f}" for p in predictions],
                            "Percentage": [f"{p:.1%}" for p in predictions]
                        }
                        st.dataframe(prob_df, use_container_width=True)
                
                # Visualizations
                st.header("📈 Audio Visualization")
                
                viz_col1, viz_col2 = st.columns(2)
                
                with viz_col1:
                    st.subheader("Waveform")
                    fig_wave = create_waveform_plot(y_processed)
                    st.pyplot(fig_wave)
                    plt.close(fig_wave)
                
                with viz_col2:
                    st.subheader("Mel-Spectrogram")
                    fig_mel = create_spectrogram_plot(mel_db)
                    st.pyplot(fig_mel)
                    plt.close(fig_mel)
                
            except Exception as e:
                st.error(f"Error during analysis: {e}")
                import traceback
                if show_technical:
                    st.code(traceback.format_exc())
    
    with col2:
        st.header("ℹ️ About")
        st.markdown("""
        This enhanced app combines deep learning audio classification with conversational AI to provide intelligent insights about environmental sounds.
        
        **🆕 New Features:**
        - 🤖 AI-powered conversation assistant
        - 🎯 Contextual explanations
        - 💡 Interactive Q&A about results
        - 🛡️ Intelligent safety recommendations
        
        **Core Features:**
        - Real-time audio classification
        - Safety risk assessment
        - Adjustable sensitivity threshold
        - Visual audio analysis
        
        **Model Performance:**
        - 10 urban sound classes
        - 76% validation macro-F1 score
        - Trained on 6,979 audio samples
        
        **Safety Classes:**
        - 🚨 Siren (emergency vehicles)
        - 🔫 Gun Shot (firearm discharge)
        - 🔊 Other sounds classified as safe
        
        **How to Use:**
        1. Upload audio file or select demo
        2. View predictions and safety assessment
        3. Chat with AI assistant about results
        4. Ask questions about the analysis
        """)

    # AI Assistant Section (moved out of tabs)
    if ai_enabled:
        st.divider()
        if hasattr(st.session_state, 'current_predictions'):
            add_chat_interface(
                st.session_state.current_predictions,
                st.session_state.current_risk,
                st.session_state.current_audio_info,
                st.session_state.current_model_info,
                api_key
            )
        else:
            st.header("💬 AI Analysis Assistant")
            st.info("👆 Analyze an audio file to activate the AI assistant.")
            st.markdown("""
            - **Explain Predictions**: Get detailed explanations of why the model made specific predictions
            - **Safety Guidance**: Receive contextual safety advice based on detected sounds
            - **Technical Insights**: Understand how mel-spectrograms and CNN features work
            """)

if __name__ == "__main__":
    main()