
"""
Bird Song Classifier — Streamlit Web App
==========================================
HOW TO RUN IN GOOGLE COLAB:
  CELL A — Install & write this file:
    %%writefile streamlit_app.py
    (paste entire contents of this file)

  CELL B — Install & launch:
    !pip install streamlit pyngrok --quiet
    from pyngrok import ngrok
    import subprocess, time
    proc = subprocess.Popen(["streamlit", "run", "streamlit_app.py",
                             "--server.port", "8501",
                             "--server.headless", "true"])
    time.sleep(3)
    public_url = ngrok.connect(8501)
    print("🌐 Open your app at:", public_url)

HOW TO RUN LOCALLY:
    pip install streamlit librosa joblib scikit-learn
    streamlit run streamlit_app.py
"""

import streamlit as st
import numpy as np
import librosa
import librosa.display
import joblib
import matplotlib.pyplot as plt
import io
import os
import tempfile

# ──────────────────────────────────────────────
# Page Configuration
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="🐦 Bird Song Classifier",
    page_icon="🐦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────
# Custom CSS — Clean, Nature-Themed Design
# ──────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display&family=DM+Sans:wght@400;500&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }
    .main-title {
        font-family: 'DM Serif Display', serif;
        font-size: 3rem;
        color: #1a3c2e;
        text-align: center;
        margin-bottom: 0.2rem;
    }
    .subtitle {
        text-align: center;
        color: #5a8a6e;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
    .prediction-box {
        background: linear-gradient(135deg, #1a3c2e 0%, #2d6a4f 100%);
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
        color: white;
        margin: 1rem 0;
    }
    .prediction-title {
        font-size: 0.9rem;
        text-transform: uppercase;
        letter-spacing: 2px;
        opacity: 0.8;
    }
    .prediction-species {
        font-family: 'DM Serif Display', serif;
        font-size: 2.5rem;
        margin: 0.5rem 0;
    }
    .prediction-confidence {
        font-size: 1.1rem;
        opacity: 0.9;
    }
    .prob-bar-label {
        font-size: 0.85rem;
        color: #1a3c2e;
        font-weight: 500;
    }
    .stProgress > div > div > div {
        background-color: #2d6a4f;
    }
    .info-card {
        background: #f0f7f4;
        border-left: 4px solid #2d6a4f;
        border-radius: 8px;
        padding: 1rem 1.2rem;
        margin: 0.5rem 0;
    }
    div[data-testid="stFileUploader"] {
        border: 2px dashed #2d6a4f;
        border-radius: 12px;
        padding: 1rem;
    }
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────
# Load Model & Encoder (cached so it only loads once)
# ──────────────────────────────────────────────
@st.cache_resource
def load_model():
    """
    Load the trained Random Forest model and Label Encoder.
    @st.cache_resource means this only runs ONCE — not on every interaction.
    """
    model_path   = "bird_model.joblib"
    encoder_path = "label_encoder.joblib"

    if not os.path.exists(model_path) or not os.path.exists(encoder_path):
        return None, None

    clf = joblib.load(model_path)
    le  = joblib.load(encoder_path)
    return clf, le

clf, le = load_model()


# ──────────────────────────────────────────────
# Feature Extraction (same function as training!)
# IMPORTANT: This must be IDENTICAL to what was used in training.
# ──────────────────────────────────────────────
def extract_features(audio_bytes, n_mfcc=40, duration=3.0, sr=22050):
    """Extract the same features we used during training."""
    try:
        # Load from bytes (uploaded file)
        y, _ = librosa.load(io.BytesIO(audio_bytes), sr=sr, duration=duration, mono=True)

        # Pad / trim
        target_len = int(sr * duration)
        if len(y) < target_len:
            y = np.pad(y, (0, target_len - len(y)))
        else:
            y = y[:target_len]

        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
        mfcc_mean = np.mean(mfccs, axis=1)
        mfcc_std  = np.std(mfccs,  axis=1)

        chroma = librosa.feature.chroma_stft(y=y, sr=sr)
        chroma_mean = np.mean(chroma, axis=1)
        chroma_std  = np.std(chroma,  axis=1)

        contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
        contrast_mean = np.mean(contrast, axis=1)
        contrast_std  = np.std(contrast,  axis=1)

        zcr = librosa.feature.zero_crossing_rate(y)
        zcr_mean = np.mean(zcr)
        zcr_std  = np.std(zcr)

        return np.concatenate([
            mfcc_mean, mfcc_std,
            chroma_mean, chroma_std,
            contrast_mean, contrast_std,
            [zcr_mean, zcr_std],
        ]), y, sr

    except Exception as e:
        st.error(f"Error processing audio: {e}")
        return None, None, None


# ──────────────────────────────────────────────
# Visualization Helpers
# ──────────────────────────────────────────────
def plot_waveform_and_mfcc(y, sr):
    """Create a side-by-side waveform + MFCC plot."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 3))
    fig.patch.set_facecolor("#f0f7f4")

    # Waveform
    librosa.display.waveshow(y, sr=sr, ax=ax1, color="#2d6a4f")
    ax1.set_title("Waveform", fontsize=12, color="#1a3c2e")
    ax1.set_facecolor("#f0f7f4")
    ax1.tick_params(colors="#5a8a6e")

    # MFCCs
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    img = librosa.display.specshow(mfccs, sr=sr, x_axis="time", ax=ax2, cmap="YlGn")
    ax2.set_title("MFCCs (13 coefficients)", fontsize=12, color="#1a3c2e")
    ax2.set_facecolor("#f0f7f4")
    fig.colorbar(img, ax=ax2)

    plt.tight_layout()
    return fig


def plot_probability_bars(proba, classes, top_n=5):
    """Bar chart of top-N prediction probabilities."""
    top_idx   = np.argsort(proba)[-top_n:][::-1]
    top_proba = proba[top_idx]
    top_names = [classes[i] for i in top_idx]

    fig, ax = plt.subplots(figsize=(8, 3.5))
    fig.patch.set_facecolor("#f0f7f4")
    colors = ["#2d6a4f" if i == 0 else "#74c69d" for i in range(len(top_names))]
    bars = ax.barh(top_names[::-1], top_proba[::-1] * 100, color=colors[::-1], edgecolor="white")
    ax.set_xlabel("Confidence (%)", color="#1a3c2e")
    ax.set_title("Top Predictions", fontsize=12, color="#1a3c2e")
    ax.set_facecolor("#f0f7f4")
    ax.tick_params(colors="#1a3c2e")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for bar, val in zip(bars, top_proba[::-1]):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                f"{val*100:.1f}%", va="center", color="#1a3c2e", fontsize=10)
    ax.set_xlim(0, 115)
    plt.tight_layout()
    return fig


# ──────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Settings")

    if clf is not None:
        st.success(f"✅ Model loaded\n{clf.n_estimators} trees")
        st.markdown(f"**Species the model knows:**")
        for sp in le.classes_:
            st.markdown(f"- {sp}")
    else:
        st.error("❌ Model not found!\nMake sure `bird_model.joblib` and `label_encoder.joblib` are in the same folder.")

    st.markdown("---")
    st.markdown("### 📖 How it works")
    st.markdown("""
    1. Upload a `.wav` bird recording
    2. The app extracts **MFCCs** and other audio features
    3. The **Random Forest** model classifies the species
    4. You see the predicted species + confidence scores
    """)
    st.markdown("---")
    st.caption("Built with Librosa + Scikit-learn + Streamlit")


# ──────────────────────────────────────────────
# Main Page
# ──────────────────────────────────────────────
st.markdown('<h1 class="main-title">🐦 Bird Song Classifier</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Upload a bird song recording and discover the species using Machine Learning</p>', unsafe_allow_html=True)

# Model not loaded warning
if clf is None:
    st.warning("""
    ⚠️ **Model files not found.**
    Make sure these files are in the same directory as this app:
    - `bird_model.joblib`
    - `label_encoder.joblib`

    Run the training notebook first to generate them.
    """)
    st.stop()


# ── File Upload ───────────────────────────────
st.markdown("### 📤 Upload a Bird Recording")
uploaded_file = st.file_uploader(
    "Drop a .wav file here or click to browse",
    type=["wav"],
    help="Upload a WAV audio file of a bird song (ideally 3+ seconds long)"
)

if uploaded_file is not None:
    audio_bytes = uploaded_file.read()

    # Audio player
    st.markdown("### 🔊 Your Recording")
    st.audio(audio_bytes, format="audio/wav")

    # Feature Extraction
    with st.spinner("🔬 Analysing audio features..."):
        features, y_audio, sr_audio = extract_features(audio_bytes)

    if features is not None:
        # Prediction
        features_2d  = features.reshape(1, -1)
        pred_encoded = clf.predict(features_2d)
        pred_proba   = clf.predict_proba(features_2d)[0]
        pred_species = le.inverse_transform(pred_encoded)[0]
        confidence   = pred_proba[pred_encoded[0]] * 100

        # ── Result Box ────────────────────────────────────
        st.markdown("### 🎯 Prediction")
        st.markdown(f"""
        <div class="prediction-box">
            <div class="prediction-title">Identified Species</div>
            <div class="prediction-species">{pred_species}</div>
            <div class="prediction-confidence">Confidence: {confidence:.1f}%</div>
        </div>
        """, unsafe_allow_html=True)

        # ── Two-column layout ─────────────────────────────
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### 📊 All Species Probabilities")
            fig_bars = plot_probability_bars(pred_proba, le.classes_)
            st.pyplot(fig_bars, use_container_width=True)

        with col2:
            st.markdown("### 🌊 Audio Analysis")
            fig_wave = plot_waveform_and_mfcc(y_audio, sr_audio)
            st.pyplot(fig_wave, use_container_width=True)

        # ── Detailed probability table ────────────────────
        with st.expander("📋 Show all probabilities"):
            sorted_idx = np.argsort(pred_proba)[::-1]
            for idx in sorted_idx:
                species_name = le.classes_[idx]
                prob = pred_proba[idx] * 100
                bar_width = int(prob)
                color = "#2d6a4f" if idx == pred_encoded[0] else "#b7e4c7"
                st.markdown(f"""
                <div style="margin: 4px 0;">
                    <span class="prob-bar-label">{species_name}</span>
                    <div style="background:#e9f5ee; border-radius:4px; height:22px; margin-top:2px;">
                        <div style="width:{bar_width}%; background:{color}; height:22px; border-radius:4px;
                                    display:flex; align-items:center; padding-left:8px; color:white; font-size:0.8rem;">
                            {prob:.1f}%
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

else:
    # Empty state — show instructions
    st.markdown("---")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
        <div class="info-card">
            <strong>🎵 Step 1</strong><br>
            Get a bird song .wav file from Kaggle or record one yourself
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class="info-card">
            <strong>📤 Step 2</strong><br>
            Upload it using the file picker above
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown("""
        <div class="info-card">
            <strong>🐦 Step 3</strong><br>
            Get the predicted species with confidence scores
        </div>
        """, unsafe_allow_html=True)