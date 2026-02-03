"""
Voice Authenticity Detection System - Streamlit UI
Professional web interface for real-time and batch audio analysis.
"""

import streamlit as st
import sys
from pathlib import Path

# Add project root
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

import tempfile
import os

# Page config - must be first Streamlit command
st.set_page_config(
    page_title="Voice Authenticity Detector",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS - Stylish 3D UI
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;600;700;900&family=Rajdhani:wght@300;400;500;600;700&display=swap');
    
    .stApp {
        background: linear-gradient(145deg, #0a0a0f 0%, #12121a 25%, #1a1a2e 50%, #0d0d14 100%);
        background-attachment: fixed;
        font-family: 'Rajdhani', sans-serif !important;
    }
    
    .main .block-container {
        padding: 2rem 3rem;
    }
    
    h1, h2, h3 {
        font-family: 'Orbitron', sans-serif !important;
        font-weight: 700 !important;
        text-shadow: 0 0 30px rgba(99, 102, 241, 0.4);
    }
    
    .hero-title {
        font-family: 'Orbitron', sans-serif !important;
        font-size: 2.8rem !important;
        font-weight: 900 !important;
        background: linear-gradient(135deg, #6366f1 0%, #a855f7 50%, #ec4899 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        text-shadow: none;
        filter: drop-shadow(0 0 20px rgba(99, 102, 241, 0.5));
        letter-spacing: 2px;
    }
    
    .card-3d {
        background: linear-gradient(145deg, rgba(30, 27, 75, 0.9) 0%, rgba(15, 12, 35, 0.95) 100%);
        border: 1px solid rgba(99, 102, 241, 0.3);
        border-radius: 16px;
        padding: 1.5rem;
        margin: 0.5rem 0;
        box-shadow: 
            0 25px 50px -12px rgba(0, 0, 0, 0.5),
            0 0 0 1px rgba(255,255,255,0.05),
            inset 0 1px 0 rgba(255,255,255,0.1);
        transform-style: preserve-3d;
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }
    
    .card-3d:hover {
        box-shadow: 
            0 30px 60px -15px rgba(99, 102, 241, 0.2),
            0 0 0 1px rgba(99, 102, 241, 0.2),
            inset 0 1px 0 rgba(255,255,255,0.15);
    }
    
    .human-voice {
        color: #22c55e !important;
        font-weight: 700 !important;
        text-shadow: 0 0 15px rgba(34, 197, 94, 0.6);
    }
    
    .ai-voice {
        color: #ef4444 !important;
        font-weight: 700 !important;
        text-shadow: 0 0 15px rgba(239, 68, 68, 0.6);
    }
    
    .confidence-bar {
        height: 14px;
        border-radius: 10px;
        background: rgba(30, 27, 75, 0.8);
        overflow: hidden;
        margin: 0.5rem 0;
        box-shadow: inset 0 2px 4px rgba(0,0,0,0.4);
    }
    
    .confidence-fill {
        height: 100%;
        border-radius: 10px;
        transition: width 0.5s ease;
        box-shadow: 0 0 15px currentColor;
    }
    
    .insight-card {
        background: linear-gradient(135deg, rgba(30, 27, 75, 0.6) 0%, rgba(15, 12, 35, 0.8) 100%);
        border-left: 4px solid #6366f1;
        padding: 1rem 1.25rem;
        margin: 0.5rem 0;
        border-radius: 0 12px 12px 0;
        box-shadow: 
            0 10px 25px -5px rgba(0, 0, 0, 0.3),
            inset 0 1px 0 rgba(255,255,255,0.05);
    }
    
    .sidebar-about {
        background: linear-gradient(180deg, rgba(99, 102, 241, 0.1) 0%, rgba(168, 85, 247, 0.05) 100%);
        border: 1px solid rgba(99, 102, 241, 0.2);
        border-radius: 12px;
        padding: 1rem;
        margin: 1rem 0;
        font-size: 0.9rem;
    }
    
    .footer-3d {
        margin-top: 4rem;
        padding: 2rem;
        text-align: center;
        background: linear-gradient(180deg, transparent 0%, rgba(99, 102, 241, 0.05) 100%);
        border-top: 1px solid rgba(99, 102, 241, 0.2);
    }
    
    .footer-3d .team-badge {
        font-family: 'Orbitron', sans-serif;
        font-size: 1.1rem;
        font-weight: 700;
        color: #6366f1;
        text-shadow: 0 0 20px rgba(99, 102, 241, 0.5);
        letter-spacing: 3px;
    }
    
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f0f1a 0%, #12121f 50%, #0a0a12 100%);
        border-right: 1px solid rgba(99, 102, 241, 0.15);
    }
    
    [data-testid="stFileUploader"] {
        background: linear-gradient(145deg, rgba(30, 27, 75, 0.4) 0%, rgba(15, 12, 35, 0.6) 100%);
        border: 2px dashed rgba(99, 102, 241, 0.4);
        border-radius: 16px;
        padding: 2rem;
    }
</style>
""", unsafe_allow_html=True)


def init_pipeline():
    """Initialize the detection pipeline (cached)."""
    if "pipeline" not in st.session_state:
        try:
            from src.pipeline import VoiceAuthenticityPipeline
            st.session_state.pipeline = VoiceAuthenticityPipeline()
        except Exception as e:
            st.error(f"Failed to initialize pipeline: {e}")
            return None
    return st.session_state.pipeline


def render_result(result):
    """Render detection result with explanations."""
    col1, col2, col3 = st.columns([1, 1, 1])
    is_human = result.label == "Human Voice"
    conf_pct = min(100, max(0, (result.confidence or 0) * 100))
    bar_color = "#22c55e" if is_human else "#ef4444"
    
    with col1:
        st.metric("Classification", result.label)
        st.markdown(f'<span class="{"human-voice" if is_human else "ai-voice"}">{result.label}</span>', unsafe_allow_html=True)
    
    with col2:
        st.metric("Confidence", f"{conf_pct:.1f}%")
        st.markdown(f"""
        <div class="confidence-bar">
            <div class="confidence-fill" style="width: {conf_pct}%; background: {bar_color}; color: {bar_color};"></div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        h_prob = result.probabilities.get('human', 0) or 0
        a_prob = result.probabilities.get('ai', 0) or 0
        st.metric("Human Probability", f"{h_prob*100:.1f}%")
        st.metric("AI Probability", f"{a_prob*100:.1f}%")
    
    # Explainability section
    st.subheader("🔍 Explainable AI Insights")
    st.markdown("*Why was this voice classified as human or AI?*")
    
    for insight in result.explanations:
        contrib_color = "#22c55e" if insight.contribution == "human" else "#ef4444"
        st.markdown(f"""
        <div class="insight-card" style="border-left-color: {contrib_color};">
            <strong>{insight.feature_name}</strong> (value: {insight.value:.4f})
            <br><small>{insight.interpretation}</small>
            <br><em>Supports: {insight.contribution.upper()} classification</em>
        </div>
        """, unsafe_allow_html=True)


def main():
    st.markdown('<h1 class="hero-title">🎙️ Voice Authenticity Detection System</h1>', unsafe_allow_html=True)
    st.markdown("""
    **Accurately identify whether audio is from a real human voice or AI-synthesized speech.**
    
    *Designed for fraud detection, deepfake voice detection, and content verification.*
    """)
    
    pipeline = init_pipeline()
    if not pipeline:
        return
    
    # Sidebar - Settings & About
    with st.sidebar:
        st.header("⚙️ Settings")
        analysis_mode = st.radio(
            "Analysis Mode",
            ["Single File", "Batch Upload"],
            help="Single: Analyze one audio file. Batch: Analyze multiple files.",
        )
        
        st.markdown("---")
        st.header("📖 About")
        with st.container():
            st.markdown("""
            **Voice Authenticity Detection System**

            An AI-powered solution that accurately identifies whether an audio sample is from a **real human voice** or **AI-synthesized speech**.

            **Features:**
            - Advanced audio analysis (MFCCs, pitch, jitter, shimmer)
            - Breathing patterns & micro-pause detection
            - Explainable AI insights
            - Real-time & batch processing

            **Use Cases:**
            - Fraud detection
            - Deepfake voice detection
            - Content verification
            """)
    
    if analysis_mode == "Single File":
        st.subheader("Upload Audio")
        uploaded = st.file_uploader(
            "Drop WAV or MP3 file",
            type=["wav", "mp3", "flac", "ogg"],
            help="Supported: WAV, MP3, FLAC, OGG. Max 10 seconds analyzed.",
        )
        
        if uploaded:
            with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded.name).suffix) as tmp:
                tmp.write(uploaded.read())
                tmp_path = tmp.name
            
            try:
                with st.spinner("Analyzing audio..."):
                    result = pipeline.analyze(audio_path=tmp_path)
                
                st.success("Analysis complete!")
                render_result(result)
                
                if result.duration_sec:
                    st.info(f"Audio duration: {result.duration_sec:.2f} seconds")
            except Exception as e:
                st.error(f"Analysis failed: {str(e)}")
                st.exception(e)
            finally:
                try:
                    os.unlink(tmp_path)
                except Exception:
                    pass
    
    else:
        st.subheader("Batch Upload")
        batch_files = st.file_uploader(
            "Upload multiple audio files",
            type=["wav", "mp3", "flac", "ogg"],
            accept_multiple_files=True,
        )
        
        if batch_files:
            results = []
            progress = st.progress(0)
            status = st.empty()
            
            for i, f in enumerate(batch_files):
                status.text(f"Processing {f.name}...")
                with tempfile.NamedTemporaryFile(delete=False, suffix=Path(f.name).suffix) as tmp:
                    tmp.write(f.read())
                    tmp_path = tmp.name
                try:
                    result = pipeline.analyze(audio_path=tmp_path)
                    results.append((f.name, result))
                except Exception as e:
                    results.append((f.name, None))
                    st.warning(f"Failed: {f.name} - {e}")
                finally:
                    try:
                        os.unlink(tmp_path)
                    except Exception:
                        pass
                progress.progress((i + 1) / len(batch_files))
            
            status.text("Done!")
            progress.empty()
            
            # Batch results table
            st.subheader("Batch Results")
            for fname, res in results:
                if res:
                    col1, col2, col3 = st.columns([2, 1, 1])
                    with col1:
                        st.write(f"**{fname}**")
                    with col2:
                        st.write(res.label)
                    with col3:
                        st.write(f"{res.confidence*100:.1f}%")
                    with st.expander("View details"):
                        render_result(res)
                else:
                    st.write(f"❌ {fname} - Analysis failed")
    
    st.markdown("""
    <div class="footer-3d">
        <p class="team-badge">BUILT BY TEAM 45</p>
        <p style="color: #8b949e; font-size: 0.85rem; margin-top: 0.5rem;">Voice Authenticity Detection System • Production-ready for fraud detection & content verification</p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
