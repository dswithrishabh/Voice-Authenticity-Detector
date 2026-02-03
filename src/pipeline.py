"""
Main pipeline for Voice Authenticity Detection.
Orchestrates feature extraction, model inference, and explainability.
"""

import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.features.extractor import AudioFeatureExtractor
from src.models.classifier import VoiceAuthenticityPredictor
from src.explainability.explainer import VoiceExplainer, ExplanationInsight
from config.settings import DEFAULT_MODEL_PATH, FEATURE_SCALER_PATH, SAMPLE_RATE
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass


@dataclass
class DetectionResult:
    """Structured result from voice authenticity detection."""
    label: str  # "Human Voice" or "AI Voice"
    confidence: float
    probabilities: Dict[str, float]
    features: Dict
    explanations: List[ExplanationInsight]
    audio_path: Optional[str] = None
    duration_sec: Optional[float] = None


class VoiceAuthenticityPipeline:
    """End-to-end pipeline for voice authenticity detection."""

    def __init__(
        self,
        model_path: Optional[Path] = None,
        scaler_path: Optional[Path] = None,
    ):
        self.extractor = AudioFeatureExtractor(sample_rate=SAMPLE_RATE)
        self.predictor = VoiceAuthenticityPredictor(
            model_path=model_path or DEFAULT_MODEL_PATH,
            scaler_path=scaler_path or FEATURE_SCALER_PATH,
        )
        self.explainer = VoiceExplainer()

    def analyze(
        self,
        audio_path: Optional[str] = None,
        audio_data: Optional[bytes] = None,
        sample_rate: Optional[int] = None,
    ) -> DetectionResult:
        """
        Analyze audio and return detection result with explanations.
        """
        y = None
        sr = SAMPLE_RATE
        duration = 0.0

        if audio_path:
            features = self.extractor.extract_all_features(audio_path=audio_path)
            y, _ = self.extractor.load_audio(audio_path)
            duration = len(y) / SAMPLE_RATE
        elif audio_data:
            import io
            import soundfile as sf
            y_loaded, sr = sf.read(io.BytesIO(audio_data))
            if len(y_loaded.shape) > 1:
                y_loaded = y_loaded[:, 0]
            features = self.extractor.extract_all_features(y=y_loaded, sr=sr or SAMPLE_RATE)
            y = self.extractor.load_audio_from_array(y_loaded, sr or SAMPLE_RATE)
            duration = len(y) / SAMPLE_RATE
        else:
            raise ValueError("Provide audio_path or audio_data")

        feature_vector = self.extractor.features_to_vector(features)

        spectrogram = self.extractor.extract_mel_spectrogram(y)

        pred, confidence, probs = self.predictor.predict(feature_vector, spectrogram)

        explanations = self.explainer.explain(
            features=features,
            prediction=pred,
            probabilities=probs,
        )

        label = "Human Voice" if pred == 0 else "AI Voice"

        return DetectionResult(
            label=label,
            confidence=confidence,
            probabilities=probs,
            features=features,
            explanations=explanations,
            audio_path=audio_path,
            duration_sec=duration,
        )

    def analyze_batch(self, audio_paths: List[str]) -> List[DetectionResult]:
        """Batch analysis of multiple audio files."""
        return [self.analyze(audio_path=p) for p in audio_paths]
