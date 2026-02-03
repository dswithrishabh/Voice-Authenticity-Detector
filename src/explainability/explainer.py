"""
Explainable AI module - provides human-interpretable insights on why
a voice was classified as human or AI.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass


@dataclass
class ExplanationInsight:
    """Single explanation insight."""
    feature_name: str
    value: float
    interpretation: str
    contribution: str  # "human" or "ai"
    weight: float


class VoiceExplainer:
    """
    Generates explainable insights based on acoustic features.
    Human voices typically show: higher jitter/shimmer, micro-pauses, breathing,
    emotional variance. AI voices: more uniform, less natural perturbation.
    """

    FEATURE_GROUPS = {
        "jitter_local": ("Jitter (Local)", "Frequency perturbation between consecutive periods. Humans have natural micro-variations."),
        "jitter_rap": ("Jitter (RAP)", "Relative average perturbation. Indicates natural voice instability."),
        "shimmer_local": ("Shimmer (Local)", "Amplitude variation. Humans show more natural amplitude fluctuation."),
        "shimmer_apq3": ("Shimmer (APQ3)", "Amplitude perturbation quotient. Natural speech has higher values."),
        "pitch_variation": ("Pitch Variation", "How much pitch changes over time. Human speech is more dynamic."),
        "micro_pause_count": ("Micro-pauses", "Short natural pauses (50-300ms). Humans pause more naturally."),
        "breathing_pause_count": ("Breathing Pauses", "Longer pauses indicative of breathing. AI often lacks these."),
        "spectral_flux": ("Spectral Flux", "Rate of spectral change. Human speech has more variability."),
        "rms_variability": ("Energy Variability", "Dynamic range of speech energy. Humans vary more."),
        "voiced_ratio": ("Voiced Ratio", "Proportion of voiced frames. AI can be overly consistent."),
        "silence_ratio": ("Silence Ratio", "Natural silence in speech. Humans have more varied patterns."),
    }

    def __init__(self, feature_names: Optional[List[str]] = None):
        self.feature_names = feature_names or list(self.FEATURE_GROUPS.keys())

    def explain(
        self,
        features: Dict,
        prediction: int,
        probabilities: Dict,
        feature_vector: Optional[np.ndarray] = None,
        feature_names_ordered: Optional[List[str]] = None,
    ) -> List[ExplanationInsight]:
        """
        Generate human-readable explanations for the classification.
        """
        insights = []

        for key, (display_name, desc) in self.FEATURE_GROUPS.items():
            if key not in features:
                continue
            val = features[key]
            if isinstance(val, (list, np.ndarray)):
                val = np.mean(val) if len(val) > 0 else 0
            val = float(val)

            contribution, weight = self._assess_feature_contribution(key, val, prediction)
            interpretation = self._get_interpretation(key, val)
            insights.append(
                ExplanationInsight(
                    feature_name=display_name,
                    value=val,
                    interpretation=interpretation,
                    contribution=contribution,
                    weight=abs(weight),
                )
            )

        # Sort by weight (most influential first)
        insights.sort(key=lambda x: x.weight, reverse=True)
        return insights[:8]  # Top 8 most relevant

    def _assess_feature_contribution(self, key: str, value: float, prediction: int) -> Tuple[str, float]:
        """Assess whether feature value supports human or AI classification."""
        # Thresholds from voice research (AI tends to have lower jitter/shimmer, less variation)
        thresholds = {
            "jitter_local": (0.005, 0.02),
            "jitter_rap": (0.003, 0.015),
            "shimmer_local": (0.02, 0.08),
            "shimmer_apq3": (0.02, 0.06),
            "pitch_variation": (5, 25),
            "micro_pause_count": (2, 15),
            "breathing_pause_count": (0, 5),
            "spectral_flux": (0.1, 1.0),
            "rms_variability": (0.3, 2.0),
            "voiced_ratio": (0.4, 0.9),
            "silence_ratio": (0.05, 0.3),
        }
        low, high = thresholds.get(key, (0, 1))
        mid = (low + high) / 2

        # Features where HIGH value suggests human
        human_high_features = {
            "jitter_local", "jitter_rap", "shimmer_local", "shimmer_apq3",
            "pitch_variation", "micro_pause_count", "breathing_pause_count",
            "spectral_flux", "rms_variability", "silence_ratio"
        }

        if key in human_high_features:
            if value > mid:
                contribution = "human"
                weight = (value - mid) / (high - mid + 1e-8)
            else:
                contribution = "ai"
                weight = (mid - value) / (mid - low + 1e-8)
        else:
            contribution = "human" if value > 0.5 else "ai"
            weight = abs(value - 0.5)

        return contribution, min(1.0, max(0, weight))

    def _get_interpretation(self, key: str, value: float) -> str:
        """Get natural language interpretation."""
        if key in ("jitter_local", "jitter_rap"):
            if value < 0.005:
                return "Very low - typical of synthesized speech"
            elif value < 0.02:
                return "Moderate - could be natural or synthetic"
            return "Higher - suggests natural human voice"
        if key in ("shimmer_local", "shimmer_apq3"):
            if value < 0.03:
                return "Low amplitude variation - AI-like"
            return "Natural amplitude fluctuation detected"
        if key == "micro_pause_count":
            if value < 1:
                return "Few micro-pauses - unnatural fluency"
            return "Natural speech rhythm with pauses"
        if key == "breathing_pause_count":
            if value == 0:
                return "No breathing patterns detected"
            return "Breathing-like patterns present"
        return f"Value: {value:.4f}"

    def get_summary(self, insights: List[ExplanationInsight], prediction: int) -> str:
        """Generate a concise summary of the explanation."""
        supporting = [i for i in insights if (i.contribution == "human") == (prediction == 0)]
        opposing = [i for i in insights if (i.contribution == "human") != (prediction == 0)]
        label = "Human Voice" if prediction == 0 else "AI-Generated Voice"
        lines = [f"Classification: {label}"]
        if supporting:
            lines.append(f"\nSupporting factors: {', '.join(s.feature_name for s in supporting[:3])}")
        if opposing:
            lines.append(f"\nConflicting factors: {', '.join(o.feature_name for o in opposing[:2])}")
        return "\n".join(lines)
