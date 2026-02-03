"""
Hybrid Voice Authenticity Classification Model.

Combines:
1. MLP on handcrafted acoustic features (MFCC stats, jitter, shimmer, prosody, etc.)
2. CNN on mel-spectrogram for spectral pattern learning
3. Ensemble prediction with explainability support
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Dict, Optional, Tuple, List
from pathlib import Path


class FeatureMLP(nn.Module):
    """MLP for handcrafted acoustic features."""

    def __init__(self, input_dim: int, hidden_dims: List[int] = [256, 128, 64], dropout: float = 0.3):
        super().__init__()
        layers = []
        prev = input_dim
        for h in hidden_dims:
            layers.extend([nn.Linear(prev, h), nn.ReLU(), nn.BatchNorm1d(h), nn.Dropout(dropout)])
            prev = h
        self.feature_net = nn.Sequential(*layers)
        self.fc = nn.Linear(prev, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.feature_net(x)
        return self.fc(x)


class SpectrogramCNN(nn.Module):
    """CNN for mel-spectrogram analysis."""

    def __init__(self, n_mels: int = 128, n_fft_frames: int = 313):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 8)),
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 8, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            x = x.unsqueeze(1)
        x = self.conv(x)
        return self.fc(x)


class VoiceAuthenticityModel(nn.Module):
    """
    Hybrid model combining feature-based MLP and spectrogram CNN.
    Output: 0 = Human, 1 = AI
    """

    def __init__(
        self,
        feature_dim: int,
        use_cnn: bool = True,
        cnn_weight: float = 0.5,
        feature_weight: float = 0.5,
    ):
        super().__init__()
        self.feature_mlp = FeatureMLP(feature_dim)
        self.use_cnn = use_cnn
        self.cnn_weight = cnn_weight
        self.feature_weight = feature_weight
        if use_cnn:
            self.spectrogram_cnn = SpectrogramCNN()

    def forward(
        self,
        features: torch.Tensor,
        spectrogram: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        feat_logits = self.feature_mlp(features)
        if self.use_cnn and spectrogram is not None:
            spec_logits = self.spectrogram_cnn(spectrogram)
            return self.feature_weight * feat_logits + self.cnn_weight * spec_logits
        return feat_logits


class VoiceAuthenticityPredictor:
    """
    Production-ready predictor with preprocessing, inference, and explainability.
    """

    def __init__(
        self,
        model_path: Optional[Path] = None,
        scaler_path: Optional[Path] = None,
        device: Optional[str] = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.scaler = None
        self.feature_names = None
        self.feature_dim = None

        if model_path and Path(model_path).exists():
            self.load_model(model_path, scaler_path)

    def load_model(self, model_path: Path, scaler_path: Optional[Path] = None):
        """Load trained model and optional feature scaler."""
        import pickle

        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        if isinstance(checkpoint, dict):
            self.feature_dim = checkpoint.get("feature_dim", 150)
            self.feature_names = checkpoint.get("feature_names")
            state = checkpoint.get("model_state_dict", checkpoint)
        else:
            state = checkpoint
            self.feature_dim = 150

        self.model = VoiceAuthenticityModel(feature_dim=self.feature_dim, use_cnn=False)
        if isinstance(state, dict) and "model_state_dict" in checkpoint:
            self.model.load_state_dict(checkpoint["model_state_dict"])
        else:
            self.model.load_state_dict(state)
        self.model.to(self.device)
        self.model.eval()

        if scaler_path and Path(scaler_path).exists():
            with open(scaler_path, "rb") as f:
                self.scaler = pickle.load(f)

    def predict(
        self,
        feature_vector: np.ndarray,
        spectrogram: Optional[np.ndarray] = None,
    ) -> Tuple[int, float, Dict]:
        """
        Predict human (0) vs AI (1) voice.
        Returns: (label, confidence, raw_probs)
        """
        if self.model is None:
            return self._fallback_predict(feature_vector)

        with torch.no_grad():
            fv = feature_vector.reshape(1, -1)
            if self.feature_dim and fv.shape[1] != self.feature_dim:
                if fv.shape[1] < self.feature_dim:
                    fv = np.pad(fv, ((0, 0), (0, self.feature_dim - fv.shape[1])), constant_values=0)
                else:
                    fv = fv[:, : self.feature_dim]
            if self.scaler is not None:
                fv = self.scaler.transform(fv)
            feat = torch.FloatTensor(fv).to(self.device)

            if spectrogram is not None and hasattr(self.model, "spectrogram_cnn"):
                spec = torch.FloatTensor(spectrogram).unsqueeze(0).unsqueeze(0).to(self.device)
                logits = self.model(feat, spec)
            else:
                logits = self.model.feature_mlp(feat)

            probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
            probs = np.nan_to_num(probs, nan=0.5, posinf=1.0, neginf=0.0)
            if np.sum(probs) > 0:
                probs = probs / np.sum(probs)
            pred = int(np.argmax(probs))
            confidence = float(np.clip(probs[pred], 0, 1))

        return pred, confidence, {"human": float(probs[0]), "ai": float(probs[1])}

    def _fallback_predict(self, feature_vector: np.ndarray) -> Tuple[int, float, Dict]:
        """
        Rule-based fallback when no model is loaded.
        Based on research: AI voices tend to have lower jitter/shimmer, more uniform prosody.
        """
        if len(feature_vector) < 50:
            return 0, 0.5, {"human": 0.5, "ai": 0.5}

        # Heuristic indices (approximate - depend on feature order)
        # jitter_local, shimmer_local typically at specific indices
        score = 0.5
        if len(feature_vector) > 10:
            jitter_proxy = np.mean(np.abs(feature_vector[30:40])) if len(feature_vector) > 40 else 0
            if jitter_proxy < 0.001:
                score += 0.2  # Very low jitter suggests AI
            elif jitter_proxy > 0.01:
                score -= 0.2  # Higher jitter suggests human
        ai_prob = min(1, max(0, score))
        human_prob = 1 - ai_prob
        pred = 1 if ai_prob > 0.5 else 0
        return pred, max(ai_prob, human_prob), {"human": human_prob, "ai": ai_prob}
