"""
Advanced Audio Feature Extraction for Voice Authenticity Detection.

Extracts discriminative features that distinguish human speech from AI-synthesized voice:
- MFCCs, spectral patterns
- Pitch variation and prosody
- Jitter (frequency perturbation) and shimmer (amplitude perturbation)
- Breathing patterns and micro-pauses
- Emotional variance indicators
"""

import numpy as np
import librosa

try:
    import parselmouth
    from parselmouth.praat import call
    HAS_PARSELMOUTH = True
except ImportError:
    HAS_PARSELMOUTH = False
from scipy import stats
from scipy.signal import find_peaks
from typing import Dict, Optional, Tuple
import warnings


class AudioFeatureExtractor:
    """Extract comprehensive acoustic features for voice authenticity classification."""

    def __init__(
        self,
        sample_rate: int = 16000,
        n_mfcc: int = 40,
        n_fft: int = 2048,
        hop_length: int = 512,
    ):
        self.sr = sample_rate
        self.n_mfcc = n_mfcc
        self.n_fft = n_fft
        self.hop_length = hop_length

    def load_audio(self, audio_path: str) -> Tuple[np.ndarray, int]:
        """Load audio file and resample to target sample rate."""
        y, sr = librosa.load(audio_path, sr=self.sr, mono=True, duration=10.0)
        return y, sr

    def load_audio_from_array(self, y: np.ndarray, sr: Optional[int] = None) -> np.ndarray:
        """Load audio from numpy array, resampling if needed."""
        if sr and sr != self.sr:
            y = librosa.resample(y, orig_sr=sr, target_sr=self.sr)
        return y

    def extract_all_features(
        self,
        audio_path: Optional[str] = None,
        y: Optional[np.ndarray] = None,
        sr: Optional[int] = None,
    ) -> Dict:
        """
        Extract all features for voice authenticity detection.
        Provide either audio_path or (y, sr) array.
        """
        if audio_path:
            y, sr = self.load_audio(audio_path)
        elif y is not None:
            sr = sr or self.sr
            y = self.load_audio_from_array(y, sr)
        else:
            raise ValueError("Provide either audio_path or y array")

        features = {}

        # 1. MFCC features
        mfcc_feats = self._extract_mfcc_features(y)
        features.update(mfcc_feats)

        # 2. Spectral features
        spectral_feats = self._extract_spectral_features(y)
        features.update(spectral_feats)

        # 3. Prosody and pitch (using parselmouth for robustness, fallback to librosa)
        if HAS_PARSELMOUTH:
            try:
                sound = parselmouth.Sound(y, sampling_frequency=sr)
                pitch_feats = self._extract_pitch_features(sound)
                jitter_shimmer = self._extract_jitter_shimmer(sound)
                features.update(pitch_feats)
                features.update(jitter_shimmer)
            except Exception as e:
                warnings.warn(f"Pitch/jitter extraction failed: {e}. Using fallback.")
                features.update(self._fallback_pitch_features(y))
                features.update({f"jitter_{k}": 0.0 for k in ["local", "rap", "ppq5"]})
                features.update({f"shimmer_{k}": 0.0 for k in ["local", "apq3", "apq5"]})
        else:
            features.update(self._fallback_pitch_features(y))
            features.update({f"jitter_{k}": 0.0 for k in ["local", "rap", "ppq5"]})
            features.update({f"shimmer_{k}": 0.0 for k in ["local", "apq3", "apq5"]})

        # 4. Micro-pauses and breathing patterns
        pause_feats = self._extract_pause_and_breathing_features(y)
        features.update(pause_feats)

        # 5. Emotional variance / naturalness indicators
        variance_feats = self._extract_variance_features(y, features)
        features.update(variance_feats)

        # 6. Zero crossing and temporal dynamics
        temporal_feats = self._extract_temporal_features(y)
        features.update(temporal_feats)

        return features

    def _extract_mfcc_features(self, y: np.ndarray) -> Dict:
        """Extract MFCC statistics."""
        mfcc = librosa.feature.mfcc(y=y, sr=self.sr, n_mfcc=self.n_mfcc, n_fft=self.n_fft, hop_length=self.hop_length)
        return {
            "mfcc_mean": np.mean(mfcc, axis=1).tolist(),
            "mfcc_std": np.std(mfcc, axis=1).tolist(),
            "mfcc_delta_mean": np.mean(librosa.feature.delta(mfcc), axis=1).tolist(),
            "mfcc_delta_std": np.std(librosa.feature.delta(mfcc), axis=1).tolist(),
        }

    def _extract_spectral_features(self, y: np.ndarray) -> Dict:
        """Extract spectral pattern features."""
        spec = np.abs(librosa.stft(y, n_fft=self.n_fft, hop_length=self.hop_length)) ** 2
        mel_spec = librosa.feature.melspectrogram(S=spec, sr=self.sr, n_mels=128)

        spectral_centroid = librosa.feature.spectral_centroid(S=spec, sr=self.sr)[0]
        spectral_rolloff = librosa.feature.spectral_rolloff(S=spec, sr=self.sr)[0]
        spectral_bandwidth = librosa.feature.spectral_bandwidth(S=spec, sr=self.sr)[0]
        spectral_flux = np.mean(np.abs(np.diff(spec, axis=1)))

        return {
            "spectral_centroid_mean": float(np.mean(spectral_centroid)),
            "spectral_centroid_std": float(np.std(spectral_centroid)),
            "spectral_rolloff_mean": float(np.mean(spectral_rolloff)),
            "spectral_rolloff_std": float(np.std(spectral_rolloff)),
            "spectral_bandwidth_mean": float(np.mean(spectral_bandwidth)),
            "spectral_bandwidth_std": float(np.std(spectral_bandwidth)),
            "spectral_flux": float(spectral_flux),
            "spectral_flatness_mean": float(np.mean(librosa.feature.spectral_flatness(S=spec))),
        }

    def _extract_pitch_features(self, sound: parselmouth.Sound) -> Dict:
        """Extract pitch (F0) and prosody features using Praat."""
        pitch = call(sound, "To Pitch", 0.0, 75, 600)
        pitch_values = pitch.selected_array["frequency"]
        pitch_values = pitch_values[pitch_values > 0]  # Remove unvoiced

        if len(pitch_values) < 2:
            return {
                "pitch_mean": 0.0,
                "pitch_std": 0.0,
                "pitch_variation": 0.0,
                "pitch_range": 0.0,
                "voiced_ratio": 0.0,
            }

        return {
            "pitch_mean": float(np.mean(pitch_values)),
            "pitch_std": float(np.std(pitch_values)),
            "pitch_variation": float(np.std(np.diff(pitch_values))),
            "pitch_range": float(np.max(pitch_values) - np.min(pitch_values)),
            "voiced_ratio": float(len(pitch_values) / len(pitch.selected_array["frequency"])),
        }

    def _extract_jitter_shimmer(self, sound: parselmouth.Sound) -> Dict:
        """Extract jitter (frequency perturbation) and shimmer (amplitude perturbation)."""
        point_process = call(sound, "To PointProcess (periodic, cc)", 75, 600)
        try:
            jitter_local = call(point_process, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)
        except Exception:
            jitter_local = 0.0
        try:
            jitter_rap = call(point_process, "Get jitter (rap)", 0, 0, 0.0001, 0.02, 1.3)
        except Exception:
            jitter_rap = 0.0
        try:
            jitter_ppq5 = call(point_process, "Get jitter (ppq5)", 0, 0, 0.0001, 0.02, 1.3)
        except Exception:
            jitter_ppq5 = 0.0

        try:
            shimmer_local = call([sound, point_process], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
        except Exception:
            shimmer_local = 0.0
        try:
            shimmer_apq3 = call([sound, point_process], "Get shimmer (apq3)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
        except Exception:
            shimmer_apq3 = 0.0
        try:
            shimmer_apq5 = call([sound, point_process], "Get shimmer (apq5)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
        except Exception:
            shimmer_apq5 = 0.0

        return {
            "jitter_local": float(jitter_local),
            "jitter_rap": float(jitter_rap),
            "jitter_ppq5": float(jitter_ppq5),
            "shimmer_local": float(shimmer_local),
            "shimmer_apq3": float(shimmer_apq3),
            "shimmer_apq5": float(shimmer_apq5),
        }

    def _fallback_pitch_features(self, y: np.ndarray) -> Dict:
        """Fallback pitch features using librosa when Praat fails."""
        f0, voiced_flag, _ = librosa.pyin(y, fmin=75, fmax=600, sr=self.sr)
        f0_voiced = f0[~np.isnan(f0)]
        if len(f0_voiced) < 2:
            return {"pitch_mean": 0, "pitch_std": 0, "pitch_variation": 0, "pitch_range": 0, "voiced_ratio": 0}
        return {
            "pitch_mean": float(np.mean(f0_voiced)),
            "pitch_std": float(np.std(f0_voiced)),
            "pitch_variation": float(np.std(np.diff(f0_voiced))) if len(f0_voiced) > 1 else 0,
            "pitch_range": float(np.max(f0_voiced) - np.min(f0_voiced)),
            "voiced_ratio": float(np.sum(~np.isnan(f0)) / len(f0)),
        }

    def _extract_pause_and_breathing_features(self, y: np.ndarray) -> Dict:
        """Detect micro-pauses and breathing-like patterns."""
        frame_length = int(0.025 * self.sr)
        hop = int(0.010 * self.sr)
        rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop)[0]

        threshold = np.percentile(rms, 15)
        is_silence = rms < threshold
        frame_duration = hop / self.sr

        # Find consecutive silence runs using run-length encoding
        padded = np.concatenate([[False], is_silence, [False]])
        diffs = np.diff(padded.astype(int))
        starts = np.where(diffs == 1)[0]
        ends = np.where(diffs == -1)[0]
        pause_durations = [(e - s) * frame_duration for s, e in zip(starts, ends)]

        micro_pauses = [p for p in pause_durations if 0.05 <= p <= 0.3]
        breathing_pauses = [p for p in pause_durations if p > 0.3]

        return {
            "micro_pause_count": len(micro_pauses),
            "micro_pause_mean_duration": float(np.mean(micro_pauses)) if micro_pauses else 0,
            "breathing_pause_count": len(breathing_pauses),
            "silence_ratio": float(np.mean(is_silence)),
            "rms_variability": float(np.std(rms) / (np.mean(rms) + 1e-8)),
        }

    def _extract_variance_features(self, y: np.ndarray, prev_features: Dict) -> Dict:
        """Emotional variance and naturalness indicators."""
        rms = librosa.feature.rms(y=y, frame_length=int(0.025 * self.sr), hop_length=int(0.010 * self.sr))[0]
        zcr = librosa.feature.zero_crossing_rate(y, frame_length=int(0.025 * self.sr), hop_length=int(0.010 * self.sr))[0]

        rms_thresh = np.percentile(rms, 10)
        high_energy_rms = rms[rms > rms_thresh]
        median_energy = np.median(high_energy_rms) if len(high_energy_rms) > 0 else np.median(np.abs(y))
        max_energy = np.max(np.abs(y)) + 1e-10
        dynamic_range = 20 * np.log10(max_energy) - 20 * np.log10(median_energy + 1e-10)

        return {
            "energy_variance": float(np.var(rms)),
            "zcr_variance": float(np.var(zcr)),
            "dynamic_range_db": float(dynamic_range),
        }

    def _extract_temporal_features(self, y: np.ndarray) -> Dict:
        """Temporal dynamics and zero-crossing features."""
        zcr = librosa.feature.zero_crossing_rate(y, frame_length=self.n_fft, hop_length=self.hop_length)[0]
        onset_env = librosa.onset.onset_strength(y=y, sr=self.sr, hop_length=self.hop_length)

        return {
            "zcr_mean": float(np.mean(zcr)),
            "zcr_std": float(np.std(zcr)),
            "onset_strength_mean": float(np.mean(onset_env)),
            "onset_strength_std": float(np.std(onset_env)),
        }

    def features_to_vector(self, features: Dict) -> np.ndarray:
        """Convert feature dict to flat numpy vector for model input."""
        vec = []
        for k, v in sorted(features.items()):
            if isinstance(v, (list, np.ndarray)):
                vec.extend(np.array(v).flatten().tolist())
            else:
                vec.append(float(v))
        arr = np.array(vec, dtype=np.float32)
        arr = np.nan_to_num(arr, nan=0.0, posinf=1e6, neginf=-1e6)
        return arr

    @staticmethod
    def get_feature_dim() -> int:
        """Get expected feature vector dimension (for model init)."""
        # Mock features to compute dim
        mock = {
            "mfcc_mean": list(range(40)), "mfcc_std": list(range(40)),
            "mfcc_delta_mean": list(range(40)), "mfcc_delta_std": list(range(40)),
            "spectral_centroid_mean": 0, "spectral_centroid_std": 0,
            "spectral_rolloff_mean": 0, "spectral_rolloff_std": 0,
            "spectral_bandwidth_mean": 0, "spectral_bandwidth_std": 0,
            "spectral_flux": 0, "spectral_flatness_mean": 0,
            "pitch_mean": 0, "pitch_std": 0, "pitch_variation": 0, "pitch_range": 0, "voiced_ratio": 0,
            "jitter_local": 0, "jitter_rap": 0, "jitter_ppq5": 0,
            "shimmer_local": 0, "shimmer_apq3": 0, "shimmer_apq5": 0,
            "micro_pause_count": 0, "micro_pause_mean_duration": 0, "breathing_pause_count": 0,
            "silence_ratio": 0, "rms_variability": 0,
            "energy_variance": 0, "zcr_variance": 0, "dynamic_range_db": 0,
            "zcr_mean": 0, "zcr_std": 0, "onset_strength_mean": 0, "onset_strength_std": 0,
        }
        vec = []
        for k, v in sorted(mock.items()):
            vec.extend(np.array(v).flatten().tolist() if isinstance(v, (list, np.ndarray)) else [float(v)])
        return len(vec)

    def extract_mel_spectrogram(self, y: np.ndarray, duration_sec: float = 4.0) -> np.ndarray:
        """Extract mel spectrogram for CNN/Transformer input. Pads/truncates to fixed duration."""
        max_samples = int(duration_sec * self.sr)
        if len(y) > max_samples:
            y = y[:max_samples]
        else:
            y = np.pad(y, (0, max_samples - len(y)), mode="constant")

        mel_spec = librosa.feature.melspectrogram(
            y=y, sr=self.sr, n_fft=self.n_fft, hop_length=self.hop_length, n_mels=128
        )
        mel_db = librosa.power_to_db(mel_spec, ref=np.max)
        return mel_db.astype(np.float32)
