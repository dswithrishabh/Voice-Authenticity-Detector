"""
Training script for Voice Authenticity Detection Model.

Supports:
1. ASVspoof dataset (requires download from asvspoof.org)
2. Custom dataset: folder structure: data/human/*.wav, data/ai/*.wav
3. Synthetic pre-training with rule-based pseudo-labels
"""

import argparse
import pickle
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.features.extractor import AudioFeatureExtractor
from src.models.classifier import VoiceAuthenticityModel
from config.settings import DATA_DIR, MODELS_DIR, SAMPLE_RATE

FEATURE_DIM = AudioFeatureExtractor.get_feature_dim()


class VoiceDataset(Dataset):
    """Dataset for voice authenticity training."""

    def __init__(self, features: np.ndarray, labels: np.ndarray):
        self.features = torch.FloatTensor(features)
        self.labels = torch.LongTensor(labels)

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]


def load_custom_dataset(data_dir: Path) -> tuple:
    """Load from data/human and data/ai folders."""
    human_dir = data_dir / "human"
    ai_dir = data_dir / "ai"
    if not human_dir.exists() or not ai_dir.exists():
        raise FileNotFoundError(f"Create {human_dir} and {ai_dir} with WAV/MP3 files")

    extractor = AudioFeatureExtractor(sample_rate=SAMPLE_RATE)
    features_list = []
    labels_list = []

    for path in human_dir.glob("**/*.wav") or human_dir.glob("**/*.mp3"):
        try:
            feats = extractor.extract_all_features(audio_path=str(path))
            vec = extractor.features_to_vector(feats)
            features_list.append(vec)
            labels_list.append(0)  # Human
        except Exception as e:
            print(f"Skipping {path}: {e}")

    for path in ai_dir.glob("**/*.wav") or ai_dir.glob("**/*.mp3"):
        try:
            feats = extractor.extract_all_features(audio_path=str(path))
            vec = extractor.features_to_vector(feats)
            features_list.append(vec)
            labels_list.append(1)  # AI
        except Exception as e:
            print(f"Skipping {path}: {e}")

    return np.array(features_list), np.array(labels_list)


def create_synthetic_dataset(n_samples: int = 500) -> tuple:
    """Create synthetic training data with rule-based pseudo-labels for bootstrapping."""
    np.random.seed(42)

    # Generate random features with distributions that mimic human vs AI
    # Human: higher jitter, shimmer, micro_pauses, variance
    # AI: lower values, more uniform
    features_list = []
    labels_list = []

    n_jitter = min(20, FEATURE_DIM // 6)
    n_pause = min(15, FEATURE_DIM // 8)
    j_start = FEATURE_DIM - n_jitter - n_pause - 5

    for _ in range(n_samples // 2):
        # Human-like features: more variation
        vec = np.random.randn(FEATURE_DIM) * 0.5
        vec[j_start:j_start + n_jitter] = np.abs(np.random.randn(n_jitter)) * 0.02 + 0.01
        vec[j_start + n_jitter:j_start + n_jitter + n_pause] = np.abs(np.random.randn(n_pause)) * 2 + 1
        features_list.append(vec)
        labels_list.append(0)

    for _ in range(n_samples // 2):
        # AI-like features: less variation
        vec = np.random.randn(FEATURE_DIM) * 0.3
        vec[j_start:j_start + n_jitter] = np.abs(np.random.randn(n_jitter)) * 0.002
        vec[j_start + n_jitter:j_start + n_jitter + n_pause] = np.abs(np.random.randn(n_pause)) * 0.3
        features_list.append(vec)
        labels_list.append(1)

    X = np.array(features_list, dtype=np.float32)
    y = np.array(labels_list)
    # Shuffle
    idx = np.random.permutation(len(y))
    return X[idx], y[idx]


def train(
    data_dir: Optional[Path] = None,
    epochs: int = 50,
    batch_size: int = 32,
    lr: float = 1e-3,
    use_synthetic: bool = False,
):
    """Train the model."""
    if use_synthetic or (data_dir and not (data_dir / "human").exists()):
        print("Using synthetic training data for bootstrapping...")
        X, y = create_synthetic_dataset(n_samples=500)
    elif data_dir:
        X, y = load_custom_dataset(data_dir)
    else:
        X, y = create_synthetic_dataset(n_samples=500)

    print(f"Dataset: {len(X)} samples, {np.sum(y==0)} human, {np.sum(y==1)} AI")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    feature_dim = X.shape[1]
    dataset = VoiceDataset(X_scaled, y)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)

    model = VoiceAuthenticityModel(feature_dim=feature_dim, use_cnn=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for feat, label in loader:
            feat, label = feat.to(device), label.to(device)
            optimizer.zero_grad()
            logits = model(feat)
            loss = criterion(logits, label)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss/len(loader):.4f}")

    # Save
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / "voice_authenticity_model.pt"
    scaler_path = MODELS_DIR / "feature_scaler.pkl"

    torch.save({
        "model_state_dict": model.state_dict(),
        "feature_dim": feature_dim,
        "feature_names": None,
    }, model_path)

    with open(scaler_path, "wb") as f:
        pickle.dump(scaler, f)

    print(f"Model saved to {model_path}")
    print(f"Scaler saved to {scaler_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic data for bootstrapping")
    args = parser.parse_args()
    train(
        data_dir=args.data_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        use_synthetic=args.synthetic,
    )
