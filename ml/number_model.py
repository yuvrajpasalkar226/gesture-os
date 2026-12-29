import numpy as np
import torch
import torch.nn as nn

INPUT_DIM = 78
NUM_CLASSES = 10

_EXTRA_PAIRS = (
    # Wrist to all 5 fingertips (extension reach)
    (0, 4), (0, 8), (0, 12), (0, 16), (0, 20),
    # Adjacent fingertip gaps (finger spread / touch)
    (4, 8), (8, 12), (12, 16), (16, 20),
    # Thumb tip to middle, ring, pinky tips (critical for single-hand 6, 7, 8, 9)
    (4, 12), (4, 16), (4, 20),
    # Thumb tip to palm knuckles
    (4, 5), (4, 9), (4, 17),
)


def extract_features_from_norm63(norm63: np.ndarray) -> np.ndarray:
    """Converts a 63D wrist-centered, palm-scaled landmark vector into a 78D feature vector."""
    pts = norm63.reshape(21, 3).astype(np.float32)
    extras = [float(np.linalg.norm(pts[a] - pts[b])) for a, b in _EXTRA_PAIRS]
    return np.concatenate([pts.flatten(), np.array(extras, dtype=np.float32)], axis=0)


def extract_features_batch(norm63_batch: np.ndarray) -> np.ndarray:
    """Vectorized 63D -> 78D conversion for fast training."""
    pts = norm63_batch.reshape(-1, 21, 3).astype(np.float32)
    dists = [np.linalg.norm(pts[:, a, :] - pts[:, b, :], axis=1, keepdims=True) for a, b in _EXTRA_PAIRS]
    return np.concatenate([pts.reshape(-1, 63), *dists], axis=1)


class DigitClassifierNet(nn.Module):
    def __init__(self, in_dim: int = INPUT_DIM, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(0.15),
        )
        self.res_block = nn.Sequential(
            nn.Linear(128, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, 128),
            nn.BatchNorm1d(128),
        )
        self.act = nn.GELU()
        self.head = nn.Sequential(
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        h = self.act(h + self.res_block(h))
        return self.head(h)