import os
import sys
import math
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ml.number_model import DigitClassifierNet, extract_features_batch

DATASET_PATH = os.path.join("data", "numbers_dataset.npz")
MODEL_OUT_PATH = os.path.join("assets", "number_classifier.pt")


def augment_norm63(X: np.ndarray, y: np.ndarray, copies: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Augments 63D normalized landmarks with L/R mirroring, 2D rotation, scale, and Gaussian noise."""
    rng = np.random.default_rng(42)
    X_out = [X]
    y_out = [y]

    # Exact horizontal mirror so a single-hand dataset works on BOTH Left and Right hands
    mirrored = X.reshape(-1, 21, 3).copy()
    mirrored[:, :, 0] *= -1.0
    X_out.append(mirrored.reshape(-1, 63))
    y_out.append(y)

    base_X = np.concatenate(X_out, axis=0)
    base_y = np.concatenate(y_out, axis=0)

    aug_X = [base_X]
    aug_y = [base_y]

    for _ in range(copies):
        pts = base_X.reshape(-1, 21, 3).copy()
        n = pts.shape[0]

        # Random Z-plane rotation (-15 to +15 deg)
        angles = rng.uniform(-math.radians(15.0), math.radians(15.0), size=n)
        cos_a = np.cos(angles)[:, None]
        sin_a = np.sin(angles)[:, None]
        x_old = pts[:, :, 0].copy()
        y_old = pts[:, :, 1].copy()
        pts[:, :, 0] = x_old * cos_a - y_old * sin_a
        pts[:, :, 1] = x_old * sin_a + y_old * cos_a

        # Random slight scale & landmark jitter
        scales = rng.uniform(0.92, 1.08, size=(n, 1, 1)).astype(np.float32)
        noise = rng.normal(0.0, 0.014, size=pts.shape).astype(np.float32)
        pts = pts * scales + noise
        pts[:, 0, :] = 0.0  # Keep wrist anchored at origin

        aug_X.append(pts.reshape(-1, 63))
        aug_y.append(base_y)

    return np.concatenate(aug_X, axis=0).astype(np.float32), np.concatenate(aug_y, axis=0).astype(np.int64)


def main():
    if not os.path.exists(DATASET_PATH):
        print(f"Dataset not found at {DATASET_PATH}. Run 'python ml/collect_numbers.py' first.")
        return

    npz = np.load(DATASET_PATH)
    X_raw, y_raw = npz["X"], npz["y"]

    # Temporal 80/20 split per digit so validation tests unseen hand positions
    train_X_list, train_y_list = [], []
    val_X_list, val_y_list = [], []

    missing = []
    for d in range(10):
        idx = np.where(y_raw == d)[0]
        if len(idx) < 10:
            missing.append(d)
            continue
        split = max(1, int(len(idx) * 0.80))
        train_X_list.append(X_raw[idx[:split]])
        train_y_list.append(y_raw[idx[:split]])
        val_X_list.append(X_raw[idx[split:]])
        val_y_list.append(y_raw[idx[split:]])

    if missing:
        print(f"Warning: digits {missing} have fewer than 10 samples. Record all 0-9 for full accuracy.")

    X_tr_63 = np.concatenate(train_X_list, axis=0)
    y_tr = np.concatenate(train_y_list, axis=0)
    X_va_63 = np.concatenate(val_X_list, axis=0)
    y_va = np.concatenate(val_y_list, axis=0)

    # Also mirror validation set so accuracy reflects both Left & Right hands
    X_va_m = X_va_63.reshape(-1, 21, 3).copy()
    X_va_m[:, :, 0] *= -1.0
    X_va_63 = np.concatenate([X_va_63, X_va_m.reshape(-1, 63)], axis=0)
    y_va = np.concatenate([y_va, y_va], axis=0)

    X_tr_aug, y_tr_aug = augment_norm63(X_tr_63, y_tr, copies=8)

    X_tr_feat = extract_features_batch(X_tr_aug)
    X_va_feat = extract_features_batch(X_va_63)

    mean = X_tr_feat.mean(axis=0).astype(np.float32)
    std = (X_tr_feat.std(axis=0) + 1e-6).astype(np.float32)

    X_tr_norm = (X_tr_feat - mean) / std
    X_va_norm = (X_va_feat - mean) / std

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on {device} | Train samples (augmented): {len(y_tr_aug)} | Val samples: {len(y_va)}")

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr_norm), torch.from_numpy(y_tr_aug)),
        batch_size=128,
        shuffle=True,
    )
    X_va_t = torch.from_numpy(X_va_norm).to(device)
    y_va_t = torch.from_numpy(y_va).to(device)

    model = DigitClassifierNet().to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=55)

    best_acc = 0.0
    best_state = None

    for epoch in range(1, 56):
        model.train()
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            preds = model(X_va_t).argmax(dim=1)
            acc = float((preds == y_va_t).float().mean().item())

        if acc >= best_acc:
            best_acc = acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if epoch % 10 == 0 or epoch == 55:
            print(f"Epoch {epoch:02d}/55 | Val Accuracy: {acc * 100:.2f}% (Best: {best_acc * 100:.2f}%)")

    os.makedirs(os.path.dirname(MODEL_OUT_PATH), exist_ok=True)
    torch.save(
        {
            "state_dict": best_state,
            "mean": mean,
            "std": std,
            "val_acc": best_acc,
        },
        MODEL_OUT_PATH,
    )
    print(f"\nSaved best model to {MODEL_OUT_PATH} (Val Accuracy: {best_acc * 100:.2f}%)")

    # Per-digit validation accuracy breakdown
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        preds = model(X_va_t).argmax(dim=1).cpu().numpy()
    print("\nPer-digit validation accuracy:")
    for d in range(10):
        mask = y_va == d
        if mask.any():
            d_acc = float((preds[mask] == d).mean()) * 100.0
            print(f"  Digit {d}: {d_acc:5.1f}% ({int(mask.sum())} val frames)")


if __name__ == "__main__":
    main()