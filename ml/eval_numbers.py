import os
import sys
import time
from collections import Counter
import numpy as np
import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ml.number_model import DigitClassifierNet, extract_features_batch

DATASET_PATH = os.path.join("data", "numbers_dataset.npz")
MODEL_PATH = os.path.join("assets", "number_classifier.pt")


def main():
    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(f"Missing {DATASET_PATH}. Run ml/collect_numbers.py first.")
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Missing {MODEL_PATH}. Run ml/train_numbers.py first.")

    npz = np.load(DATASET_PATH)
    X_raw, y_raw = npz["X"], npz["y"]

    val_X_list, val_y_list = [], []
    skipped = []
    for d in range(10):
        idx = np.where(y_raw == d)[0]
        if len(idx) < 10:
            skipped.append(d)
            continue
        split = max(1, int(len(idx) * 0.80))
        val_X_list.append(X_raw[idx[split:]])
        val_y_list.append(y_raw[idx[split:]])

    if not val_X_list:
        raise RuntimeError("No digit had at least 10 samples to evaluate.")

    X_va_63 = np.concatenate(val_X_list, axis=0)
    y_va = np.concatenate(val_y_list, axis=0)

    # Mirror validation set to match Left & Right hand evaluation in train_numbers.py
    X_va_m = X_va_63.reshape(-1, 21, 3).copy()
    X_va_m[:, :, 0] *= -1.0
    X_va_63 = np.concatenate([X_va_63, X_va_m.reshape(-1, 63)], axis=0)
    y_va = np.concatenate([y_va, y_va], axis=0)

    ckpt = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    mean = ckpt["mean"].astype(np.float32)
    std = ckpt["std"].astype(np.float32)

    X_va_feat = extract_features_batch(X_va_63)
    X_va_norm = ((X_va_feat - mean) / std).astype(np.float32)

    model = DigitClassifierNet()
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    X_t = torch.from_numpy(X_va_norm)
    with torch.no_grad():
        t0 = time.perf_counter()
        probs = torch.softmax(model(X_t), dim=1).numpy()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

    preds = probs.argmax(axis=1)
    overall_acc = float((preds == y_va).mean()) * 100.0
    avg_conf = float(probs.max(axis=1).mean()) * 100.0

    print(f"Overall Val Accuracy (L+R mirrored): {overall_acc:.2f}% ({int((preds == y_va).sum())}/{len(y_va)})")
    print(f"Saved checkpoint val_acc:            {ckpt.get('val_acc', 0.0) * 100.0:.2f}%")
    print(f"Avg top-1 confidence:                {avg_conf:.1f}%")
    print(f"CPU inference speed:                 {elapsed_ms / len(y_va):.3f} ms/sample")
    if skipped:
        print(f"Skipped digits (<10 samples):        {skipped}")

    print("\nPer-digit validation accuracy:")
    for d in range(10):
        mask = y_va == d
        if mask.any():
            d_acc = float((preds[mask] == d).mean()) * 100.0
            print(f"  Digit {d}: {d_acc:5.1f}% ({int(mask.sum())} val frames)")

    confusions = Counter((int(t), int(p)) for t, p in zip(y_va, preds) if t != p)
    if confusions:
        print("\nTop confusions (true -> predicted):")
        for (t, p), cnt in confusions.most_common(8):
            print(f"  {t} -> {p}: {cnt} frames")


if __name__ == "__main__":
    main()