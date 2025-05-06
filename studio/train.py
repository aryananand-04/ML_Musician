"""Fit, select and calibrate a timing model on song-disjoint splits."""

import argparse
import json
from pathlib import Path
import random
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from studio.data import DEFAULT_DATA, SEED, frame_labels, variants
from studio.model import CHECKPOINT, SCHEMA, TimingCNN, decode, events
from studio.signal import MAX_MS, features


def cached_rows(data, split, clips, seed, original=False):
    # Arrays live in memory during the run. This avoids re-computing FFTs each epoch.
    inputs, labels, catalog = [], [], []
    current = None
    if original:
        from studio.originals import variants as original_variants
        from studio.signal import evidence_from_stems
        items = ((row, mix, control, isolated, drums, evidence_from_stems(isolated, drums, mix, row["target"]))
                 for row, mix, control, isolated, drums in original_variants(split))
    else:
        items = variants(data, (split,), clips, seed)
    for row, mix, _control, _isolated, _drums, evidence in items:
        if current != row["track"]:
            current = row["track"]
            print(f"Features {split}/{current}", flush=True)
        inputs.append(features(mix, row["target"]))
        labels.append(frame_labels(row, evidence))
        catalog.append(row)
    if not catalog:
        raise ValueError(f"No {split} data in {data}. Run studio.data fetch.")
    return torch.from_numpy(np.stack(inputs)), torch.from_numpy(np.stack(labels)), catalog


def loss_for(raw, labels):
    event, offset, evidence, valid = labels.unbind(dim=-1)
    detection = F.binary_cross_entropy_with_logits(raw[..., 0], event, reduction="none")
    # Quiet or masked frames cannot teach whether audible timing changed.
    detect_weight = valid * (0.15 + 0.85 * evidence) * (1 + event * 1.1)
    detection = (detection * detect_weight).sum() / detect_weight.sum().clamp(min=1)
    timing = F.smooth_l1_loss(raw[..., 1].tanh(), offset / MAX_MS, beta=0.15, reduction="none")
    timing_weight = valid * evidence * (0.03 + 0.97 * event)
    timing = (timing * timing_weight).sum() / timing_weight.sum().clamp(min=1)
    support = F.binary_cross_entropy_with_logits(raw[..., 2], evidence)
    return detection + 1.2 * timing + 0.35 * support


def iou(prediction, truth):
    if truth is None:
        return 0.0
    start, end = prediction["start"], prediction["end"]
    intersection = max(0, min(end, truth[1]) - max(start, truth[0]))
    return intersection / (max(end, truth[1]) - min(start, truth[0]))


def fit_threshold(rows, curves, baseline=False):
    best_key = (-1.0, -1.0)
    chosen = None
    minimum_evidence = (0.08, 0.16, 0.26) if baseline else (0.26, 0.38, 0.50)
    thresholds = (0.05, 0.10, 0.18, 0.26, 0.36, 0.48, 0.60) if baseline else (0.25, 0.35, 0.45, 0.52, 0.60, 0.68, 0.76)
    for gate in minimum_evidence:
        for threshold in thresholds:
            tp = fp = fn = control_fp = 0
            for row, curve in zip(rows, curves, strict=True):
                predictions, _ = events(curve, threshold, gate)
                true = any(iou(event, row["region"]) >= 0.3 for event in predictions)
                tp += int(true)
                fp += len(predictions) - int(true)
                fn += int(row["region"] is not None and not true)
                control_fp += len(predictions) if row["region"] is None else 0
            f1 = 2 * tp / max(2 * tp + fp + fn, 1)
            key = (f1, -control_fp)
            if key > best_key:
                best_key = key
                chosen = {"threshold": threshold, "evidence_threshold": gate, "f1": round(f1, 4),
                          "false_alarms": control_fp, "iou_threshold": 0.3}
    return chosen


def train(data, out, epochs, batch, clips, seed, device, original=False, width=40):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(4)
    x, y, training = cached_rows(data, "train", clips, seed, original)
    vx, vy, validation = cached_rows(data, "validation", clips, seed, original)
    loader = DataLoader(TensorDataset(x, y), batch_size=batch, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    model = TimingCNN(width).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.003)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=0.0002)
    history, weights, lowest, best_epoch = [], None, float("inf"), None
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0
        for samples, labels in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_for(model(samples.to(device)), labels.to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            total += loss.item() * len(samples)
        model.eval()
        with torch.inference_mode():
            validation_loss = sum(loss_for(model(samples.to(device)), labels.to(device)).item() * len(samples)
                                  for samples, labels in zip(vx.split(batch), vy.split(batch), strict=True)) / len(vx)
        record = {"epoch": epoch, "train_loss": round(total / len(x), 5), "validation_loss": round(validation_loss, 5)}
        history.append(record)
        print(json.dumps(record), flush=True)
        if validation_loss < lowest:
            lowest = validation_loss
            weights = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            best_epoch = epoch
        lr.step()
    model.load_state_dict(weights)
    with torch.inference_mode():
        curves = np.concatenate([decode(model(samples.to(device))).cpu().numpy() for samples in vx.split(batch)])
    calibration = fit_threshold(validation, curves)
    result = {
        "schema": SCHEMA, "width": width, "weights": weights, "calibration": calibration, "seed": seed,
        "clips_per_song": clips, "history": history, "best_epoch": best_epoch, "torch": str(torch.__version__),
        "train_examples": len(training), "validation_examples": len(validation),
        "train_songs": sorted({row["track"] for row in training}),
        "validation_songs": sorted({row["track"] for row in validation}),
        "train_song_ids": sorted({row["uuid"] for row in training}),
        "validation_song_ids": sorted({row["uuid"] for row in validation}),
        "source": "original-midi-and-stem" if original else "local-stems",
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=out.parent, delete=False) as tmp:
        path = Path(tmp.name)
        try:
            torch.save(result, tmp)
            tmp.flush()
            path.replace(out)
        finally:
            path.unlink(missing_ok=True)
    print(json.dumps({"model": str(out), "calibration": calibration, "best_epoch": best_epoch}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out", type=Path, default=CHECKPOINT)
    parser.add_argument("--epochs", type=int, default=12, choices=range(1, 101), metavar="N")
    parser.add_argument("--batch", type=int, default=16, choices=range(1, 65), metavar="N")
    parser.add_argument("--clips", type=int, default=3, choices=range(1, 11), metavar="N")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--device", default="cpu", choices=("cpu", "mps", "cuda"))
    parser.add_argument("--original", action="store_true", help="Train on the built-in original compositions.")
    parser.add_argument("--width", type=int, default=40, choices=(16, 24, 32, 40, 48))
    args = parser.parse_args()
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS is unavailable. Use --device cpu.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu.")
    train(args.data, args.out, args.epochs, args.batch, args.clips, args.seed, args.device, args.original, args.width)


if __name__ == "__main__":
    main()
