"""Train an MLP on fixed encoder representations for classification or regression."""
from __future__ import annotations

import argparse
import csv
import json

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, mean_absolute_error, mean_squared_error, r2_score, roc_auc_score
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from .data import ProfileTable
from .model import FrozenEncoderMLP
from .runtime import (checkpoint_payload, device_for, extract_features, file_sha256, load_encoder,
                      new_output, run_metadata, seed_everything, write_json, save_checkpoint, mark_complete)


def classification_metrics(y, logits):
    probabilities = torch.softmax(torch.as_tensor(logits), dim=1).numpy()
    result = {"accuracy": float(accuracy_score(y, probabilities.argmax(1))), "auroc": None}
    if len(np.unique(y)) == probabilities.shape[1]:
        result["auroc"] = float(roc_auc_score(y, probabilities[:, 1]) if probabilities.shape[1] == 2
                                else roc_auc_score(y, probabilities, multi_class="ovr", average="macro"))
    return result, probabilities


def regression_metrics(y, prediction):
    rho = float(spearmanr(y, prediction).statistic) if len(y) > 1 and np.std(y) > 0 and np.std(prediction) > 0 else None
    r2 = float(r2_score(y, prediction)) if len(y) > 1 and np.var(y) > 0 else None
    return {"mae": float(mean_absolute_error(y, prediction)),
            "rmse": float(np.sqrt(mean_squared_error(y, prediction))), "r2": r2, "spearman_rho": rho}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--task", choices=("classification", "regression"), required=True)
    parser.add_argument("--label", default="label", help="Column in metadata.csv")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--encoder-batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--balance-classes", action="store_true", help="Sample training classes with equal expected frequency")
    parser.add_argument("--selection-metric", choices=("loss", "auroc"), default="loss")
    parser.add_argument("--patience", type=int, default=0, help="Early stopping epochs; 0 disables early stopping")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.encoder_batch_size) < 1 or args.lr <= 0 or args.weight_decay < 0 or args.patience < 0:
        raise ValueError("Epochs, batch sizes and learning rate must be positive")
    seed_everything(args.seed)
    device = device_for(args.device)
    table = ProfileTable(args.data)
    encoder, taxonomy, saved = load_encoder(args.checkpoint, table.taxonomy)
    labels = [r.get(args.label, "").strip() for r in table.metadata]
    if any(not label for label in labels):
        raise ValueError(f"Every sample needs a value in metadata column {args.label}")
    train_rows = table.splits["train"]
    if any(len(rows) == 0 for rows in table.splits.values()):
        raise ValueError("Downstream training requires nonempty train, val, and test splits")
    classes, mean, scale = None, 0.0, 1.0
    if args.task == "classification":
        classes = sorted({labels[i] for i in train_rows})
        if len(classes) < 2 or not set(labels).issubset(classes):
            raise ValueError("Training must contain every class and at least two classes")
        y = np.array([classes.index(label) for label in labels], dtype=np.int64)
    else:
        if args.balance_classes or args.selection_metric == "auroc":
            raise ValueError("Class balancing and AUROC selection require classification")
        y = np.array(labels, dtype=np.float64)
        if not np.isfinite(y).all():
            raise ValueError("Regression targets must be finite")
        mean, scale = float(y[train_rows].mean()), float(y[train_rows].std())
        scale = scale if scale > 0 else 1.0
    output = new_output(args.output)
    write_json(output / "run.json", {
        **run_metadata(args.data, table, device), "task": args.task, "label": args.label,
        "seed": args.seed, "epochs": args.epochs, "batch_size": args.batch_size,
        "encoder_batch_size": args.encoder_batch_size, "lr": args.lr, "weight_decay": args.weight_decay,
        "checkpoint_sha256": file_sha256(args.checkpoint), "encoder_frozen": True,
        "classes": classes, "target_mean": mean, "target_scale": scale,
        "balance_classes": args.balance_classes, "selection_metric": args.selection_metric, "patience": args.patience,
    })
    features, rows = {}, {}
    # Fixed eval-mode representations can be reused across all MLP epochs.
    for split in ("train", "val"):
        features[split], rows[split] = extract_features(encoder, table, split, device, args.encoder_batch_size, saved["input_eps"])
    predictor = FrozenEncoderMLP(encoder, len(classes) if classes else 1)
    predictor.encoder.cpu()
    head = predictor.head.to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    def target(indices):
        if classes:
            return torch.tensor(y[indices], dtype=torch.long)
        return torch.tensor((y[indices] - mean) / scale, dtype=torch.float32)[:, None]
    loss_fn = F.cross_entropy if classes else F.mse_loss
    sampler = None
    if args.balance_classes:
        train_labels = y[rows["train"]]
        weights = 1.0 / np.bincount(train_labels)[train_labels]
        sampler = WeightedRandomSampler(weights, len(weights), replacement=True,
                                         generator=torch.Generator().manual_seed(args.seed))
    loader = DataLoader(TensorDataset(features["train"], target(rows["train"])), batch_size=args.batch_size,
                        shuffle=sampler is None, sampler=sampler, generator=torch.Generator().manual_seed(args.seed))
    val_loader = DataLoader(TensorDataset(features["val"], target(rows["val"])), batch_size=args.batch_size)
    best, history, stale = float("inf"), [], 0
    for epoch in range(1, args.epochs + 1):
        head.train()
        total = 0.0
        for x, label in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(head(x.to(device)), label.to(device))
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite MLP loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            total += float(loss.detach()) * len(x)
        head.eval()
        val_total = 0.0
        validation_logits = []
        with torch.inference_mode():
            for x, label in val_loader:
                logits = head(x.to(device))
                val_total += float(loss_fn(logits, label.to(device))) * len(x)
                validation_logits.append(logits.cpu())
        val_loss = val_total / len(features["val"])
        if not np.isfinite(val_loss):
            raise FloatingPointError("Nonfinite validation loss")
        result = {"epoch": epoch, "train_loss": total / len(features["train"]), "val_loss": val_loss}
        score = val_loss
        if classes:
            val_metrics, _ = classification_metrics(y[rows["val"]], torch.cat(validation_logits).numpy())
            result["val_auroc"] = val_metrics["auroc"]
            if args.selection_metric == "auroc":
                if val_metrics["auroc"] is None:
                    raise ValueError("AUROC checkpoint selection requires every class in validation")
                score = -val_metrics["auroc"]
        history.append(result)
        print(json.dumps(result), flush=True)
        stale += 1
        if score < best:
            best, stale = score, 0
            checkpoint = checkpoint_payload(encoder, taxonomy, saved["input_eps"])
            checkpoint.update(head_state_dict={k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
                              task=args.task, classes=classes, label=args.label,
                              target_mean=mean, target_scale=scale, epoch=epoch, validation_loss=val_loss,
                              selection_metric=args.selection_metric, selection_score=score)
            save_checkpoint(output / "best.pt", checkpoint)
        write_json(output / "history.json", history)
        if args.patience > 0 and stale >= args.patience:
            break
    selected = torch.load(output / "best.pt", map_location="cpu", weights_only=True)
    head.load_state_dict(selected["head_state_dict"])
    features["test"], rows["test"] = extract_features(encoder, table, "test", device, args.encoder_batch_size, saved["input_eps"])
    head.eval()
    with torch.inference_mode():
        prediction = torch.cat([head(x.to(device)).cpu() for x in features["test"].split(args.batch_size)]).numpy()
    if not np.isfinite(prediction).all():
        raise FloatingPointError("Nonfinite test predictions")
    truth = y[rows["test"]]
    if classes:
        metrics, values = classification_metrics(truth, prediction)
        columns = [f"probability_{c}" for c in classes]
    else:
        values = prediction * scale + mean
        metrics, columns = regression_metrics(truth, values[:, 0]), ["prediction"]
    write_json(output / "test_metrics.json", {"selected_epoch": selected["epoch"], "n_test": len(truth), **metrics})
    with (output / "test_predictions.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sample_id", "target", *columns])
        for row, value in zip(rows["test"], values):
            writer.writerow([table.metadata[row]["sample_id"], labels[row], *value.tolist()])
    mark_complete(output)
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
