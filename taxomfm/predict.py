"""Apply a saved downstream MLP to new samples without training."""
import argparse
import csv

import torch

from .data import ProfileTable
from .model import FrozenEncoderMLP
from .runtime import device_for, extract_features, load_encoder, new_output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.batch_size < 1:
        raise ValueError("batch-size must be positive")
    table = ProfileTable(args.data)
    encoder, _, saved = load_encoder(args.checkpoint, table.taxonomy)
    if "head_state_dict" not in saved:
        raise ValueError("Prediction requires a downstream checkpoint with a trained MLP")
    device = device_for(args.device)
    classes = saved["classes"]
    predictor = FrozenEncoderMLP(encoder, len(classes) if classes else 1).eval()
    predictor.head.load_state_dict(saved["head_state_dict"])
    features, rows = extract_features(encoder, table, args.split, device, args.batch_size, saved["input_eps"])
    head = predictor.head.to(device).eval()
    with torch.inference_mode():
        values = torch.cat([head(x.to(device)).cpu() for x in features.split(args.batch_size)])
        if classes:
            values = values.softmax(dim=1)
        else:
            values = values * saved["target_scale"] + saved["target_mean"]
    if not torch.isfinite(values).all():
        raise FloatingPointError("Nonfinite predictions")
    output = new_output(args.output)
    columns = [f"probability_{c}" for c in classes] if classes else ["prediction"]
    with (output / "predictions.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sample_id", *columns])
        for row, value in zip(rows, values):
            writer.writerow([table.metadata[row]["sample_id"], *value.tolist()])
    print(f"Saved {len(rows)} predictions to {output}")


if __name__ == "__main__":
    main()
