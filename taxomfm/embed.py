"""Export sample representations from a pretrained or downstream checkpoint."""
import argparse

import numpy as np

from .data import ProfileTable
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
    features, rows = extract_features(encoder, table, args.split, device_for(args.device), args.batch_size, saved["input_eps"])
    output = new_output(args.output)
    np.save(output / "embeddings.npy", features.numpy(), allow_pickle=False)
    (output / "sample_ids.txt").write_text("\n".join(table.metadata[i]["sample_id"] for i in rows) + "\n")
    print(f"Saved {len(rows)} representations of dimension {features.shape[1]} to {output}")


if __name__ == "__main__":
    main()
