"""Shared run configuration, checkpoint loading, and feature extraction."""
from __future__ import annotations

import hashlib
import json
import random
import os
import tempfile
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from . import __version__
from .data import INPUT_KEYS, ProfileDataset, collate
from .model import EncoderConfig, TaxonomyAwareEncoder
from .taxonomy import Taxonomy

FORMAT = "taxomfm-demo-v1"


def seed_everything(seed):
    if seed < 0:
        raise ValueError("seed must be nonnegative")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def device_for(name):
    name = ("cuda" if torch.cuda.is_available() else "cpu") if name == "auto" else name
    device = torch.device(name)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("This demo supports CPU and CUDA")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    return device


def move_batch(batch, device):
    moved = {k: batch[k].to(device) for k in INPUT_KEYS}
    if "targets" in batch:
        moved["targets"] = {k: v.to(device) for k, v in batch["targets"].items()}
    return moved


def write_json(path, value):
    content = json.dumps(value, indent=2, allow_nan=False) + "\n"
    _atomic_write(path, lambda p: p.write_text(content, encoding="utf-8"))


def _atomic_write(path, writer):
    path = Path(path)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    os.close(fd)
    temporary = Path(temporary)
    try:
        writer(temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def save_checkpoint(path, payload):
    def write(temporary):
        # A file object keeps the torch archive's internal name independent of
        # the randomly named temporary file, preserving checkpoint hashes.
        with temporary.open("wb") as f:
            torch.save(payload, f)
    _atomic_write(path, write)


def mark_complete(folder):
    folder = Path(folder)
    names = ("best.pt", "run.json", "history.json", "test_metrics.json", "test_predictions.csv")
    write_json(folder / "complete.json", {"artifacts": {name: file_sha256(folder / name) for name in names}})


def completed_run(folder):
    folder = Path(folder)
    marker = folder / "complete.json"
    if not marker.exists():
        return False
    saved = json.loads(marker.read_text())["artifacts"]
    expected = {"best.pt", "run.json", "history.json", "test_metrics.json", "test_predictions.csv"}
    if set(saved) != expected:
        raise ValueError(f"Incomplete completion manifest: {folder}")
    for name, digest in saved.items():
        if not (folder / name).is_file() or file_sha256(folder / name) != digest:
            raise ValueError(f"Completed run artifact is missing or changed: {folder / name}")
    return True


def new_output(path):
    path = Path(path)
    if path.exists() and any(path.iterdir()):
        raise ValueError(f"Output directory is not empty: {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run_metadata(folder, table, device):
    return {
        "version": __version__, "torch": str(torch.__version__), "numpy": str(np.__version__),
        "device": str(device),
        "input_sha256": {name: file_sha256(Path(folder) / name)
                         for name in ("taxonomy.csv", "abundance.csv", "abundance.npz", "abundance_axes.npz", "metadata.csv")
                         if (Path(folder) / name).exists()},
        "splits": {name: [table.metadata[i]["sample_id"] for i in rows]
                   for name, rows in table.splits.items()},
    }


def checkpoint_payload(encoder, taxonomy, eps):
    return {"format": FORMAT, "encoder_config": asdict(encoder.cfg),
            "encoder_state_dict": {k: v.detach().cpu().clone() for k, v in encoder.state_dict().items()},
            "taxonomy": taxonomy.rows, "input_eps": float(eps)}


def load_encoder(checkpoint, taxonomy=None):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved.get("format") != FORMAT:
        raise ValueError("Expected a checkpoint written by this demo")
    saved_taxonomy = Taxonomy(saved["taxonomy"])
    if taxonomy is not None and saved_taxonomy.rows != taxonomy.rows:
        raise ValueError("Checkpoint taxonomy and node IDs do not match the input taxonomy")
    encoder = TaxonomyAwareEncoder(EncoderConfig(**saved["encoder_config"]))
    encoder.load_state_dict(saved["encoder_state_dict"], strict=True)
    return encoder, saved_taxonomy, saved


def extract_features(encoder, table, split, device, batch_size, eps):
    dataset = ProfileDataset(table, split, eps=eps)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate)
    encoder.requires_grad_(False).eval().to(device)
    features, rows = [], []
    with torch.inference_mode():
        for batch in loader:
            z = encoder(move_batch(batch, device))["sample_embedding"]
            if not torch.isfinite(z).all():
                raise FloatingPointError("Nonfinite encoder output")
            features.append(z.cpu())
            rows.extend(batch["rows"].tolist())
    return torch.cat(features), np.array(rows, dtype=np.int64)
