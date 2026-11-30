"""Small CSV interface and visible-composition tokenization."""
from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
from torch.utils.data import Dataset

from .taxonomy import CLS_NODE_ID, LEVELS, LEVEL_TO_ID, Rel, Taxonomy

INPUT_KEYS = ("node_ids", "level_ids", "abundance_feats", "mask_flags", "attention_mask", "relation_ids")


def normalize(values):
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 1 or not np.isfinite(x).all() or (x < 0).any() or not np.isfinite(x.sum()) or x.sum() <= 0:
        raise ValueError("Abundances must be finite, nonnegative, and have positive total mass")
    return x / x.sum()


class ProfileTable:
    def __init__(self, folder):
        folder = Path(folder)
        self.taxonomy = Taxonomy.from_csv(folder / "taxonomy.csv")
        with (folder / "metadata.csv").open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if not {"sample_id", "subject_id", "split"}.issubset(reader.fieldnames or []):
                raise ValueError("metadata.csv needs sample_id,subject_id,split columns")
            self.metadata = list(reader)
        if not self.metadata:
            raise ValueError("Metadata is empty")
        subjects, sample_ids = {}, set()
        for row in self.metadata:
            sid, subject, split = row["sample_id"].strip(), row["subject_id"].strip(), row["split"].strip()
            if not sid or sid in sample_ids or not subject or split not in ("train", "val", "test"):
                raise ValueError("Require unique sample IDs, nonempty subject IDs, and train/val/test splits")
            if subject in subjects and subjects[subject] != split:
                raise ValueError(f"Subject {subject} occurs in multiple splits")
            subjects[subject] = split
            sample_ids.add(sid)
            row.update(sample_id=sid, subject_id=subject, split=split)
        sparse_path = folder / "abundance.npz"
        if sparse_path.exists():
            if (folder / "abundance.csv").exists():
                raise ValueError("Supply abundance.npz or abundance.csv, not both")
            with np.load(folder / "abundance_axes.npz", allow_pickle=False) as axes:
                samples, species = axes["sample_ids"].tolist(), axes["species"].tolist()
            expected = [r["sample_id"] for r in self.metadata]
            if samples != expected or species != self.taxonomy.names["species"]:
                raise ValueError("Sparse abundance axes must exactly match metadata and taxonomy order")
            x = sp.load_npz(sparse_path).tocsr().astype(np.float64)
            x.sum_duplicates()
            x.eliminate_zeros()
            if x.shape != (len(expected), len(species)) or not np.isfinite(x.data).all() or (x.data < 0).any():
                raise ValueError("Invalid sparse abundance shape or values")
            sums = np.asarray(x.sum(axis=1)).ravel()
            if not np.isfinite(sums).all() or (sums <= 0).any():
                raise ValueError("Sparse abundance rows require positive finite mass")
            self.x = (sp.diags(1 / sums) @ x).tocsr()
            self.splits = {name: np.array([i for i, r in enumerate(self.metadata) if r["split"] == name], dtype=np.int64)
                           for name in ("train", "val", "test")}
            return
        with (folder / "abundance.csv").open(newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            header = next(reader, [])
            if not header or header[0] != "sample_id" or len(header) != len(set(header)):
                raise ValueError("abundance.csv must start with sample_id and have unique columns")
            species = self.taxonomy.names["species"]
            if set(header[1:]) != set(species):
                raise ValueError("Abundance species columns must match the taxonomy exactly")
            positions = [header.index(s) for s in species]
            profiles = {}
            for row in reader:
                if len(row) != len(header) or row[0].strip() in profiles:
                    raise ValueError("Invalid abundance row or duplicate sample ID")
                profiles[row[0].strip()] = normalize([float(row[i]) for i in positions])
        if set(profiles) != sample_ids:
            raise ValueError("Abundance and metadata sample IDs must match exactly")
        self.x = np.stack([profiles[r["sample_id"]] for r in self.metadata])
        self.splits = {name: np.array([i for i, r in enumerate(self.metadata) if r["split"] == name], dtype=np.int64)
                       for name in ("train", "val", "test")}

    def profile(self, row):
        if sp.issparse(self.x):
            return self.x.getrow(row).toarray().ravel()
        return self.x[row]


class Tokenizer:
    def __init__(self, taxonomy: Taxonomy, eps=1e-5):
        if not np.isfinite(eps) or eps <= 0:
            raise ValueError("eps must be positive")
        self.taxonomy, self.eps = taxonomy, float(eps)

    def from_visible(self, visible, hidden=()):
        """This boundary receives no hidden abundances or reconstruction targets."""
        t = self.taxonomy
        hidden = np.asarray(hidden, dtype=np.int64)
        if hidden.ndim != 1 or len(np.unique(hidden)) != len(hidden) or (hidden < 0).any() or (hidden >= len(t.names["species"])).any():
            raise ValueError("Hidden species indices must be unique and in range")
        visible = normalize(visible)
        if visible.shape != (len(t.names["species"]),) or np.any(visible[hidden] != 0):
            raise ValueError("Hidden species must have zero input abundance")
        exposed = t.aggregate(visible)
        mask = np.zeros(len(visible))
        mask[hidden] = 1
        hidden_counts = t.aggregate(mask)
        records = [(CLS_NODE_ID, 0, 0.0, 0)]
        for level in LEVELS:
            values = exposed[level]
            active = values > 0
            logs = np.log(values[active] + self.eps)
            clr = np.zeros_like(values)
            clr[active] = logs - logs.mean()
            keep = active | (hidden_counts[level] > 0)
            for i in np.flatnonzero(keep):
                count = hidden_counts[level][i]
                state = 0 if count == 0 else (1 if count == t.descendant_counts[level][i] else 2)
                records.append((int(t.node_ids[level][i]), LEVEL_TO_ID[level], clr[i], state))
        records.sort(key=lambda r: r[0])
        ids = np.array([r[0] for r in records])
        return {
            "node_ids": torch.tensor(ids, dtype=torch.long),
            "level_ids": torch.tensor([r[1] for r in records], dtype=torch.long),
            "abundance_feats": torch.tensor([[r[2]] for r in records], dtype=torch.float32),
            "mask_flags": torch.tensor([r[3] for r in records], dtype=torch.long),
            "relation_ids": torch.tensor(t.relations(ids), dtype=torch.long),
        }

    def encode(self, profile, hidden=()):
        visible = np.array(profile, dtype=np.float64, copy=True)
        visible[np.asarray(hidden, dtype=np.int64)] = 0
        return self.from_visible(visible, hidden)


class ProfileDataset(Dataset):
    def __init__(self, table, split, *, mask_rate=0.0, seed=42, eps=1e-5):
        if not 0 <= mask_rate < 1:
            raise ValueError("mask_rate must be in [0, 1)")
        self.table, self.rows = table, table.splits[split]
        if not len(self.rows):
            raise ValueError(f"The {split} split is empty")
        self.tokenizer = Tokenizer(table.taxonomy, eps)
        self.mask_rate, self.seed, self.epoch = mask_rate, seed, 0

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = int(self.rows[index])
        x, t = self.table.profile(row), self.table.taxonomy
        hidden = np.empty(0, dtype=np.int64)
        if self.mask_rate:
            active = x > 0
            eligible = []
            for level in ("family", "genus"):
                parents = t.ancestors[level][t.node_ids["species"]]
                detected = np.unique(parents[active])
                if len(detected) > 1:
                    eligible.append((parents, detected))
            if eligible:
                rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, row]))
                parents, detected = eligible[rng.integers(len(eligible))]
                count = min(len(detected) - 1, max(1, math.ceil(self.mask_rate * len(detected))))
                selected = rng.choice(detected, count, replace=False)
                hidden = np.flatnonzero(np.isin(parents, selected))
        item = self.tokenizer.encode(x, hidden)
        item["row"] = row
        if self.mask_rate:
            item["targets"] = {f"{level}_raw": torch.tensor(values, dtype=torch.float32)
                               for level, values in t.aggregate(x).items()}
        return item


def collate(items):
    batch_size, width = len(items), max(len(i["node_ids"]) for i in items)
    batch = {
        "node_ids": torch.zeros(batch_size, width, dtype=torch.long),
        "level_ids": torch.zeros(batch_size, width, dtype=torch.long),
        "abundance_feats": torch.zeros(batch_size, width, 1),
        "mask_flags": torch.zeros(batch_size, width, dtype=torch.long),
        "attention_mask": torch.zeros(batch_size, width, dtype=torch.bool),
        "relation_ids": torch.full((batch_size, width, width), int(Rel.PAD), dtype=torch.long),
        "rows": torch.tensor([i["row"] for i in items], dtype=torch.long),
    }
    for b, item in enumerate(items):
        n = len(item["node_ids"])
        for key in ("node_ids", "level_ids", "abundance_feats", "mask_flags"):
            batch[key][b, :n] = item[key]
        batch["attention_mask"][b, :n] = True
        batch["relation_ids"][b, :n, :n] = item["relation_ids"]
    if "targets" in items[0]:
        batch["targets"] = {key: torch.stack([i["targets"][key] for i in items]) for key in items[0]["targets"]}
    return batch
