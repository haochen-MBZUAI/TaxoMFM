"""Validated node vocabulary, hierarchy aggregation, and attention relations."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path

import numpy as np

LEVELS = ("species", "genus", "family", "order")
LEVEL_TO_ID = {"special": 0, "species": 1, "genus": 2, "family": 3, "order": 4}
PAD_NODE_ID, CLS_NODE_ID = 0, 1


class Rel(IntEnum):
    SELF = 0
    PARENT_CHILD = 1
    CHILD_PARENT = 2
    SIBLINGS_SAME_GENUS = 3
    SAME_FAMILY = 4
    SAME_ORDER = 5
    ANCESTOR_DESC_2 = 6
    ANCESTOR_DESC_3 = 7
    UNRELATED = 8
    CLS_TO_TAXON = 9
    TAXON_TO_CLS = 10
    PAD = 11


NUM_RELATIONS = len(Rel)


@dataclass(frozen=True)
class DecoderTransition:
    name: str
    child_level: str
    parent_level: str | None
    child_index: np.ndarray
    parent_index: np.ndarray
    child_node_ids: np.ndarray
    parent_node_ids: np.ndarray
    num_parents: int


class Taxonomy:
    """IDs 0 and 1 are reserved for PAD and CLS; taxon IDs start at 2."""
    def __init__(self, rows: list[dict]):
        self.rows = sorted([
            {"node_id": int(r["node_id"]), "name": str(r["name"]).strip(),
             "level": str(r["level"]),
             "parent_id": None if r["parent_id"] in (None, "") else int(r["parent_id"])}
            for r in rows
        ], key=lambda r: r["node_id"])
        ids = [r["node_id"] for r in self.rows]
        if ids != list(range(2, len(ids) + 2)):
            raise ValueError("Taxon node IDs must be unique and consecutive, starting at 2")
        self.num_nodes = len(ids) + 2
        self.by_id = {r["node_id"]: r for r in self.rows}
        for r in self.rows:
            if r["level"] not in LEVELS or not r["name"]:
                raise ValueError("Every taxon needs a name and a supported level")
            if r["level"] == "order":
                if r["parent_id"] is not None:
                    raise ValueError("Order nodes must have a blank parent_id")
            else:
                parent = self.by_id.get(r["parent_id"])
                expected = LEVELS[LEVELS.index(r["level"]) + 1]
                if parent is None or parent["level"] != expected:
                    raise ValueError(f"Invalid parent for taxon {r['name']}")
        self.node_ids = {level: np.array([r["node_id"] for r in self.rows
                                         if r["level"] == level], dtype=np.int64)
                         for level in LEVELS}
        self.names = {level: [self.by_id[int(i)]["name"] for i in ids]
                      for level, ids in self.node_ids.items()}
        for level, names in self.names.items():
            if not names or len(set(names)) != len(names):
                raise ValueError(f"{level} names must be nonempty and unique within the level")
        self.positions = {level: {int(n): i for i, n in enumerate(ids)}
                          for level, ids in self.node_ids.items()}
        self.parents = {
            child: np.array([self.positions[parent][self.by_id[int(n)]["parent_id"]]
                             for n in self.node_ids[child]], dtype=np.int64)
            for child, parent in zip(LEVELS[:-1], LEVELS[1:])
        }
        self.ancestors = {level: np.full(self.num_nodes, -1, dtype=np.int64)
                          for level in LEVELS[1:]}
        for node in ids:
            current = self.by_id[node]["parent_id"]
            while current is not None:
                r = self.by_id[current]
                self.ancestors[r["level"]][node] = current
                current = r["parent_id"]
        self.descendant_counts = self.aggregate(np.ones(len(self.names["species"])))

    @classmethod
    def from_csv(cls, path: str | Path):
        with Path(path).open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if not {"node_id", "name", "level", "parent_id"}.issubset(reader.fieldnames or []):
                raise ValueError("taxonomy.csv needs node_id,name,level,parent_id columns")
            return cls(list(reader))

    def aggregate(self, species: np.ndarray) -> dict[str, np.ndarray]:
        values = {"species": np.asarray(species, dtype=np.float64)}
        if values["species"].shape != (len(self.names["species"]),):
            raise ValueError("Species vector shape does not match taxonomy")
        for child, parent in zip(LEVELS[:-1], LEVELS[1:]):
            values[parent] = np.bincount(self.parents[child], weights=values[child],
                                         minlength=len(self.node_ids[parent]))
        return values

    def transitions(self) -> list[DecoderTransition]:
        specs = []
        for child, parent in (("order", None), ("family", "order"),
                              ("genus", "family"), ("species", "genus")):
            ids = self.node_ids[child]
            parent_index = np.zeros(len(ids), dtype=np.int64) if parent is None else self.parents[child]
            parent_nodes = np.zeros(len(ids), dtype=np.int64) if parent is None else self.node_ids[parent][parent_index]
            specs.append(DecoderTransition(
                f"{parent or 'root'}_to_{child}", child, parent, np.arange(len(ids)),
                parent_index.copy(), ids.copy(), parent_nodes.copy(),
                1 if parent is None else len(self.node_ids[parent])))
        return specs

    def relations(self, node_ids: np.ndarray) -> np.ndarray:
        """Build only the requested token submatrix, not a vocabulary-squared cache."""
        ids = np.asarray(node_ids)
        rank = np.array([LEVEL_TO_ID[self.by_id[int(n)]["level"]] if n > 1 else 0 for n in ids])
        rel = np.full((len(ids), len(ids)), Rel.UNRELATED, dtype=np.int64)
        for level, code in (("order", Rel.SAME_ORDER), ("family", Rel.SAME_FAMILY),
                            ("genus", Rel.SIBLINGS_SAME_GENUS)):
            anc = self.ancestors[level][ids]
            same = (anc[:, None] == anc[None, :]) & (anc[:, None] >= 0)
            if level == "genus":
                same &= (rank[:, None] == 1) & (rank[None, :] == 1)
            rel[same] = code
        for level in LEVELS[1:]:
            ancestor = self.ancestors[level][ids]
            child_parent = (ancestor[:, None] == ids[None, :]) & (ancestor[:, None] >= 0)
            distance = LEVEL_TO_ID[level] - rank[:, None]
            for dist in (1, 2, 3):
                selected = child_parent & (distance == dist)
                rel[selected] = Rel.CHILD_PARENT if dist == 1 else (Rel.ANCESTOR_DESC_2 if dist == 2 else Rel.ANCESTOR_DESC_3)
                rel[selected.T] = Rel.PARENT_CHILD if dist == 1 else (Rel.ANCESTOR_DESC_2 if dist == 2 else Rel.ANCESTOR_DESC_3)
        rel[ids == CLS_NODE_ID, :] = Rel.CLS_TO_TAXON
        rel[:, ids == CLS_NODE_ID] = Rel.TAXON_TO_CLS
        np.fill_diagonal(rel, Rel.SELF)
        rel[ids == PAD_NODE_ID, :] = Rel.PAD
        rel[:, ids == PAD_NODE_ID] = Rel.PAD
        return rel
