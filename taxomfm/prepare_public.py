"""Prepare the fixed public corpus and three participant-separated demo tasks."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from .runtime import file_sha256, new_output, write_json
from .taxonomy import Taxonomy

RESOURCES = Path(__file__).parent / "resources"
TASKS = {"crohn": "Crohn's disease", "acute_diarrhea": "Acute diarrhea", "nafld": "NAFLD"}
SOURCES = {
    "cmd": ("cMD/abundance/species.tsv.gz", "cMD/metadata/sample_metadata.tsv.gz"),
    "gmhi": ("GMHI/abundance/species.tsv.gz", "GMHI/metadata/sample_metadata.tsv.gz"),
    "gmhi_validation": ("GMHI/abundance/validation_species.tsv.gz", "GMHI/metadata/validation_sample_metadata.tsv.gz"),
    "gmwi2": ("GMWI2/abundance/species.tsv.gz", "GMWI2/metadata/sample_metadata.tsv.gz"),
    "gmwi2_test": ("GMWI2/abundance/test_dataset/species.tsv.gz", "GMWI2/metadata/test_dataset_sample_metadata.tsv.gz"),
}
PRIORITY = {s: i for i, s in enumerate(("gmwi2", "gmwi2_test", "cmd", "gmhi", "gmhi_validation"))}
EMPTY = {"", "na", "nan", "none", "unknown", "not available", "not provided"}


def read_rows(path, delimiter=","):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter=delimiter))


def write_rows(path, rows, fields):
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def canonical_species(name):
    name = str(name).strip().split("|")[-1]
    if name.startswith("s__"):
        name = name[3:]
    elif name.startswith(("k__", "p__", "c__", "o__", "f__", "g__", "t__")):
        return None
    name = name.strip().replace(" ", "_")
    if name.lower() in EMPTY or name.lower().endswith(("_unclassified", "_sp")):
        return None
    return "s__" + name


def phenotype(value):
    value = str(value).strip().lower().replace("’", "'")
    if value in ("healthy", "control"):
        return "healthy"
    if value in ("crohns disease", "crohn's disease"):
        return "crohn"
    if value in ("acute_diarrhoea", "acute diarrhea", "acute diarrhoea"):
        return "acute_diarrhea"
    if value in ("nafld", "nonalcoholic fatty liver disease", "non-alcoholic fatty liver disease"):
        return "nafld"
    # Generic fatty_liver and IBD labels do not identify a specific task case.
    return "unknown" if value in EMPTY else "other"


def study_scope(value):
    value = value.strip()
    match = re.fullmatch(r"(.+?)[ _\(]+((?:19|20)\d{2})\)?(.*)", value)
    if not match:
        return value.lower()
    # Keep cohort suffixes: ThomasAM_2018a and ThomasAM_2018b are distinct.
    author = re.sub(r"(?<=[a-z])[A-Z]+$", "", match[1].strip())
    author = re.sub(r"[^a-z0-9]", "", author.lower())
    suffix = match[3].strip(" _").lower()
    return author + match[2] + (":" + suffix if suffix else "")


def identity_tokens(source, row):
    """Accession aliases are global; local sample/subject names are study-scoped."""
    study = row.get("study_name") or row.get("Author (year)") or row.get("Study_ID") or source
    scope = study_scope(study)
    id_fields = ["sample_id", "original_sample_id", "NCBI_accession", "Sample Accession or Sample ID",
                 "Sample title (ENA/SRA)", "Sample title (Paper)", "subject_id", "Subject Id (If available)"]
    tokens = []
    for field in id_fields:
        value = row.get(field, "").strip()
        if value.lower() in EMPTY:
            continue
        tokens.extend("accession:" + s.upper() for s in re.findall(r"\b(?:SAM[NED][A-Z]*\d+|[SED]RR\d+|[SED]RS\d+)\b", value, re.I))
        # Never equate generic identifiers such as "1" across unrelated studies.
        if field != "NCBI_accession":
            kind = "subject" if field in ("subject_id", "Subject Id (If available)") else "sample"
            tokens.append(kind + ":" + scope + ":" + value)
    return tokens


def identity_groups(records):
    parent = list(range(len(records)))
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    seen = {}
    for i, row in enumerate(records):
        for token in row["tokens"]:
            if token in seen:
                a, b = root(i), root(seen[token])
                parent[max(a, b)] = min(a, b)
            else:
                seen[token] = i
    groups = defaultdict(list)
    for i in range(len(records)):
        groups[root(i)].append(i)
    return list(groups.values())


def assign_splits(rows, seed=42):
    """One 70/15/15 split shared by pretraining and all three tasks."""
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row["phenotype"]].append(i)
    for label, indices in sorted(groups.items()):
        indices.sort(key=lambda i: rows[i]["subject_id"])
        rng = np.random.default_rng(np.random.SeedSequence([seed, int(hashlib.sha256(label.encode()).hexdigest()[:8], 16)]))
        indices = np.asarray(indices)[rng.permutation(len(indices))]
        n = len(indices)
        n_test, n_val = max(1, round(n * .15)), max(1, round(n * .15))
        if n < 3:
            raise ValueError(f"Too few participants to split stratum {label}: {n}")
        for j, i in enumerate(indices):
            rows[i]["split"] = "test" if j < n_test else ("val" if j < n_test + n_val else "train")
    return rows


def read_matrix(path, chosen, species):
    positions = {name: i for i, name in enumerate(species)}
    row_indices, col_indices, values = [], [], []
    original_mass, retained_mass = np.zeros(len(chosen)), np.zeros(len(chosen))
    with gzip.open(path, "rt", newline="") as f:
        reader = csv.reader(f, delimiter="\t")
        header = next(reader)[1:]
        if len(set(header)) != len(header):
            raise ValueError(f"Duplicate sample headers: {path}")
        lookup = {name: i for i, name in enumerate(header)}
        missing = set(chosen) - set(header)
        if missing:
            raise ValueError(f"{path}: missing {len(missing)} requested samples, e.g. {sorted(missing)[:3]}")
        cols = [lookup[s] + 1 for s in chosen]
        for row in reader:
            if len(row) != len(header) + 1:
                raise ValueError(f"Malformed abundance row in {path}")
            x = np.array([float(row[j]) for j in cols], dtype=np.float64)
            if not np.isfinite(x).all() or (x < 0).any():
                raise ValueError(f"Invalid abundance values in {path}")
            original_mass += x
            name = canonical_species(row[0])
            if name not in positions:
                continue
            retained_mass += x
            nz = np.flatnonzero(x)
            row_indices.extend(nz.tolist())
            col_indices.extend([positions[name]] * len(nz))
            values.extend(x[nz].tolist())
    matrix = sp.csr_matrix((values, (row_indices, col_indices)), shape=(len(chosen), len(species)))
    matrix.sum_duplicates()
    coverage = np.divide(retained_mass, original_mass, out=np.zeros_like(retained_mass), where=original_mass > 0)
    return matrix, coverage


def write_dataset(folder, rows, matrix, taxonomy):
    folder.mkdir(parents=True)
    shutil.copyfile(RESOURCES / "taxonomy.csv", folder / "taxonomy.csv")
    write_rows(folder / "metadata.csv", rows,
               ["sample_id", "subject_id", "split", "label", "source", "study", "phenotype"])
    sp.save_npz(folder / "abundance.npz", matrix.astype(np.float32))
    np.savez_compressed(folder / "abundance_axes.npz", sample_ids=np.array([r["sample_id"] for r in rows]),
                        species=np.array(taxonomy.names["species"]))


def prepare(root, output, seed=42):
    root, output = Path(root), new_output(output)
    inclusion = {(r["source"], r["sample_id"]) for r in read_rows(RESOURCES / "public_samples.csv")}
    taxonomy = Taxonomy.from_csv(RESOURCES / "taxonomy.csv")
    records, found, inputs = [], set(), {}
    for source, (abundance_path, metadata_path) in SOURCES.items():
        for name in (abundance_path, metadata_path):
            inputs[name] = file_sha256(root / name)
        for raw in read_rows(root / metadata_path, "\t"):
            sid = raw["sample_id"]
            candidate = (source, sid) in inclusion
            if candidate:
                found.add((source, sid))
            label = phenotype(raw.get("disease") or raw.get("Phenotype", ""))
            site = raw.get("body_site", "stool").lower()
            records.append({"key": source + ":" + sid, "original_id": sid, "source": source,
                            "study": raw.get("study_name") or raw.get("Author (year)") or raw.get("Study_ID") or source,
                            "phenotype": label, "candidate": candidate and site == "stool",
                            "tokens": identity_tokens(source, raw)})
    if found != inclusion:
        raise ValueError(f"Public snapshot metadata is incomplete: {len(inclusion - found)} missing IDs")
    rows, decisions = [], []
    for indices in identity_groups(records):
        candidates = [records[i] for i in indices if records[i]["candidate"]]
        if not candidates:
            continue
        candidates.sort(key=lambda r: (PRIORITY[r["source"]], r["key"]))
        categories = {r["phenotype"] for r in candidates}
        cases = categories & TASKS.keys()
        conflict = ("healthy" in categories and bool(categories & (set(TASKS) | {"other"}))) or len(cases) > 1
        group_id = "participant_" + hashlib.sha256("\n".join(sorted(records[i]["key"] for i in indices)).encode()).hexdigest()[:20]
        if conflict:
            for r in candidates:
                decisions.append({"sample_id": r["key"], "subject_id": group_id, "action": "excluded_label_conflict", "selected_sample": ""})
            continue
        selected = candidates[0]
        label = next(iter(cases)) if cases else ("healthy" if categories == {"healthy"} else "other")
        rows.append({"sample_id": selected["key"], "original_id": selected["original_id"],
                     "subject_id": group_id, "source": selected["source"], "study": selected["study"], "phenotype": label})
        for r in candidates:
            decisions.append({"sample_id": r["key"], "subject_id": group_id,
                              "action": "selected" if r is selected else "duplicate_or_repeated_participant",
                              "selected_sample": selected["key"]})
    rows.sort(key=lambda r: (r["source"], r["sample_id"]))
    matrices, ordered, coverage_rows = [], [], []
    for source, (abundance_path, _) in SOURCES.items():
        selected = [r for r in rows if r["source"] == source]
        if not selected:
            continue
        print(f"Reading {source}: {len(selected)} participants", flush=True)
        matrix, coverage = read_matrix(root / abundance_path, [r["original_id"] for r in selected], taxonomy.names["species"])
        matrices.append(matrix)
        ordered.extend(selected)
        coverage_rows.extend({"sample_id": r["sample_id"], "retained_abundance_fraction": float(c)} for r, c in zip(selected, coverage))
    x = sp.vstack(matrices, format="csr")
    sums = np.asarray(x.sum(axis=1)).ravel()
    enough_genera = np.array([len(np.unique(taxonomy.parents["species"][x.indices[x.indptr[i]:x.indptr[i+1]]])) >= 2 for i in range(x.shape[0])])
    keep = (sums > 0) & enough_genera
    for i in np.flatnonzero(~keep):
        decisions.append({"sample_id": ordered[i]["sample_id"], "subject_id": ordered[i]["subject_id"],
                          "action": "excluded_fewer_than_two_detected_genera", "selected_sample": ""})
    rows = assign_splits([r for i, r in enumerate(ordered) if keep[i]], seed)
    x = (sp.diags(1 / sums[keep]) @ x[keep]).tocsr()
    # No downstream test participant contributes to pretraining or model selection.
    write_dataset(output / "pretrain", rows, x, taxonomy)
    tasks = {}
    for task, name in TASKS.items():
        indices = [i for i, r in enumerate(rows) if r["phenotype"] in ("healthy", task)]
        task_rows = [{**rows[i], "label": str(int(rows[i]["phenotype"] == task))} for i in indices]
        counts = {split: dict(Counter(r["label"] for r in task_rows if r["split"] == split)) for split in ("train", "val", "test")}
        if any(set(c) != {"0", "1"} for c in counts.values()):
            raise ValueError(f"Task {task} lacks both classes in every split: {counts}")
        write_dataset(output / task, task_rows, x[indices], taxonomy)
        tasks[task] = {"name": name, "counts": counts}
    write_rows(output / "identity_decisions.csv", decisions, ["sample_id", "subject_id", "action", "selected_sample"])
    write_rows(output / "input_coverage.csv", coverage_rows, ["sample_id", "retained_abundance_fraction"])
    write_rows(output / "sample_manifest.csv", rows, ["sample_id", "subject_id", "split", "source", "study", "phenotype"])
    report = {"protocol": "public-three-task-v2", "seed": seed, "input_sha256": inputs,
              "resource_sha256": {name: file_sha256(RESOURCES / name) for name in ("public_samples.csv", "taxonomy.csv")},
              "candidate_profiles": len(inclusion), "selected_participants": len(rows),
              "species": len(taxonomy.names["species"]), "nodes_with_special_tokens": taxonomy.num_nodes,
              "splits": dict(Counter(r["split"] for r in rows)), "tasks": tasks,
              "identity_actions": dict(Counter(r["action"] for r in decisions)),
              "split_description": "Stratified 70/15/15 by participant, common to pretraining and all tasks; no test participant is used for pretraining."}
    write_json(output / "data_report.json", report)
    print(json.dumps({k: report[k] for k in ("selected_participants", "splits", "tasks")}, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", required=True, help="Root containing cMD, GMHI, and GMWI2 exported tables")
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    prepare(args.source_root, args.output, args.seed)


if __name__ == "__main__":
    main()
