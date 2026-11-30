import csv
import json
import shutil
import sys

import numpy as np
import pytest
import scipy.sparse as sp
import torch

from taxomfm import pretrain
from taxomfm.data import ProfileDataset, ProfileTable
from taxomfm.demo_data import generate
from taxomfm.prepare_public import RESOURCES, assign_splits, identity_groups, identity_tokens
from taxomfm.taxonomy import Taxonomy
from taxomfm.download_public import download


def test_sparse_and_csv_produce_identical_inputs(tmp_path):
    folder = generate(tmp_path / "data", samples=24)
    dense = ProfileTable(folder)
    sp.save_npz(folder / "abundance.npz", sp.csr_matrix(dense.x))
    np.savez(folder / "abundance_axes.npz", sample_ids=np.array([r["sample_id"] for r in dense.metadata]),
             species=np.array(dense.taxonomy.names["species"]))
    (folder / "abundance.csv").unlink()
    sparse = ProfileTable(folder)
    a, b = ProfileDataset(dense, "train", mask_rate=.1), ProfileDataset(sparse, "train", mask_rate=.1)
    for key in ("node_ids", "level_ids", "abundance_feats", "mask_flags", "relation_ids"):
        torch.testing.assert_close(a[0][key], b[0][key])
    axes = np.load(folder / "abundance_axes.npz")
    np.savez(folder / "abundance_axes.npz", sample_ids=axes["sample_ids"][::-1], species=axes["species"])
    with pytest.raises(ValueError, match="axes"):
        ProfileTable(folder)


def test_public_identity_aliases_are_transitive_and_study_scoped():
    raw = [
        ("cmd", {"sample_id": "donor1", "study_name": "NielsenHB_2014", "subject_id": "person1", "NCBI_accession": "SRR12345"}),
        ("gmhi", {"sample_id": "CD_1", "Author (year)": "Nielsen (2014)", "Sample title (Paper)": "donor1", "Sample Accession or Sample ID": "SAMEA12345"}),
        ("gmwi2", {"sample_id": "SAMEA12345", "Study_ID": "Nielsen (2014)"}),
        ("cmd", {"sample_id": "donor2", "study_name": "NielsenHB_2014", "subject_id": "person1"}),
        ("cmd", {"sample_id": "donor1", "study_name": "Another_2020", "subject_id": "person1"}),
    ]
    groups = identity_groups([{"tokens": identity_tokens(s, r)} for s, r in raw])
    assert groups == [[0, 1, 2, 3], [4]]


def test_shared_split_is_deterministic_and_order_independent():
    rows = [{"subject_id": str(i), "phenotype": label} for label in ("healthy", "crohn", "acute_diarrhea", "nafld")
            for i in range((0, 100, 200, 300)[("healthy", "crohn", "acute_diarrhea", "nafld").index(label)],
                           (0, 100, 200, 300)[("healthy", "crohn", "acute_diarrhea", "nafld").index(label)] + 30)]
    a = assign_splits([dict(r) for r in rows])
    b = assign_splits([dict(r) for r in reversed(rows)])
    assert {r["subject_id"]: r["split"] for r in a} == {r["subject_id"]: r["split"] for r in b}
    for label in ("healthy", "crohn", "acute_diarrhea", "nafld"):
        assert {r["split"] for r in a if r["phenotype"] == label} == {"train", "val", "test"}


def test_public_resources_contain_only_approved_sources_and_valid_tree():
    taxonomy = Taxonomy.from_csv(RESOURCES / "taxonomy.csv")
    assert len(taxonomy.names["species"]) == 3598
    with (RESOURCES / "public_samples.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 28330
    assert {r["source"] for r in rows} == {"cmd", "gmhi", "gmhi_validation", "gmwi2", "gmwi2_test"}
    assert len({(r["source"], r["sample_id"]) for r in rows}) == len(rows)


def test_cached_download_checks_content_hash(tmp_path):
    import hashlib
    path = tmp_path / "source.csv"
    path.write_bytes(b"source data")
    expected = hashlib.sha256(b"source data").hexdigest()
    assert download("https://example.org/source.csv", path, expected)["sha256"] == expected
    path.write_bytes(b"changed data")
    with pytest.raises(ValueError, match="checksum mismatch"):
        download("https://example.org/source.csv", path, expected)


def test_resume_matches_uninterrupted_training(tmp_path, monkeypatch):
    folder = generate(tmp_path / "data", samples=24)
    cfg = {"model": {"d_model": 16, "z_dim": 16, "n_heads": 4, "n_layers": 1, "dim_feedforward": 24, "dropout": .1},
           "epochs": 2, "batch_size": 4, "lr": .001, "weight_decay": .01, "mask_rate": .1, "eps": 1e-5, "seed": 42}
    config = tmp_path / "config.json"
    config.write_text(json.dumps(cfg))
    def run(name, resume=False):
        argv = ["pretrain", "--data", str(folder), "--config", str(config), "--output", str(tmp_path / name), "--device", "cpu"]
        if resume:
            argv.append("--resume")
        monkeypatch.setattr(sys, "argv", argv)
        pretrain.main()
    run("full")
    original = pretrain.run_epoch
    calls = 0
    def interrupted(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise InterruptedError("simulated interruption between epochs")
        return original(*args, **kwargs)
    monkeypatch.setattr(pretrain, "run_epoch", interrupted)
    with pytest.raises(InterruptedError):
        run("resumed")
    monkeypatch.setattr(pretrain, "run_epoch", original)
    run("resumed", resume=True)
    a = torch.load(tmp_path / "full/last.pt", weights_only=True)
    b = torch.load(tmp_path / "resumed/last.pt", weights_only=True)
    for key in ("encoder_state_dict", "decoder_state_dict"):
        assert all(torch.equal(v, b[key][k]) for k, v in a[key].items())
    assert a["history"] == b["history"]
