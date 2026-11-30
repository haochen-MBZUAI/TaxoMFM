"""Regressions for identity boundaries, validation reduction, and interrupted runs."""
import json
import sys

import pytest
import torch
from torch.utils.data import DataLoader

from taxomfm import pretrain
from taxomfm.data import ProfileDataset, ProfileTable, collate
from taxomfm.demo_data import generate
from taxomfm.model import EncoderConfig, TaxoMFM
from taxomfm.prepare_public import TASKS, identity_groups, identity_tokens, study_scope, write_rows
from taxomfm.public_pipeline import validate_public_splits
from taxomfm.runtime import completed_run, mark_complete, save_checkpoint


def test_same_author_year_different_cohort_suffixes_do_not_merge():
    for a, b in (("ThomasAM_2018a", "ThomasAM_2018b"), ("MetaCardis_2020_a", "MetaCardis_2020_b")):
        assert study_scope(a) != study_scope(b)
        rows = [{"sample_id": "sample_1", "subject_id": "person_1", "study_name": study} for study in (a, b)]
        assert identity_groups([{"tokens": identity_tokens("cmd", r)} for r in rows]) == [[0], [1]]


def test_sample_and_subject_ids_are_distinct_namespaces():
    rows = [{"sample_id": "A", "subject_id": "B", "study_name": "Study_2020"},
            {"sample_id": "B", "subject_id": "C", "study_name": "Study_2020"}]
    assert identity_groups([{"tokens": identity_tokens("cmd", r)} for r in rows]) == [[0], [1]]


def test_compound_author_names_keep_verified_cross_resource_aliases():
    for a, b in (("Obregon-TitoAJ_2015", "Obregon-Tito (2015)"), ("LeChatelierE_2013", "Le Chatelier (2013)")):
        assert study_scope(a) == study_scope(b)


def test_validation_loss_is_independent_of_batch_partition(tmp_path):
    table = ProfileTable(generate(tmp_path / "data", samples=48))
    dataset = ProfileDataset(table, "val", mask_rate=.1)
    torch.manual_seed(1)
    model = TaxoMFM(EncoderConfig(table.taxonomy.num_nodes, d_model=16, z_dim=16,
                                 n_layers=1, n_heads=4, dim_feedforward=24), table.taxonomy)
    results = [pretrain.run_epoch(model, DataLoader(dataset, batch_size=b, collate_fn=collate), torch.device("cpu"), 1e-5)
               for b in (1, 3, len(dataset))]
    for result in results[1:]:
        for name in result:
            assert result[name] == pytest.approx(results[0][name], abs=2e-6)


def test_failed_checkpoint_write_preserves_previous_file(tmp_path, monkeypatch):
    path = tmp_path / "best.pt"
    save_checkpoint(path, {"value": torch.tensor([1.])})
    previous = path.read_bytes()
    def broken_save(payload, target):
        target.write(b"partial write")
        raise OSError("simulated disk write interruption")
    monkeypatch.setattr(torch, "save", broken_save)
    with pytest.raises(OSError):
        save_checkpoint(path, {"value": torch.tensor([2.])})
    assert path.read_bytes() == previous
    assert list(tmp_path.glob("*.tmp")) == []


@pytest.mark.parametrize("interruption", ["first_epoch", "after_last_checkpoint", "damaged_best_after_completion"])
def test_pretraining_recovers_selected_checkpoint(tmp_path, monkeypatch, interruption):
    data = generate(tmp_path / "data", samples=24)
    config = tmp_path / "config.json"
    config.write_text(json.dumps({
        "model": {"d_model": 16, "z_dim": 16, "n_heads": 4, "n_layers": 1, "dim_feedforward": 24, "dropout": .1},
        "epochs": 2, "batch_size": 4, "lr": .001, "weight_decay": .01, "mask_rate": .1, "eps": 1e-5, "seed": 42}))
    def run(folder, resume=False):
        argv = ["pretrain", "--data", str(data), "--config", str(config), "--output", str(folder), "--device", "cpu"]
        monkeypatch.setattr(sys, "argv", argv + (["--resume"] if resume else []))
        pretrain.main()
    full, resumed = tmp_path / "full", tmp_path / "resumed"
    run(full)
    if interruption == "first_epoch":
        original = pretrain.run_epoch
        def stop(*args, **kwargs):
            raise InterruptedError("before first completed epoch")
        monkeypatch.setattr(pretrain, "run_epoch", stop)
        with pytest.raises(InterruptedError):
            run(resumed)
        monkeypatch.setattr(pretrain, "run_epoch", original)
    elif interruption == "after_last_checkpoint":
        original = pretrain.save_checkpoint
        def stop(path, payload):
            if path.name == "best.pt":
                raise InterruptedError("after last.pt committed, before best.pt")
            original(path, payload)
        monkeypatch.setattr(pretrain, "save_checkpoint", stop)
        with pytest.raises(InterruptedError):
            run(resumed)
        monkeypatch.setattr(pretrain, "save_checkpoint", original)
    else:
        run(resumed)
        (resumed / "best.pt").write_bytes(b"damaged selected checkpoint")
        (resumed / "history.json").write_text("partial JSON")
    run(resumed, resume=True)
    for filename in ("last.pt", "best.pt"):
        a = torch.load(full / filename, weights_only=True)
        b = torch.load(resumed / filename, weights_only=True)
        assert a["epoch"] == b["epoch"]
        for key in ("encoder_state_dict", "decoder_state_dict"):
            assert all(torch.equal(v, b[key][k]) for k, v in a[key].items())
    assert json.loads((full / "history.json").read_text()) == json.loads((resumed / "history.json").read_text())
    assert (full / "best.pt").read_bytes() == (resumed / "best.pt").read_bytes()


def test_metrics_file_alone_does_not_mark_downstream_complete(tmp_path):
    (tmp_path / "test_metrics.json").write_text('{"auroc": 0.9}')
    assert not completed_run(tmp_path)
    for name in ("best.pt", "run.json", "history.json", "test_predictions.csv"):
        (tmp_path / name).write_bytes(b"test artifact")
    mark_complete(tmp_path)
    assert completed_run(tmp_path)
    (tmp_path / "test_predictions.csv").unlink()
    with pytest.raises(ValueError, match="missing or changed"):
        completed_run(tmp_path)


def test_pipeline_rejects_cross_stage_participant_overlap(tmp_path):
    rows = [{"sample_id": "s1", "subject_id": "p1", "split": "train"},
            {"sample_id": "s2", "subject_id": "p2", "split": "test"}]
    for stage in ("pretrain", *TASKS):
        folder = tmp_path / stage
        folder.mkdir()
        write_rows(folder / "metadata.csv", rows, ["sample_id", "subject_id", "split"])
    validate_public_splits(tmp_path)
    rows[1]["split"] = "train"
    write_rows(tmp_path / "crohn/metadata.csv", rows, ["sample_id", "subject_id", "split"])
    with pytest.raises(ValueError, match="does not share"):
        validate_public_splits(tmp_path)
