import csv
from dataclasses import asdict

import numpy as np
import pytest
import torch

from taxomfm.data import INPUT_KEYS, ProfileDataset, ProfileTable, Tokenizer, collate
from taxomfm.demo_data import generate
from taxomfm.losses import hierarchical_composition_loss, pretraining_loss
from taxomfm.model import EncoderConfig, FrozenEncoderMLP, TaxoMFM, segment_log_softmax
from taxomfm.runtime import checkpoint_payload, load_encoder
from taxomfm.taxonomy import LEVELS, Rel, Taxonomy


@pytest.fixture
def table(tmp_path):
    generate(tmp_path / "data", samples=24)
    return ProfileTable(tmp_path / "data")


def make_model(taxonomy):
    torch.manual_seed(42)
    return TaxoMFM(EncoderConfig(taxonomy.num_nodes, d_model=16, z_dim=16,
                                 n_heads=4, n_layers=1, dim_feedforward=24), taxonomy)


def test_hidden_values_do_not_change_any_input(table):
    tokenizer = Tokenizer(table.taxonomy)
    hidden = np.arange(4)
    x = table.x[0].copy()
    x[hidden] = [0.1, 0.0, 0.3, 0.0]
    first = tokenizer.encode(x, hidden)
    changed = x * 17
    changed[hidden] = [90, 2, 0, 0.001]
    second = tokenizer.encode(changed, hidden)
    first["row"] = second["row"] = 0
    a, b = collate([first]), collate([second])
    for key in INPUT_KEYS:
        torch.testing.assert_close(a[key], b[key], atol=1e-6, rtol=1e-6)
    expected = np.union1d(np.flatnonzero(x > 0), hidden) + 2
    actual = first["node_ids"][first["level_ids"] == 1].numpy()
    np.testing.assert_array_equal(actual, expected)
    # Genus 34 is fully hidden, while its family still has a visible genus.
    assert first["mask_flags"][first["node_ids"] == 34].item() == 1
    assert first["mask_flags"][first["node_ids"] == 42].item() == 2


def test_subtree_masking_and_fixed_validation(table):
    dataset = ProfileDataset(table, "val", mask_rate=0.1)
    a, b = dataset[0], dataset[0]
    for key in ("node_ids", "abundance_feats", "mask_flags", "relation_ids"):
        torch.testing.assert_close(a[key], b[key])
    species_hidden = a["node_ids"][(a["level_ids"] == 1) & (a["mask_flags"] == 1)].numpy()
    assert len(species_hidden) in {4, 8}
    level = "family" if len(species_hidden) == 8 else "genus"
    species = table.taxonomy.node_ids["species"]
    parents = table.taxonomy.ancestors[level][species]
    root = table.taxonomy.ancestors[level][species_hidden[0]]
    np.testing.assert_array_equal(species_hidden, species[parents == root])
    assert sum(a["targets"]["species_raw"]).item() == pytest.approx(1)


def test_subtree_masks_resample_by_epoch(table):
    dataset = ProfileDataset(table, "train", mask_rate=0.1)
    masks = set()
    for epoch in range(8):
        dataset.epoch = epoch
        item = dataset[0]
        masks.add(tuple(item["node_ids"][item["mask_flags"] == 1].tolist()))
    assert len(masks) > 1


def test_decoder_conserves_mass_and_excludes_empty_branches(table):
    taxonomy = Taxonomy(table.taxonomy.rows + [
        {"node_id": 48, "name": "empty_genus", "level": "genus", "parent_id": 49},
        {"node_id": 49, "name": "empty_family", "level": "family", "parent_id": 50},
        {"node_id": 50, "name": "empty_order", "level": "order", "parent_id": None},
    ])
    model = make_model(taxonomy)
    output = model.decoder(torch.randn(3, 16), model.encoder.node_emb)
    for level in LEVELS:
        torch.testing.assert_close(output["profiles"][level].sum(1), torch.ones(3))
    for child, parent in zip(LEVELS[:-1], LEVELS[1:]):
        aggregated = torch.zeros_like(output["profiles"][parent])
        indices = torch.tensor(taxonomy.parents[child])[None, :].expand(3, -1)
        aggregated.scatter_add_(1, indices, output["profiles"][child])
        torch.testing.assert_close(aggregated, output["profiles"][parent], atol=1e-6, rtol=1e-6)
    for level in ("genus", "family", "order"):
        assert torch.equal(output["profiles"][level][:, -1], torch.zeros(3))


def test_low_probability_has_nonzero_gradient():
    scores = torch.tensor([[-1000.0, 0.0, -20.0]], requires_grad=True)
    result = segment_log_softmax(scores, torch.tensor([0, 0, 1]), 2)
    assert torch.isfinite(result).all()
    (-result[0, 0]).backward()
    assert scores.grad[0, 0] == pytest.approx(-1)
    assert scores.grad[0, 1] == pytest.approx(1)


def test_hierarchical_loss_keeps_extreme_probability_gradient(table):
    model = make_model(table.taxonomy)
    targets = {f"{level}_raw": torch.tensor(x, dtype=torch.float32)[None, :]
               for level, x in table.taxonomy.aggregate(table.x[0]).items()}
    log_conditional, species_scores = {}, None
    for t in model.decoder.transitions:
        scores = torch.zeros(1, len(t.child_index))
        if t.child_level == "species":
            scores[0, 0] = -1000
            species_scores = scores.requires_grad_()
        log_conditional[t.name] = segment_log_softmax(scores, t.parent_index, t.num_parents, t.active_edges)
    loss = hierarchical_composition_loss(model.decoder, log_conditional, targets)
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(species_scores.grad).all()
    assert species_scores.grad[0, 0] < 0


def test_losses_equal_probability_form_in_regular_range(table):
    model = make_model(table.taxonomy)
    batch = collate([ProfileDataset(table, "train", mask_rate=0.1)[0]])
    output = model(batch)
    values = []
    for t in model.decoder.transitions:
        child = batch["targets"][f"{t.child_level}_raw"][:, t.child_index]
        parent = torch.ones(1, 1) if t.parent_level is None else batch["targets"][f"{t.parent_level}_raw"]
        q = child / parent[:, t.parent_index].clamp_min(1e-12)
        terms = -q * torch.log(output["conditional"][t.name].clamp_min(1e-12))
        ce = torch.zeros(1, t.num_parents).scatter_add_(1, t.parent_index[None, :], terms)
        values.append((ce * parent.sqrt()).sum() / parent.sqrt().sum())
    current = hierarchical_composition_loss(model.decoder, output["log_conditional"], batch["targets"])
    torch.testing.assert_close(current, torch.stack(values).mean())
    losses = pretraining_loss(model, output, batch["targets"])
    losses["total"].backward()
    assert all(torch.isfinite(v) for v in losses.values())
    assert model.encoder.blocks[0].attn.qkv.weight.grad.abs().sum() > 0


def test_padding_does_not_change_representation(table):
    tokenizer = Tokenizer(table.taxonomy)
    short_x = np.zeros(32)
    short_x[0] = 1
    short = tokenizer.encode(short_x)
    long = tokenizer.encode(np.ones(32))
    short["row"], long["row"] = 0, 1
    encoder = make_model(table.taxonomy).encoder.eval()
    with torch.inference_mode():
        one = encoder(collate([short]))["sample_embedding"][0]
        mixed = encoder(collate([short, long]))["sample_embedding"][0]
    torch.testing.assert_close(one, mixed, rtol=1e-5, atol=1e-6)


def test_encoder_is_frozen_including_dropout(table):
    model = FrozenEncoderMLP(make_model(table.taxonomy).encoder, output_dim=2)
    model.train()
    assert not model.encoder.training
    assert all(not m.training for m in model.encoder.modules())
    before = {k: v.clone() for k, v in model.encoder.state_dict().items()}
    head_before = model.head[0].weight.detach().clone()
    optimizer = torch.optim.AdamW(model.head.parameters(), lr=0.01)
    batch = collate([ProfileDataset(table, "train")[i] for i in range(2)])
    loss = torch.nn.functional.cross_entropy(model(batch), torch.tensor([0, 1]))
    loss.backward()
    optimizer.step()
    assert all(p.grad is None for p in model.encoder.parameters())
    assert all(torch.equal(before[k], v) for k, v in model.encoder.state_dict().items())
    assert not torch.equal(head_before, model.head[0].weight)


def test_subject_overlap_is_rejected(tmp_path):
    folder = generate(tmp_path / "data", samples=24)
    with (folder / "metadata.csv").open(newline="") as f:
        reader = csv.DictReader(f)
        fields, rows = reader.fieldnames, list(reader)
    rows[-1]["subject_id"] = rows[0]["subject_id"]
    with (folder / "metadata.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="multiple splits"):
        ProfileTable(folder)


def test_graph_relations(table):
    ids = np.array([0, 1, 2, 3, 6, 34, 42, 46, 47])
    r = table.taxonomy.relations(ids)
    assert r[2, 5] == Rel.CHILD_PARENT and r[5, 2] == Rel.PARENT_CHILD
    assert r[2, 3] == Rel.SIBLINGS_SAME_GENUS
    assert r[2, 4] == Rel.SAME_FAMILY
    assert r[2, 6] == Rel.ANCESTOR_DESC_2
    assert r[2, 7] == Rel.ANCESTOR_DESC_3
    assert r[2, 8] == Rel.UNRELATED
    assert r[1, 2] == Rel.CLS_TO_TAXON and r[2, 1] == Rel.TAXON_TO_CLS
    assert (r[0] == Rel.PAD).all()


def test_checkpoint_roundtrip_and_taxonomy_guard(table, tmp_path):
    model = make_model(table.taxonomy)
    path = tmp_path / "encoder.pt"
    torch.save(checkpoint_payload(model.encoder, table.taxonomy, 1e-5), path)
    loaded, _, saved = load_encoder(path, table.taxonomy)
    assert asdict(loaded.cfg) == asdict(model.encoder.cfg)
    assert all(torch.equal(v, loaded.state_dict()[k]) for k, v in model.encoder.state_dict().items())
    assert saved["input_eps"] == 1e-5
    altered = [dict(row) for row in table.taxonomy.rows]
    altered[0]["name"] = "different_species"
    with pytest.raises(ValueError, match="taxonomy"):
        load_encoder(path, Taxonomy(altered))
