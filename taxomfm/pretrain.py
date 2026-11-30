"""Pretrain the full model using family- or genus-subtree masking."""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .data import ProfileDataset, ProfileTable, collate
from .losses import pretraining_loss
from .model import EncoderConfig, TaxoMFM
from .runtime import checkpoint_payload, device_for, move_batch, new_output, run_metadata, seed_everything, write_json, save_checkpoint

TRAINING_PROTOCOL = "pretraining-v3-subtree-active-clr"


def run_epoch(model, loader, device, eps, optimizer=None, precision="fp32"):
    model.train(optimizer is not None)
    multiscale_total = 0.0
    hierarchy_numerator = hierarchy_denominator = None
    count = 0
    with torch.set_grad_enabled(optimizer is not None):
        for batch in loader:
            batch = move_batch(batch, device)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=precision == "bf16"):
                output = model(batch)
            losses, statistics = pretraining_loss(model, output, batch["targets"], eps, return_statistics=True)
            if not all(torch.isfinite(v) for v in losses.values()):
                raise FloatingPointError("Nonfinite pretraining loss")
            if optimizer is not None:
                losses["total"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
            n = len(batch["node_ids"])
            multiscale_total += float(losses["multiscale"].detach()) * n
            numerator, denominator = (s.detach().double().cpu() for s in statistics)
            if hierarchy_numerator is None:
                hierarchy_numerator, hierarchy_denominator = numerator, denominator
            else:
                hierarchy_numerator += numerator
                hierarchy_denominator += denominator
            count += n
    if count == 0:
        raise ValueError("Cannot evaluate an empty loader")
    multiscale = multiscale_total / count
    hierarchical = float((hierarchy_numerator / hierarchy_denominator.clamp_min(1e-12)).mean())
    return {"total": multiscale + hierarchical, "multiscale": multiscale, "hierarchical": hierarchical}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Folder with taxonomy, metadata, and CSV or sparse abundances")
    parser.add_argument("--config", default="configs/base.json")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", action="store_true", help="Resume this output directory at an epoch boundary")
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    cfg.setdefault("precision", "fp32")
    cfg.setdefault("num_workers", 0)
    allowed = {"model", "epochs", "batch_size", "lr", "weight_decay", "mask_rate", "eps", "seed", "precision", "num_workers"}
    if set(cfg) != allowed:
        raise ValueError(f"Config fields must be exactly {sorted(allowed)}")
    if cfg["epochs"] < 1 or cfg["batch_size"] < 1 or cfg["lr"] <= 0 or cfg["weight_decay"] < 0 or not 0 < cfg["mask_rate"] < 1:
        raise ValueError("Invalid training configuration")
    seed_everything(cfg["seed"])
    device = device_for(args.device)
    if cfg["precision"] not in ("fp32", "bf16") or cfg["num_workers"] < 0:
        raise ValueError("Invalid precision or worker count")
    if cfg["precision"] == "bf16" and (device.type != "cuda" or not torch.cuda.is_bf16_supported()):
        raise ValueError("BF16 training requires a BF16-capable CUDA device; use an FP32 config for CPU")
    table = ProfileTable(args.data)
    train = ProfileDataset(table, "train", mask_rate=cfg["mask_rate"], seed=cfg["seed"], eps=cfg["eps"])
    val = ProfileDataset(table, "val", mask_rate=cfg["mask_rate"], seed=cfg["seed"] + 1, eps=cfg["eps"])
    encoder_cfg = EncoderConfig(num_nodes=table.taxonomy.num_nodes, **cfg["model"])
    model = TaxoMFM(encoder_cfg, table.taxonomy).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    generator = torch.Generator().manual_seed(cfg["seed"])
    train_loader = DataLoader(train, batch_size=cfg["batch_size"], shuffle=True, generator=generator,
                              collate_fn=collate, num_workers=cfg["num_workers"])
    val_loader = DataLoader(val, batch_size=cfg["batch_size"], shuffle=False, collate_fn=collate,
                            num_workers=cfg["num_workers"])
    output = Path(args.output) if args.resume else new_output(args.output)
    metadata = run_metadata(args.data, table, device)
    best, history, start_epoch, best_checkpoint = float("inf"), [], 1, None
    if args.resume:
        previous = json.loads((output / "run.json").read_text())
        if (previous["input_sha256"] != metadata["input_sha256"] or previous["config"] != cfg
                or previous.get("training_protocol") != TRAINING_PROTOCOL):
            raise ValueError("Resume requires identical input files and configuration")
        if (output / "last.pt").exists():
            saved = torch.load(output / "last.pt", map_location="cpu", weights_only=True)
            model.encoder.load_state_dict(saved["encoder_state_dict"])
            model.decoder.load_state_dict(saved["decoder_state_dict"])
            optimizer.load_state_dict(saved["optimizer_state_dict"])
            torch.set_rng_state(saved["torch_rng_state"])
            if device.type == "cuda":
                torch.cuda.set_rng_state_all(saved["cuda_rng_state"])
            best, history, start_epoch = saved["best_validation_loss"], saved["history"], saved["epoch"] + 1
            best_checkpoint = saved["best_checkpoint"]
            # Restore the selected checkpoint from the committed epoch, even if
            # a previous process stopped while writing its best/history files.
            save_checkpoint(output / "best.pt", best_checkpoint)
            write_json(output / "history.json", history)
            del saved
        else:
            print("No completed epoch; restarting from the same random initialization.", flush=True)
    else:
        write_json(output / "run.json", {**metadata, "config": cfg, "encoder_config": asdict(encoder_cfg),
                                        "initialization": "random", "training_protocol": TRAINING_PROTOCOL})
    for epoch in range(start_epoch, cfg["epochs"] + 1):
        train.epoch = epoch
        generator.manual_seed(cfg["seed"] + epoch)
        training = run_epoch(model, train_loader, device, cfg["eps"], optimizer, cfg["precision"])
        validation = run_epoch(model, val_loader, device, cfg["eps"], precision=cfg["precision"])
        result = {"epoch": epoch, "train": training, "val": validation}
        history.append(result)
        print(json.dumps(result), flush=True)
        payload = checkpoint_payload(model.encoder, table.taxonomy, cfg["eps"])
        payload.update(epoch=epoch, validation=validation,
                       decoder_state_dict={k: v.detach().cpu().clone() for k, v in model.decoder.state_dict().items()},
                       training_config=cfg, training_protocol=TRAINING_PROTOCOL)
        if validation["total"] < best:
            best = validation["total"]
            best_checkpoint = dict(payload)
        resume_payload = {**payload, "optimizer_state_dict": optimizer.state_dict(), "best_validation_loss": best,
                          "history": history, "best_checkpoint": best_checkpoint, "torch_rng_state": torch.get_rng_state(),
                          "cuda_rng_state": torch.cuda.get_rng_state_all() if device.type == "cuda" else []}
        save_checkpoint(output / "last.pt", resume_payload)
        save_checkpoint(output / "best.pt", best_checkpoint)
        write_json(output / "history.json", history)
    print(f"Selected encoder: {output / 'best.pt'}", flush=True)


if __name__ == "__main__":
    main()
