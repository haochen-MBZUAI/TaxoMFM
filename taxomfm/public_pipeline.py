"""Pretrain once from scratch, then fit three frozen-encoder MLP classifiers."""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

from .prepare_public import TASKS, read_rows
from .runtime import file_sha256, write_json, completed_run


def validate_public_splits(data):
    """Check isolation across stages, not just within each individual dataset."""
    data = Path(data)
    master = read_rows(data / "pretrain/metadata.csv")
    samples, subjects = {}, {}
    for row in master:
        sid, subject, split = row["sample_id"], row["subject_id"], row["split"]
        if not sid or sid in samples or not subject or split not in ("train", "val", "test"):
            raise ValueError("Invalid or duplicate sample in pretraining metadata")
        if subject in subjects and subjects[subject] != split:
            raise ValueError("Pretraining participant occurs in multiple splits")
        subjects[subject], samples[sid] = split, (subject, split)
    for task in TASKS:
        seen = set()
        for row in read_rows(data / task / "metadata.csv"):
            sid = row["sample_id"]
            if sid in seen or samples.get(sid) != (row["subject_id"], row["split"]):
                raise ValueError(f"Task {task} does not share the pretraining participant split: {sid}")
            seen.add(sid)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Output from taxomfm.prepare_public")
    parser.add_argument("--output", required=True)
    parser.add_argument("--config", default="configs/public_pretrain.json")
    parser.add_argument("--head-config", default="configs/public_heads.json")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    data, output = Path(args.data).resolve(), Path(args.output).resolve()
    validate_public_splits(data)
    output.mkdir(parents=True, exist_ok=True)
    protocol = {"pipeline_protocol": "public-three-task-v2", "pretrain_config": json.loads(Path(args.config).read_text()),
                "head_config": json.loads(Path(args.head_config).read_text()),
                "data_report_sha256": file_sha256(data / "data_report.json"),
                "stage_inputs": {stage: {name: file_sha256(data / stage / name)
                                          for name in ("metadata.csv", "taxonomy.csv", "abundance.npz", "abundance_axes.npz")}
                                 for stage in ("pretrain", *TASKS)},
                "initialization": "random", "tasks": list(TASKS)}
    record = output / "pipeline.json"
    if record.exists():
        if not args.resume or json.loads(record.read_text()) != protocol:
            raise ValueError("Existing pipeline needs --resume and unchanged inputs/configs")
    else:
        if any(output.iterdir()):
            raise ValueError("Output directory must be empty for a new pipeline")
        write_json(record, protocol)
    pretrain = output / "pretrain"
    command = [sys.executable, "-m", "taxomfm.pretrain", "--data", str(data / "pretrain"),
               "--config", args.config, "--output", str(pretrain), "--device", args.device]
    if args.resume and (pretrain / "run.json").exists():
        command.append("--resume")
    subprocess.run(command, check=True)
    head = protocol["head_config"]
    results = []
    for task in TASKS:
        folder = output / task
        reuse = args.resume and completed_run(folder)
        if reuse:
            previous = json.loads((folder / "run.json").read_text())
            if previous["checkpoint_sha256"] != file_sha256(pretrain / "best.pt"):
                raise ValueError(f"Completed task {task} used a different pretrained checkpoint")
        else:
            if folder.exists() and any(folder.iterdir()):
                raise ValueError(f"Incomplete MLP run at {folder}; move it aside before rerunning")
            command = [sys.executable, "-m", "taxomfm.finetune", "--data", str(data / task),
                       "--checkpoint", str(pretrain / "best.pt"), "--task", "classification",
                       "--output", str(folder), "--device", args.device, "--balance-classes"]
            for name, value in head.items():
                command.extend(["--" + name.replace("_", "-"), str(value)])
            subprocess.run(command, check=True)
        results.append({"task": task, **json.loads((folder / "test_metrics.json").read_text())})
    with (output / "results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
