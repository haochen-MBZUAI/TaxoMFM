# Examples

The main example uses real public data for Crohn's disease, acute diarrhea, and
NAFLD. See the root README for download, preparation, pretraining, and downstream
commands.

For a quick software-only check on CPU:

```bash
python -m taxomfm.demo_data --output examples/synthetic
python -m taxomfm.pretrain --data examples/synthetic --config configs/demo.json --output runs/smoke_pretrain --device cpu
python -m taxomfm.finetune --data examples/synthetic --checkpoint runs/smoke_pretrain/best.pt --task classification --epochs 2 --output runs/smoke_head --device cpu
```

The synthetic generator is a test fixture, not the main training dataset.
