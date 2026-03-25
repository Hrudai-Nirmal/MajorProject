# Hybrid CNN + Transformer Object Detection (KITTI)

Lightweight project for autonomous driving object detection with:
- `baseline_cnn`: CNN-only detector
- `hybrid_cnn_transformer`: CNN + Transformer + confidence-based refinement

## Features
- KITTI label parsing (`label_2`) and image loading (`image_2`)
- YOLO-style grid detection for practical local training
- Confidence-gated refinement for uncertain detections
- Baseline vs hybrid evaluation with mAP@0.5

## Project Structure
- `src/data/kitti.py`: KITTI dataset + target encoding
- `src/models/backbone.py`: shared CNN backbone
- `src/models/baseline_cnn.py`: baseline detector
- `src/models/hybrid_cnn_transformer.py`: hybrid detector
- `src/utils/losses.py`: detection losses
- `src/utils/metrics.py`: mAP@0.5 utilities
- `src/train.py`: training script
- `src/evaluate.py`: evaluation script
- `src/infer.py`: inference + visualization

## Setup
```bash
python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt
```

## Fast Dataset Import (MVP)
Use a small KITTI subset first for rapid iteration:
```bash
python scripts/import_kitti.py --source hf_subset --samples 1200 --root data/KITTI
```

For full KITTI from official source:
```bash
python scripts/import_kitti.py --source official --root data/KITTI
```

## KITTI Directory Layout
```text
KITTI_ROOT/
  training/
    image_2/
      000000.png
      ...
    label_2/
      000000.txt
      ...
```

## Train Baseline
```bash
python -m src.train --config configs/kitti_baseline.yaml
```

## Train Baseline (MVP Fast)
```bash
python -m src.train --config configs/kitti_mvp_baseline.yaml
```

## Train Hybrid
```bash
python -m src.train --config configs/kitti_hybrid.yaml
```

## Train Hybrid (MVP Fast)
```bash
python -m src.train --config configs/kitti_mvp_hybrid.yaml
```

## Train/Evaluate (MVP Quick Cycle)
Uses a small subset for very fast baseline-vs-hybrid iteration:
```bash
python -m src.train --config configs/kitti_mvp_quick_baseline.yaml
python -m src.train --config configs/kitti_mvp_quick_hybrid.yaml
python -m src.compare_models \
  --baseline-config configs/kitti_mvp_quick_baseline.yaml \
  --baseline-checkpoint outputs/mvp_quick_baseline/best.pt \
  --hybrid-config configs/kitti_mvp_quick_hybrid.yaml \
  --hybrid-checkpoint outputs/mvp_quick_hybrid/best.pt
```

## Train/Evaluate (MVP Plus, Better Quality)
Uses stronger imbalance-aware training on a larger subset:
```bash
python -m src.train --config configs/kitti_mvp_plus_baseline.yaml
python -m src.train --config configs/kitti_mvp_plus_hybrid_tuned.yaml
python -m src.compare_models \
  --baseline-config configs/kitti_mvp_plus_baseline.yaml \
  --baseline-checkpoint outputs/mvp_plus_baseline/best.pt \
  --hybrid-config configs/kitti_mvp_plus_hybrid_tuned.yaml \
  --hybrid-checkpoint outputs/mvp_plus_hybrid_tuned/best.pt
```

Latest MVP Plus result in this workspace:
- Baseline mAP@0.5: `0.2733`
- Hybrid (tuned) mAP@0.5: `0.3156`
- Delta: `+0.0423` (Hybrid - Baseline)

## Train/Evaluate (Full KITTI Split)
Runs on the full train split with imbalance-aware tuning:
```bash
python -m src.train --config configs/kitti_full_baseline.yaml
python -m src.train --config configs/kitti_full_hybrid_tuned.yaml
python -m src.compare_models \
  --baseline-config configs/kitti_full_baseline.yaml \
  --baseline-checkpoint outputs/full_baseline/best.pt \
  --hybrid-config configs/kitti_full_hybrid_tuned.yaml \
  --hybrid-checkpoint outputs/full_hybrid_tuned/best.pt
```

Latest Full Split result in this workspace:
- Baseline mAP@0.5: `0.3663`
- Hybrid (tuned) mAP@0.5: `0.3700`
- Delta: `+0.0037` (Hybrid - Baseline)

## Improved Full Hybrid (Longer + Better Scheduling)
Adds learnable transformer positional embeddings, longer training, and cosine warmup LR schedule:
```bash
python -m src.train --config configs/kitti_full_hybrid_improved_e20.yaml
python -m src.compare_models \
  --baseline-config configs/kitti_full_baseline.yaml \
  --baseline-checkpoint outputs/full_baseline/best.pt \
  --hybrid-config configs/kitti_full_hybrid_improved_e20.yaml \
  --hybrid-checkpoint outputs/full_hybrid_improved_e20/best.pt
```

Latest improved full-split result in this workspace:
- Baseline mAP@0.5: `0.3663`
- Hybrid (improved, e20) mAP@0.5: `0.5366`
- Delta: `+0.1703` (Hybrid - Baseline)

## Evaluate
```bash
python -m src.evaluate --config configs/kitti_baseline.yaml --checkpoint outputs/baseline/best.pt
python -m src.evaluate --config configs/kitti_hybrid.yaml --checkpoint outputs/hybrid/best.pt
```

## Compare Baseline vs Hybrid
```bash
python -m src.compare_models \
  --baseline-config configs/kitti_baseline.yaml \
  --baseline-checkpoint outputs/baseline/best.pt \
  --hybrid-config configs/kitti_hybrid.yaml \
  --hybrid-checkpoint outputs/hybrid/best.pt
```

## Inference Demo
```bash
python -m src.infer --config configs/kitti_hybrid.yaml --checkpoint outputs/hybrid/best.pt --image path/to/sample.png --out outputs/sample_pred.jpg
```

## Notes
- This is intentionally lightweight and practical, not a full research-grade detector.
- For local hardware, start with `img_size=512`, `batch_size=4`.
- `mvp_plus` configs add:
  - class-imbalance-aware sampling (`WeightedRandomSampler`)
  - auto class-weighted classification loss
  - focal-style reweighting for objectness and class terms
- To extend:
  - Add BDD100K loader with same target format.
  - Add COCO pretraining for backbone.

## Paper Inspiration
- Deformable DETR (efficient attention for detection): https://arxiv.org/abs/2010.04159
- DINO (strong DETR training and query formulation): https://arxiv.org/abs/2203.03605
- RT-DETR (real-time DETR design): https://arxiv.org/abs/2304.08069
