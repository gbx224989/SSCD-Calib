# Decision Calibration for Scene-Level Semantic Change Detection

Official PyTorch implementation for *"Decision Calibration for Scene-Level Semantic Change Detection"* (IEEE GRSL, 2026), providing retraining-free matrix calibration decoders (`calibration/`), `CLIP-PCF` and reference models (`models/`), and training/evaluation scripts.

![Overview](assets/overview.png)

## Requirements

- Python 3.10, PyTorch >= 2.1

```bash
pip install -r requirements.txt
pip install git+https://github.com/openai/CLIP.git
```

## Datasets

Organize external datasets outside the repository (`--data_root`):
- **MtSCCD-LUCD ($C=10$):** `<DATA_ROOT>/MtSCCD_LUCD/{Train,Validation,Test/Test_A,Test/Test_B}/{Time1,Time2}/`
- **WH-MAVS ($C=14$):** `<DATA_ROOT>/WH-MAVS/{2014,2016}/<id>-<class>/` (deterministic 70/15/15 split, or supply `--manifest_dir`)

## Usage

**1. Train a model and export score matrices (`val_scores.npz`, `test*_scores.npz`):**
```bash
python train.py --dataset mtsccd --data_root /path/to/MtSCCD_LUCD --model clip_pcf --epochs 30 --batch_size 16
```

**2. Run retraining-free decision calibration:**
```bash
python eval_calibration.py --val_npz ./runs/val_scores.npz --test_npz ./runs/test_a_scores.npz --num_classes 10
```

**3. Standalone calibration API:**
```python
from calibration import fit_calibration, apply_calibration

res = fit_calibration("two_stage_softmax", val_scores, val_t1, val_t2, num_classes=10, split_name="val")
preds = apply_calibration(test_scores, res, num_classes=10)
```
