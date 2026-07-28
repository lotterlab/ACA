# ACA: CT-CLIP Backbone

Training and evaluation code for ACA using the CT-CLIP CTViT image encoder with the
BiomedVLP-CXR-BERT text encoder. For data preprocessing, see [Preprocess/](../Preprocess/).

---

## Additional installation

The CT-CLIP backbone requires two subpackages. Install them once after the main project install:

```bash
cd transformer_maskgit
pip install -e .
cd ../CT_CLIP
pip install -e .
cd ../..
```

## CT-CLIP checkpoint

Download `CT-CLIP_v2.pt` from the [CT-RATE HuggingFace repository](https://huggingface.co/datasets/ibrahimhamamci/CT-RATE/blob/main/models/CT-CLIP-Related/CT-CLIP_v2.pt)
and place it at:

```
models/CT-CLIP-Related/CT-CLIP_v2.pt
```

---

## Path configuration

Edit `packed_dir` and `report_text_dir` in each config under `train_ct_clip/configs/`:

```yaml
packed_dir:      /your/path/to/ctrate_packed
report_text_dir: /your/path/to/ctrate_report_text_embeddings
```

Each evaluation script also has a `CT_RATE_ROOT` or `MERLIN_DATA_ROOT` constant near the
top of the file that must be set to your local dataset path.

---

## Training

```bash
python train_ct_clip/train.py --config train_ct_clip/configs/config_mlp.yaml                --gpu 0
python train_ct_clip/train.py --config train_ct_clip/configs/config_aca_wo_scan.yaml        --gpu 0
python train_ct_clip/train.py --config train_ct_clip/configs/config_aca.yaml                --gpu 0
python train_ct_clip/train.py --config train_ct_clip/configs/config_aca_wo_anatomy.yaml     --gpu 0
python train_ct_clip/train.py --config train_ct_clip/configs/config_fvlm.yaml               --gpu 0
python train_ct_clip/train.py --config train_ct_clip/configs/config_spatial_transformer.yaml --gpu 0

# visd_boost requires three stages in order:
python train_ct_clip/train.py --config train_ct_clip/configs/config_visd_boost_vqvae.yaml       --gpu 0
python train_ct_clip/train.py --config train_ct_clip/configs/config_visd_boost_contrastive.yaml --gpu 0
python train_ct_clip/train.py --config train_ct_clip/configs/config_visd_boost_finetune.yaml    --gpu 0
```

Checkpoints are saved to `output_dir/checkpoints/` as defined in the config.

---

## Evaluation

### Baseline (pretrained CT-CLIP, no trained head)

**On CT-RATE:**
```bash
python eval/run_zero_shot_ct_clip_ct_rate.py --gpu 0
```

**On the Merlin dataset:**
```bash
python eval/run_zero_shot_ct_clip_merlin.py --gpu 0
```

Image embeddings are cached on first run so re-runs are fast.

### ACA-trained models

Takes `--config` (training YAML) and `--ckpt` (checkpoint path); the model type is inferred
from the config.

**On CT-RATE:**
```bash
python eval/run_zero_shot_trained.py \
    --config train_ct_clip/configs/config_aca.yaml \
    --ckpt   runs/CT_RATE/aca/checkpoints/best.pt \
    --gpu 0
```

Key flags:
- `--pred_csv path.csv`: save per-patient predicted findings to a CSV file
- `--n_boot N`: bootstrap iterations for macro-average AUROC confidence interval
- `--no_balance`: evaluate on all samples without balancing positive and negative cases

**On the Merlin dataset:**
```bash
python eval/run_zero_shot_trained_merlin.py \
    --config train_ct_clip/configs/config_aca.yaml \
    --ckpt   runs/Merlin/aca/checkpoints/best.pt \
    --gpu 0
```

Key flags:
- `--pred_csv path.csv`: save per-patient predicted findings to a CSV file
- `--n_boot N`: bootstrap iterations for macro-average AUROC confidence interval
- `--no_balance`: evaluate on all samples without balancing positive and negative cases
- `--out_dir path/`: override the output directory for results CSVs
