# ACA: Merlin Backbone

Training and evaluation code for ACA using the Merlin I3ResNet image encoder with the
Clinical-Longformer text encoder. For data preprocessing, see [Preprocess/](../Preprocess/).

---

## Path configuration

Edit `packed_dir` and `report_text_dir` in each config under `train_merlin/configs/`:

```yaml
packed_dir:      /your/path/to/merlin_packed_with_token
report_text_dir: /your/path/to/merlin_report_text_embeddings
```

Each evaluation script also has a `DATA_ROOT` or `CT_RATE_ROOT` constant near the top of
the file that must be set to your local dataset path.

---

## Training

```bash
python train_merlin/train.py --config train_merlin/configs/config_mlp.yaml                --gpu 0
python train_merlin/train.py --config train_merlin/configs/config_aca_wo_scan.yaml        --gpu 0
python train_merlin/train.py --config train_merlin/configs/config_aca.yaml                --gpu 0
python train_merlin/train.py --config train_merlin/configs/config_aca_wo_anatomy.yaml     --gpu 0
python train_merlin/train.py --config train_merlin/configs/config_fvlm.yaml               --gpu 0
python train_merlin/train.py --config train_merlin/configs/config_spatial_transformer.yaml --gpu 0

# visd_boost requires three stages in order:
python train_merlin/train.py --config train_merlin/configs/config_visd_boost_vqvae.yaml       --gpu 0
python train_merlin/train.py --config train_merlin/configs/config_visd_boost_contrastive.yaml --gpu 0
python train_merlin/train.py --config train_merlin/configs/config_visd_boost_finetune.yaml    --gpu 0
```

Checkpoints are saved to `output_dir/checkpoints/` as defined in the config.

---

## Evaluation

### Baseline (pretrained Merlin, no trained head)

**On the Merlin dataset:**
```bash
python eval/eval_zero_shot_cls.py
```

**On CT-RATE:**
```bash
python eval/eval_zero_shot_cls_ct_rate.py
```

Image embeddings are cached on first run so re-runs are fast.

### ACA-trained models

**On the Merlin dataset:**
```bash
python eval/eval_trained_zero_shot.py \
    --checkpoint runs/aca/checkpoints/best.pt \
    --model_type aca \
    --gpu 0
```

Valid `--model_type` values: `mlp  aca_wo_scan  aca  aca_wo_anatomy  fvlm  spatial_transformer  visd_boost`

Key flags:
- `--organ_pool {mean,organ_guided}`: `organ_guided` uses per-finding anatomical organ subsets
- `--pred_csv path.csv`: save per-patient predicted findings to a CSV file
- `--n_boot N`: bootstrap iterations for macro-average AUROC confidence interval
- `--no_balance`: evaluate on all samples without balancing positive and negative cases

**On CT-RATE:**
```bash
python eval/eval_trained_zero_shot_ct_rate.py \
    --checkpoint runs/aca/checkpoints/best.pt \
    --model_type aca \
    --gpu 0
```

Additional flags:
- `--cross`: marks output as cross-dataset evaluation
- `--merlin_overlap`: evaluate only the 7 findings shared with the Merlin training set
