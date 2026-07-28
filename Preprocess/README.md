# Preprocessing

Run the four steps below in order for each pipeline. Each folder name follows the convention
`{ImageEncoder}_{Dataset}`, and each folder contains the same set of scripts.

| Folder | Image encoder | Text encoder | Dataset |
|---|---|---|---|
| `Merlin_Merlin_Dataset` | Merlin I3ResNet | Merlin Clinical-Longformer | Merlin abdominal CT |
| `Merlin_CT_RATE_Dataset` | Merlin I3ResNet | Merlin Clinical-Longformer | CT-RATE |
| `CT_CLIP_CT_RATE_Dataset` | CT-CLIP CTViT | BiomedVLP-CXR-BERT | CT-RATE |
| `CT_CLIP_Merlin_Dataset` | CT-CLIP CTViT | BiomedVLP-CXR-BERT | Merlin abdominal CT |

Before running any script, set the dataset path constants at the top of each script.

---

## Step 1: Segmentation (Merlin dataset only)

Both pipelines using the Merlin dataset require TotalSegmentator segmentations. Run once
before either pipeline.

```bash
cd Merlin_Merlin_Dataset
python run_segmentation.py --rank 0 --world_size 1 --gpu 0
```

CT-RATE segmentations are assumed pre-computed under `ts_seg/ts_total/`.

## Step 2: Report preprocessing

Extracts per-organ text descriptions from radiology reports using Qwen3-4B. Run once per
dataset; both pipelines sharing a dataset reuse the same output.

**Merlin dataset:**
```bash
cd Merlin_Merlin_Dataset
python preprocess_reports.py --rank 0 --world_size 1 --gpu 0
```

**CT-RATE dataset:**
```bash
cd CT_CLIP_CT_RATE_Dataset
python preprocess_reports.py --split both
```

## Step 3: Text encoding

Run `encode_text.py` before `encode_report_text.py`, as report encoding reads the per-organ
output for the `is_normal` flag.

```bash
python encode_text.py --rank 0 --world_size 1 --gpu 0 [--split train|valid]
python encode_report_text.py --rank 0 --world_size 1 --gpu 0 [--split train|valid]
```

The `--split` flag applies to CT-RATE pipelines only.

## Step 4: Organ embedding extraction

Single forward pass through the image encoder, packing per-organ visual embeddings,
multi-scale patch tokens, position embeddings, and feature maps into one `.pt` file per scan.

For the CT-CLIP backbone, this step also saves native-resolution (`full_fmap.npy`,
`spatial_fmap.npy`, 512×24×24×24) and pre-pooled (`full_fmap_12.npy`,
`spatial_fmap_12.npy`, 512×12×12×12) feature maps per scan under the fmap output
directory. The pooled versions are required by the `spatial_transformer` model variant.

```bash
python extract_organ_embeddings.py --rank 0 --world_size 1 --gpu 0 [--split train|valid]
```

For multi-GPU runs, set `--world_size N` and launch one process per `--rank`.
