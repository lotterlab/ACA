import argparse
import hashlib
import os
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import BertModel, BertTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'CT_CLIP'))
sys.path.insert(0, str(ROOT / 'transformer_maskgit'))
sys.path.insert(0, str(ROOT))

from ct_clip import CTCLIP
from transformer_maskgit import CTViT

CTCLIP_CKPT  = ROOT / 'models' / 'CT-CLIP-Related' / 'CT-CLIP_v2.pt'
CT_RATE_ROOT = Path('/path/to/ctrate/dataset')
VALID_FIXED  = CT_RATE_ROOT / 'valid_fixed'
LABEL_CSV    = CT_RATE_ROOT / 'multi_abnormality_labels' / 'valid_predicted_labels.csv'
CACHE_DIR    = Path(__file__).resolve().parent / 'cache'
OUT_DIR      = Path(__file__).resolve().parent / 'results' / 'ct_clip_ct_rate'


FINDING_PROMPTS = {
    'Medical material': {
        'positive': [
            'medical material present', 'surgical hardware is present',
            'implant is present', 'prosthetic device identified',
            'pacemaker is present', 'stent is identified',
            'foreign medical material', 'medical device noted',
        ],
        'negative': [
            'no medical material', 'no surgical hardware', 'no implants',
            'no foreign material', 'no medical devices identified',
            'no prosthetic material', 'no pacemaker or stent',
        ],
    },
    'Arterial wall calcification': {
        'positive': [
            'arterial wall calcification', 'calcification of the arterial wall',
            'vascular calcification', 'mural calcification of the aorta',
            'aortic wall calcification', 'calcified arterial walls',
            'atherosclerotic arterial calcification',
        ],
        'negative': [
            'no arterial wall calcification', 'no vascular calcification',
            'no calcification of the arterial wall',
            'arterial walls are normal', 'no mural calcification',
            'no atherosclerotic calcification',
        ],
    },
    'Cardiomegaly': {
        'positive': [
            'cardiomegaly', 'enlarged heart', 'there is cardiomegaly',
            'cardiac silhouette is enlarged', 'mild cardiomegaly',
            'moderate cardiomegaly', 'severe cardiomegaly',
        ],
        'negative': [
            'no cardiomegaly', 'heart is normal in size',
            'no cardiac enlargement', 'cardiac silhouette is normal',
            'heart size is normal', 'heart is not enlarged',
        ],
    },
    'Pericardial effusion': {
        'positive': [
            'pericardial effusion', 'pericardial effusion is present',
            'there is a pericardial effusion', 'small pericardial effusion',
            'moderate pericardial effusion', 'large pericardial effusion',
        ],
        'negative': [
            'no pericardial effusion', 'no pericardial fluid',
            'pericardium is normal', 'no fluid around the heart',
            'no evidence of pericardial effusion',
        ],
    },
    'Coronary artery wall calcification': {
        'positive': [
            'coronary artery wall calcification', 'coronary calcification',
            'calcification of the coronary arteries',
            'mild coronary calcification', 'moderate coronary calcification',
            'severe coronary calcification', 'calcified coronary arteries',
        ],
        'negative': [
            'no coronary calcification', 'no coronary artery calcification',
            'coronary arteries without calcification',
            'coronary arteries are not calcified',
            'no significant coronary calcification',
        ],
    },
    'Hiatal hernia': {
        'positive': [
            'hiatal hernia', 'hiatus hernia', 'there is a hiatal hernia',
            'small hiatal hernia', 'moderate hiatal hernia', 'large hiatal hernia',
            'sliding hiatal hernia', 'paraesophageal hernia',
        ],
        'negative': [
            'no hiatal hernia', 'no hiatus hernia',
            'no evidence of hiatal hernia', 'hiatus is normal',
            'no paraesophageal hernia',
        ],
    },
    'Lymphadenopathy': {
        'positive': [
            'lymphadenopathy', 'enlarged lymph nodes', 'there is lymphadenopathy',
            'mediastinal lymphadenopathy', 'hilar lymphadenopathy',
            'retroperitoneal lymphadenopathy', 'bulky lymphadenopathy',
        ],
        'negative': [
            'no lymphadenopathy', 'lymph nodes are normal',
            'no enlarged lymph nodes', 'no pathologically enlarged lymph nodes',
            'no significant lymphadenopathy',
        ],
    },
    'Emphysema': {
        'positive': [
            'emphysema', 'pulmonary emphysema', 'emphysematous changes',
            'centrilobular emphysema', 'panlobular emphysema',
            'air trapping consistent with emphysema',
        ],
        'negative': [
            'no emphysema', 'no pulmonary emphysema',
            'no emphysematous changes', 'lungs without emphysema',
            'no air trapping', 'lungs are normal',
        ],
    },
    'Atelectasis': {
        'positive': [
            'atelectasis', 'atelectasis is present', 'there is atelectasis',
            'bibasilar atelectasis', 'basilar atelectasis', 'subsegmental atelectasis',
        ],
        'negative': [
            'no atelectasis', 'no evidence of atelectasis',
            'lungs without atelectasis', 'no basilar atelectasis',
        ],
    },
    'Lung nodule': {
        'positive': [
            'lung nodule', 'pulmonary nodule', 'lung nodule is present',
            'solitary pulmonary nodule', 'multiple pulmonary nodules',
            'ground glass nodule', 'solid lung nodule',
        ],
        'negative': [
            'no lung nodule', 'no pulmonary nodules',
            'no evidence of lung nodule', 'lungs are clear of nodules',
        ],
    },
    'Lung opacity': {
        'positive': [
            'lung opacity', 'pulmonary opacity', 'there is lung opacity',
            'ground glass opacity', 'airspace opacity', 'focal lung opacity',
        ],
        'negative': [
            'no lung opacity', 'no pulmonary opacity',
            'lungs are clear', 'no airspace opacities', 'no ground glass opacity',
        ],
    },
    'Pulmonary fibrotic sequela': {
        'positive': [
            'pulmonary fibrotic sequela', 'pulmonary fibrosis',
            'fibrotic changes in the lungs', 'subpleural fibrosis',
            'honeycombing', 'traction bronchiectasis',
        ],
        'negative': [
            'no pulmonary fibrosis', 'no fibrotic changes',
            'lungs without fibrosis', 'no honeycombing',
        ],
    },
    'Pleural effusion': {
        'positive': [
            'pleural effusion', 'pleural effusion is present',
            'small pleural effusion', 'moderate pleural effusion',
            'large pleural effusion', 'bilateral pleural effusions',
        ],
        'negative': [
            'no pleural effusion', 'pleural spaces are clear',
            'no pleural fluid', 'no significant pleural effusion',
        ],
    },
    'Mosaic attenuation pattern': {
        'positive': [
            'mosaic attenuation pattern', 'mosaic attenuation',
            'heterogeneous lung attenuation', 'air trapping with mosaic pattern',
        ],
        'negative': [
            'no mosaic attenuation', 'no mosaic pattern',
            'lung attenuation is homogeneous', 'no air trapping pattern',
        ],
    },
    'Peribronchial thickening': {
        'positive': [
            'peribronchial thickening', 'peribronchial cuffing',
            'bronchial wall thickening', 'peribronchovascular thickening',
        ],
        'negative': [
            'no peribronchial thickening', 'no bronchial wall thickening',
            'bronchial walls are normal', 'no peribronchial cuffing',
        ],
    },
    'Consolidation': {
        'positive': [
            'consolidation', 'airspace consolidation', 'lobar consolidation',
            'segmental consolidation', 'patchy consolidation',
        ],
        'negative': [
            'no consolidation', 'no airspace consolidation',
            'lungs without consolidation', 'no consolidative opacity',
        ],
    },
    'Bronchiectasis': {
        'positive': [
            'bronchiectasis', 'bronchiectasis is present',
            'cylindrical bronchiectasis', 'dilated bronchi consistent with bronchiectasis',
        ],
        'negative': [
            'no bronchiectasis', 'bronchi are not dilated',
            'no evidence of bronchiectasis', 'airways are normal',
        ],
    },
    'Interlobular septal thickening': {
        'positive': [
            'interlobular septal thickening', 'thickened interlobular septa',
            'septal thickening', 'Kerley lines', 'smooth interlobular septal thickening',
        ],
        'negative': [
            'no interlobular septal thickening', 'no septal thickening',
            'interlobular septa are normal', 'no Kerley lines',
        ],
    },
}

FINDINGS = list(FINDING_PROMPTS.keys())

CT_RATE_MERLIN_OVERLAP = [
    'Atelectasis', 'Cardiomegaly', 'Hiatal hernia', 'Lymphadenopathy',
    'Pleural effusion', 'Arterial wall calcification',
    'Coronary artery wall calcification',
]


TARGET_SHAPE   = (480, 480, 240)   # H, W, D
TARGET_SPACING = (1.5, 0.75, 0.75)  # z, x, y in mm


def load_ct_volume(path: Path) -> torch.Tensor:
    """Load, preprocess, and return (1, D, H, W) float32 tensor."""
    img     = nib.load(str(path))
    data    = img.get_fdata().astype(np.float32)
    zooms   = img.header.get_zooms()              # (x, y, z) in mm
    xy_sp   = float(zooms[0])
    z_sp    = float(zooms[2])

    # Apply HU clipping and normalise to [-1, 1]
    data    = np.clip(data, -1000, 1000) / 1000.0

    # Transpose to (D, H, W) then to (H, W, D) for resize
    data    = data.transpose(2, 0, 1)             # (D, H, W)
    t       = torch.from_numpy(data).unsqueeze(0).unsqueeze(0).float()  # (1,1,D,H,W)

    # Resize to target spacing
    scale   = [z_sp / TARGET_SPACING[0], xy_sp / TARGET_SPACING[1], xy_sp / TARGET_SPACING[2]]
    new_d   = max(1, int(round(t.shape[2] * scale[0])))
    new_h   = max(1, int(round(t.shape[3] * scale[1])))
    new_w   = max(1, int(round(t.shape[4] * scale[2])))
    t       = F.interpolate(t, size=(new_d, new_h, new_w), mode='trilinear', align_corners=False)
    t       = t.squeeze(0).squeeze(0).permute(1, 2, 0).numpy()  # (H, W, D)

    # Crop / pad to TARGET_SHAPE (H, W, D)
    dh, dw, dd = TARGET_SHAPE
    h, w, d    = t.shape
    h0 = max((h - dh) // 2, 0); h1 = min(h0 + dh, h)
    w0 = max((w - dw) // 2, 0); w1 = min(w0 + dw, w)
    d0 = max((d - dd) // 2, 0); d1 = min(d0 + dd, d)
    t  = t[h0:h1, w0:w1, d0:d1]

    out = torch.full((dh, dw, dd), -1.0)
    oh, ow, od = t.shape
    ph = (dh - oh) // 2; pw = (dw - ow) // 2; pd = (dd - od) // 2
    out[ph:ph+oh, pw:pw+ow, pd:pd+od] = torch.from_numpy(t)

    out = out.permute(2, 0, 1)   # (D, H, W)
    return out.unsqueeze(0)      # (1, D, H, W)


class CTVolumeDataset(Dataset):
    def __init__(self, stems: list[str], paths: list[Path]):
        self.stems = stems
        self.paths = paths

    def __len__(self):
        return len(self.stems)

    def __getitem__(self, idx):
        try:
            vol = load_ct_volume(self.paths[idx])
        except Exception as e:
            print(f'  Warning: failed to load {self.paths[idx]}: {e}')
            vol = torch.full((1, 240, 480, 480), -1.0)
        return self.stems[idx], vol


def stem_to_path(stem: str) -> Path:
    subject_a = stem.rsplit('_', 1)[0]
    subject   = subject_a.rsplit('_', 1)[0]
    return VALID_FIXED / subject / subject_a / f'{stem}.nii.gz'


def build_ctclip(device: str):
    tokenizer    = BertTokenizer.from_pretrained(
        'microsoft/BiomedVLP-CXR-BERT-specialized', do_lower_case=True)
    text_encoder = BertModel.from_pretrained('microsoft/BiomedVLP-CXR-BERT-specialized')
    text_encoder.resize_token_embeddings(len(tokenizer))
    image_encoder = CTViT(
        dim=512, codebook_size=8192, image_size=480, patch_size=20,
        temporal_patch_size=10, spatial_depth=4, temporal_depth=4,
        dim_head=32, heads=8,
    )
    clip = CTCLIP(
        image_encoder=image_encoder, text_encoder=text_encoder,
        dim_image=294912, dim_text=768, dim_latent=512,
        extra_latent_projection=False, use_mlm=False,
        downsample_image_embeds=False, use_all_token_embeds=False,
    )
    clip.load(str(CTCLIP_CKPT), device=device)
    return clip.eval().to(device), tokenizer


@torch.no_grad()
def encode_text_prompts(clip, tokenizer, device: str):
    """Returns pos_mat, neg_mat: (n_findings, 512) L2-normalised."""
    pos_list, neg_list = [], []
    for finding in FINDINGS:
        def _enc(prompts):
            toks = tokenizer(
                prompts, return_tensors='pt', padding='max_length',
                truncation=True, max_length=512,
            ).to(device)
            embs = clip.encode_text(toks)            # (n, 512) L2-normed
            return F.normalize(embs.mean(0), dim=0)  # (512,)
        pos_list.append(_enc(FINDING_PROMPTS[finding]['positive']))
        neg_list.append(_enc(FINDING_PROMPTS[finding]['negative']))
    return torch.stack(pos_list), torch.stack(neg_list)


def compute_metrics(label_df, findings, preds_arr, scores_arr, no_balance=False):
    metric_cols = ['f1', 'auroc', 'precision', 'sensitivity', 'specificity', 'accuracy']
    accum       = {m: [] for m in metric_cols}
    rows        = []

    for j, finding in enumerate(findings):
        rng = np.random.default_rng(int(hashlib.md5(finding.encode()).hexdigest()[:8], 16))
        if finding not in label_df.columns:
            print(f'  {finding:<45s}: column not found, skipping')
            continue
        y_true  = label_df[finding].values
        y_pred  = preds_arr[:, j]
        y_score = scores_arr[:, j]
        mask    = y_true != -1
        if mask.sum() < 2 or len(np.unique(y_true[mask])) < 2:
            print(f'  {finding:<45s}: skipped (insufficient labels)')
            continue

        yt, yp, ys  = y_true[mask], y_pred[mask], y_score[mask]
        pos_idx     = np.where(yt == 1)[0]
        neg_idx     = np.where(yt == 0)[0]
        if no_balance:
            yt_k, yp_k, ys_k = yt, yp, ys
            n_neg_used = len(neg_idx)
        else:
            sampled_neg = rng.choice(neg_idx, size=min(len(pos_idx), len(neg_idx)), replace=False)
            keep        = np.concatenate([pos_idx, sampled_neg])
            yt_k, yp_k, ys_k = yt[keep], yp[keep], ys[keep]
            n_neg_used = len(sampled_neg)

        f1          = f1_score(yt_k, yp_k, zero_division=0)
        precision   = precision_score(yt_k, yp_k, zero_division=0)
        sensitivity = recall_score(yt_k, yp_k, zero_division=0)
        accuracy    = accuracy_score(yt_k, yp_k)
        try:
            auroc = roc_auc_score(yt_k, ys_k)
        except ValueError:
            auroc = float('nan')
        tn, fp, fn, tp = confusion_matrix(yt_k, yp_k, labels=[0, 1]).ravel()
        specificity = tn / (tn + fp) if (tn + fp) > 0 else float('nan')

        for m, v in zip(metric_cols, [f1, auroc, precision, sensitivity, specificity, accuracy]):
            accum[m].append(v)
        rows.append({
            'finding': finding, 'f1': f1, 'auroc': auroc,
            'precision': precision, 'sensitivity': sensitivity,
            'specificity': specificity, 'accuracy': accuracy,
            'n_pos': len(pos_idx), 'n_neg_sampled': n_neg_used,
        })
        print(
            f'  {finding:<45s}: F1={f1:.4f}  AUROC={auroc:.4f}  '
            f'Prec={precision:.4f}  Sens={sensitivity:.4f}  '
            f'Spec={specificity:.4f}  Acc={accuracy:.4f}  '
            f'(pos={len(pos_idx)}, neg_used={n_neg_used})'
        )

    macro = {m: float(np.nanmean(accum[m])) for m in metric_cols}
    rows.append({
        'finding': 'macro_avg', **{m: macro[m] for m in metric_cols},
        'n_pos': '', 'n_neg_sampled': '',
    })
    return rows, macro


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu',         type=int, default=0)
    parser.add_argument('--batch_size',  type=int, default=2)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--no_balance',  action='store_true',
                        help='Evaluate on all samples without balancing pos/neg')
    parser.add_argument('--pred_csv', default=None,
                        help='Path to save per-patient predicted findings CSV')
    parser.add_argument('--n_boot', type=int, default=0,
                        help='Number of bootstrap iterations for AUROC CI (0 = disabled)')
    args = parser.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    device = 'cuda:0'

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # ── labels and paths ──────────────────────────────────────────────────────
    label_df = pd.read_csv(LABEL_CSV)
    label_df['stem'] = label_df['VolumeName'].str.replace(r'\.nii\.gz$', '', regex=True)
    label_df['path'] = label_df['stem'].apply(stem_to_path)
    label_df = label_df[label_df['path'].apply(lambda p: p.exists())].reset_index(drop=True)
    stems = label_df['stem'].tolist()
    paths = label_df['path'].tolist()
    print(f'CT-RATE validation volumes: {len(stems)}')

    # ── image embeddings (cached) ─────────────────────────────────────────────
    cache_key  = hashlib.md5('_'.join(sorted(stems)).encode()).hexdigest()[:12]
    cache_path = CACHE_DIR / f'img_embs_ct_clip_ct_rate_{cache_key}.pt'

    if cache_path.exists():
        print(f'Loading cached image embeddings from {cache_path}')
        img_embs = torch.load(cache_path, weights_only=False).to(device)
    else:
        print('Building CT-CLIP model and encoding images...')
        clip, tokenizer = build_ctclip(device)

        dataset = CTVolumeDataset(stems, paths)
        loader  = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers)
        all_embs = {}
        with torch.no_grad():
            for batch_stems, vols in tqdm(loader, desc='Encoding images'):
                embs = clip.encode_image(vols.to(device))  # (B, 512) L2-normed
                for s, e in zip(batch_stems, embs):
                    all_embs[s] = e.cpu()

        img_embs_list = [all_embs[s] for s in stems]
        img_embs      = torch.stack(img_embs_list)
        torch.save(img_embs, cache_path)
        print(f'Saved image embeddings to {cache_path}')
        del clip
        img_embs = img_embs.to(device)

    # ── text prompts ──────────────────────────────────────────────────────────
    print('Encoding text prompts...')
    clip, tokenizer = build_ctclip(device)
    pos_mat, neg_mat = encode_text_prompts(clip, tokenizer, device)
    del clip

    pos_sim    = img_embs @ pos_mat.to(device).T   # (N, 18)
    neg_sim    = img_embs @ neg_mat.to(device).T
    preds_arr  = (pos_sim > neg_sim).cpu().numpy().astype(int)
    scores_arr = (pos_sim - neg_sim).cpu().numpy()

    if args.pred_csv:
        from pathlib import Path as _Path
        _Path(args.pred_csv).parent.mkdir(parents=True, exist_ok=True)
        _pred_df = pd.DataFrame(preds_arr, columns=FINDINGS)
        _pred_df.insert(0, 'scan_id', stems)
        _pred_df.to_csv(args.pred_csv, index=False)
        print(f'Predictions saved to {args.pred_csv}')

    # ── all 18 findings ───────────────────────────────────────────────────────
    print('\n--- Results (all 18 findings) ---')
    rows_all, macro_all = compute_metrics(label_df, FINDINGS, preds_arr, scores_arr, no_balance=args.no_balance)
    print(f'\nMacro-avg F1: {macro_all["f1"]:.4f}  AUROC: {macro_all["auroc"]:.4f}')

    bal_tag = 'unbalanced' if args.no_balance else 'balanced'
    csv_all = OUT_DIR / f'eval_zero_shot_ct_clip_ct_rate_{bal_tag}.csv'
    pd.DataFrame(rows_all).to_csv(csv_all, index=False)
    print(f'Results (all 18) saved to {csv_all}')

    if args.n_boot > 0:
        from bootstrap_utils import bootstrap_macro_auroc, format_boot_rows
        labels_mat_all = np.column_stack([
            label_df[f].values if f in label_df.columns else np.full(len(stems), -1)
            for f in FINDINGS
        ])
        pf_all, mb_all = bootstrap_macro_auroc(scores_arr, labels_mat_all, n_boot=args.n_boot)
        if len(mb_all) > 0:
            ci = np.percentile(mb_all, [2.5, 97.5])
            print(f'Bootstrap macro-avg AUROC all-18 (n={args.n_boot}): '
                  f'{mb_all.mean():.4f} ± {mb_all.std():.4f}  95% CI [{ci[0]:.4f}, {ci[1]:.4f}]')
        boot_dir = OUT_DIR / f'bootstrap_{args.n_boot}'
        boot_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(format_boot_rows(FINDINGS, pf_all, mb_all)).to_csv(
            boot_dir / f'bootstrap_auroc_{bal_tag}.csv', index=False)
        print(f'Bootstrap (all 18) saved to {boot_dir / f"bootstrap_auroc_{bal_tag}.csv"}')

    # ── CT-RATE/Merlin overlap (7 findings) ───────────────────────────────────
    overlap_idx    = [FINDINGS.index(f) for f in CT_RATE_MERLIN_OVERLAP if f in FINDINGS]
    overlap_preds  = preds_arr[:, overlap_idx]
    overlap_scores = scores_arr[:, overlap_idx]

    print(f'\n--- Results (CT-RATE/Merlin overlap, {len(CT_RATE_MERLIN_OVERLAP)} findings) ---')
    rows_ov, macro_ov = compute_metrics(
        label_df, CT_RATE_MERLIN_OVERLAP, overlap_preds, overlap_scores, no_balance=args.no_balance)
    print(f'\nMacro-avg F1: {macro_ov["f1"]:.4f}  AUROC: {macro_ov["auroc"]:.4f}')

    csv_ov = OUT_DIR / f'eval_zero_shot_ct_clip_ct_rate_merlin_overlap_{bal_tag}.csv'
    pd.DataFrame(rows_ov).to_csv(csv_ov, index=False)
    print(f'Results (overlap) saved to {csv_ov}')

    if args.n_boot > 0:
        from bootstrap_utils import bootstrap_macro_auroc, format_boot_rows
        labels_mat_ov = np.column_stack([
            label_df[f].values if f in label_df.columns else np.full(len(stems), -1)
            for f in CT_RATE_MERLIN_OVERLAP
        ])
        pf_ov, mb_ov = bootstrap_macro_auroc(overlap_scores, labels_mat_ov, n_boot=args.n_boot)
        if len(mb_ov) > 0:
            ci = np.percentile(mb_ov, [2.5, 97.5])
            print(f'Bootstrap macro-avg AUROC overlap (n={args.n_boot}): '
                  f'{mb_ov.mean():.4f} ± {mb_ov.std():.4f}  95% CI [{ci[0]:.4f}, {ci[1]:.4f}]')
        boot_dir = OUT_DIR / f'bootstrap_{args.n_boot}'
        boot_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(format_boot_rows(CT_RATE_MERLIN_OVERLAP, pf_ov, mb_ov)).to_csv(
            boot_dir / f'bootstrap_auroc_merlin_overlap_{bal_tag}.csv', index=False)
        print(f'Bootstrap (overlap) saved to {boot_dir / f"bootstrap_auroc_merlin_overlap_{bal_tag}.csv"}')


if __name__ == '__main__':
    main()
