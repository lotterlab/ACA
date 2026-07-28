import argparse
import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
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
from train_ct_clip.train import build_model

CTCLIP_CKPT  = ROOT / 'models' / 'CT-CLIP-Related' / 'CT-CLIP_v2.pt'
CT_RATE_ROOT = Path('/path/to/ctrate/dataset')
LABEL_CSV    = CT_RATE_ROOT / 'multi_abnormality_labels' / 'valid_predicted_labels.csv'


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
def encode_finding_prompts(clip, tokenizer, model, device: str):
    """Returns pos_mat, neg_mat: (n_findings, proj_out_dim)."""
    proj = model.text_proj
    pos_list, neg_list = [], []
    for finding in FINDINGS:
        def _enc(prompts):
            toks = tokenizer(
                prompts, return_tensors='pt', padding='max_length',
                truncation=True, max_length=512,
            ).to(device)
            raw  = clip.encode_text(toks)                           # (n, 512) L2-normed
            mean = F.normalize(raw.mean(0), dim=0)                  # (512,)
            return F.normalize(proj(mean.unsqueeze(0)).squeeze(0), dim=0)
        pos_list.append(_enc(FINDING_PROMPTS[finding]['positive']))
        neg_list.append(_enc(FINDING_PROMPTS[finding]['negative']))
    return torch.stack(pos_list), torch.stack(neg_list)             # (18, proj_out_dim)


@torch.no_grad()
def encode_scan_mlp(data: dict, model, device: str) -> torch.Tensor | None:
    slot_ids = data['present'].nonzero(as_tuple=True)[0].tolist()
    if not slot_ids:
        return None
    feats = [model.visual_proj(data['embeddings'][i].unsqueeze(0).to(device)).squeeze(0)
             for i in slot_ids]
    return F.normalize(torch.stack(feats).mean(0), dim=0)


@torch.no_grad()
def encode_scan_fvlm(data: dict, model, device: str) -> torch.Tensor | None:
    slot_ids = data['present'].nonzero(as_tuple=True)[0].tolist()
    tokens_d = data.get('tokens', {})
    feats = []
    for i in slot_ids:
        if i not in tokens_d:
            continue
        feats.append(model.encode_organ(tokens_d[i].to(device), i))
    if not feats:
        return None
    return F.normalize(torch.stack(feats).mean(0), dim=0)


class PackedDataset(Dataset):
    def __init__(self, stems: list[str], packed_dir: Path):
        self.stems      = stems
        self.packed_dir = packed_dir

    def __len__(self):
        return len(self.stems)

    def __getitem__(self, idx):
        stem     = self.stems[idx]
        data     = torch.load(self.packed_dir / f'{stem}.pt',
                              map_location='cpu', weights_only=False)
        slot_ids = data['present'].nonzero(as_tuple=True)[0].tolist()
        if not slot_ids:
            return {'stem': stem, 'embs': None, 'pos': None, 'slots': None}
        return {
            'stem':  stem,
            'embs':  data['embeddings'][slot_ids],
            'pos':   data['positions'][slot_ids],
            'slots': torch.tensor(slot_ids, dtype=torch.long),
        }


class FmapDataset(Dataset):
    def __init__(self, stems: list[str], fmap_dir: Path, fmap_filename: str):
        self.stems         = stems
        self.fmap_dir      = fmap_dir
        self.fmap_filename = fmap_filename

    def __len__(self):
        return len(self.stems)

    def __getitem__(self, idx):
        stem = self.stems[idx]
        p    = self.fmap_dir / stem / self.fmap_filename
        if not p.exists() or p.stat().st_size < 3_000_000:
            return {'stem': stem, 'tokens': None}
        fmap    = np.load(p).astype(np.float32)       # (C, D, H, W)
        t       = torch.from_numpy(fmap).mean(dim=1)  # (C, H, W)
        c, h, w = t.shape
        tokens  = t.permute(1, 2, 0).reshape(h * w, c)  # (H*W, C)
        return {'stem': stem, 'tokens': tokens}


@torch.no_grad()
def encode_dataset_transformer(stems, packed_dir, model, device, batch_size, num_workers):
    dataset = PackedDataset(stems, packed_dir)
    loader  = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                         num_workers=num_workers, collate_fn=lambda x: x)
    results = {}
    for batch in tqdm(loader, desc='Encoding scans', unit='batch'):
        valid   = [s for s in batch if s['embs'] is not None]
        for s in [s for s in batch if s['embs'] is None]:
            results[s['stem']] = None
        if not valid:
            continue
        embs_list  = [s['embs'].to(device)  for s in valid]
        pos_list   = [s['pos'].to(device)   for s in valid]
        slots_list = [s['slots'].to(device) for s in valid]
        post = model.transformer.forward_batch(embs_list, pos_list, slots_list)
        for i, s in enumerate(valid):
            emb = F.normalize(model.visual_proj(post[i]).mean(0), dim=0)
            results[s['stem']] = emb.cpu()
    return results


@torch.no_grad()
def encode_dataset_spatial(stems, fmap_dir, fmap_filename, model, device,
                            batch_size, num_workers):
    dataset = FmapDataset(stems, fmap_dir, fmap_filename)
    loader  = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                         num_workers=num_workers, collate_fn=lambda x: x)
    results = {}
    for batch in tqdm(loader, desc='Encoding scans', unit='batch'):
        valid = [s for s in batch if s['tokens'] is not None]
        for s in [s for s in batch if s['tokens'] is None]:
            results[s['stem']] = None
        if not valid:
            continue
        tokens = torch.stack([s['tokens'] for s in valid]).to(device)  # (B, H*W, C)
        embs   = model.encode_scan(tokens)                              # (B, proj_out_dim)
        for i, s in enumerate(valid):
            results[s['stem']] = F.normalize(embs[i], dim=0).cpu()
    return results


def _proj_out_dim(model) -> int:
    if hasattr(model, 'visual_proj'):
        return model.visual_proj.net[-1].out_features
    if hasattr(model, 'vision_projs'):
        return model.vision_projs[0].out_features
    return 256


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True, help='Path to training config yaml')
    parser.add_argument('--ckpt',   required=True, help='Path to checkpoint .pt')
    parser.add_argument('--no_balance',  action='store_true',
                        help='Evaluate on all samples without balancing pos/neg')
    parser.add_argument('--gpu',         type=int, default=0)
    parser.add_argument('--batch_size',  type=int, default=64)
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--eval_pooling',
                        choices=['organ_mean'],
                        default='organ_mean',
                        help='Post-transformer organ embedding pooling strategy')
    parser.add_argument('--pred_csv', default=None,
                        help='Path to save per-patient predicted findings CSV')
    parser.add_argument('--n_boot', type=int, default=0,
                        help='Bootstrap iterations for macro-avg AUROC CI (0 = disabled)')
    args = parser.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    device = 'cuda:0'

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    model_type = cfg['model_type']

    # ── derive eval data paths ──────────────────────────────────────────────────
    # Always read from the CT-RATE validation split under CT_RATE_ROOT (set at the
    # top of this file), independent of whatever packed_dir/fmap_dir the training
    # config points at — evaluation must never fall back to the training split.
    if model_type == 'spatial_transformer':
        fmap_dir      = CT_RATE_ROOT / 'valid_fixed_ctclip_fmaps'
        fmap_filename = cfg.get('fmap_filename', 'full_fmap_12.npy')
    else:
        packed_dir = CT_RATE_ROOT / 'valid_fixed_ctclip_packed_downsampled'

    # ── load model ────────────────────────────────────────────────────────────
    model  = build_model(cfg, torch.device(device))
    ckpt   = torch.load(args.ckpt, map_location=device)
    strict = True
    missing, unexpected = model.load_state_dict(ckpt['model'], strict=strict)
    if unexpected:
        print(f'  [load] ignored {len(unexpected)} unexpected keys (cls heads)')
    if model_type == 'visd_boost':
        model.configure_phase(cfg.get('phase', 'finetune'))
    model.eval()
    out_dim = _proj_out_dim(model)
    print(f'Loaded {model_type} from epoch {ckpt.get("epoch", "?")}')

    # ── labels ────────────────────────────────────────────────────────────────
    label_df = pd.read_csv(LABEL_CSV)
    label_df['stem'] = label_df['VolumeName'].str.replace(r'\.nii\.gz$', '', regex=True)

    if model_type == 'spatial_transformer':
        available = {p.parent.name for p in fmap_dir.glob(f'*/{fmap_filename}')
                     if p.stat().st_size >= 3_000_000}
    else:
        available = {p.stem for p in packed_dir.glob('*.pt')}

    label_df = label_df[label_df['stem'].isin(available)].reset_index(drop=True)
    stems    = label_df['stem'].tolist()
    print(f'Evaluating on {len(stems)} CT-RATE validation scans')

    # ── encode finding prompts ────────────────────────────────────────────────
    print('Loading CT-CLIP text encoder and encoding finding prompts...')
    clip, tokenizer = build_ctclip(device)
    pos_mat, neg_mat = encode_finding_prompts(clip, tokenizer, model, device)
    del clip
    print(f'Encoded {len(FINDINGS)} findings → shape {tuple(pos_mat.shape)}')

    # ── encode all scans ──────────────────────────────────────────────────────
    _BATCHED_TYPES = {'aca_wo_scan', 'aca', 'aca_wo_anatomy'}

    if model_type == 'spatial_transformer':
        emb_dict = encode_dataset_spatial(
            stems, fmap_dir, fmap_filename, model, device,
            args.batch_size, args.num_workers)
    elif model_type in _BATCHED_TYPES:
        emb_dict = encode_dataset_transformer(
            stems, packed_dir, model, device,
            args.batch_size, args.num_workers)
    else:
        encode_fn = encode_scan_fvlm if model_type in ('fvlm', 'visd_boost') else encode_scan_mlp
        emb_dict  = {}
        for stem in tqdm(stems, desc='Encoding scans'):
            data = torch.load(packed_dir / f'{stem}.pt',
                              map_location='cpu', weights_only=False)
            emb  = encode_fn(data, model, device)
            emb_dict[stem] = emb.cpu() if emb is not None else None

    img_embs_list = [
        emb_dict.get(s) if emb_dict.get(s) is not None else torch.zeros(out_dim)
        for s in stems
    ]
    img_embs   = torch.stack(img_embs_list).to(device)
    pos_sim    = img_embs @ pos_mat.to(device).T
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

    # ── metrics ───────────────────────────────────────────────────────────────
    metric_cols = ['f1', 'auroc', 'precision', 'sensitivity', 'specificity', 'accuracy']
    accum       = {m: [] for m in metric_cols}
    rows        = []

    print('\n--- Results ---')
    for j, finding in enumerate(FINDINGS):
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
        if args.no_balance:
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
    print(f'\nMacro-avg F1:    {macro["f1"]:.4f}')
    print(f'Macro-avg AUROC: {macro["auroc"]:.4f}')
    print(f'Macro-avg Prec:  {macro["precision"]:.4f}  '
          f'Sens: {macro["sensitivity"]:.4f}  '
          f'Spec: {macro["specificity"]:.4f}  '
          f'Acc: {macro["accuracy"]:.4f}')
    print(f'Model: {model_type}  |  Checkpoint: {args.ckpt}')

    out_dir = Path(cfg['output_dir']) / 'zero_shot_ct_rate'
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_name = Path(args.ckpt).stem
    rows.append({
        'finding': 'macro_avg', 'f1': macro['f1'], 'auroc': macro['auroc'],
        'precision': macro['precision'], 'sensitivity': macro['sensitivity'],
        'specificity': macro['specificity'], 'accuracy': macro['accuracy'],
        'n_pos': '', 'n_neg_sampled': '',
    })
    bal_tag  = 'unbalanced' if args.no_balance else 'balanced'
    csv_path = out_dir / f'eval_zero_shot_ct_rate_{ckpt_name}_{bal_tag}.csv'
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    print(f'Results saved to {csv_path}')

    if args.n_boot > 0:
        from bootstrap_utils import bootstrap_macro_auroc, format_boot_rows
        valid_fidx     = [j for j, f in enumerate(FINDINGS) if f in label_df.columns]
        valid_findings = [FINDINGS[j] for j in valid_fidx]
        labels_mat = np.column_stack([label_df[f].values for f in valid_findings])
        scores_mat = scores_arr[:, valid_fidx]
        per_finding, macro_boots = bootstrap_macro_auroc(scores_mat, labels_mat, n_boot=args.n_boot)
        if len(macro_boots) > 0:
            ci = np.percentile(macro_boots, [2.5, 97.5])
            print(f'Bootstrap macro-avg AUROC (n={args.n_boot}): '
                  f'{macro_boots.mean():.4f} ± {macro_boots.std():.4f}  '
                  f'95% CI [{ci[0]:.4f}, {ci[1]:.4f}]')
        boot_dir = out_dir / f'bootstrap_{args.n_boot}'
        boot_dir.mkdir(parents=True, exist_ok=True)
        boot_csv = boot_dir / f'bootstrap_auroc_{ckpt_name}_{bal_tag}.csv'
        pd.DataFrame(format_boot_rows(valid_findings, per_finding, macro_boots)).to_csv(boot_csv, index=False)
        print(f'Bootstrap results saved to {boot_csv}')


if __name__ == '__main__':
    main()
