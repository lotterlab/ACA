import argparse
import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
)
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from merlin import Merlin
from merlin.data import DataLoader

CT_RATE_ROOT = Path('/path/to/ctrate/dataset')
VALID_FIXED  = CT_RATE_ROOT / 'valid_fixed'
LABEL_CSV    = CT_RATE_ROOT / 'multi_abnormality_labels' / 'valid_predicted_labels.csv'
CACHE_DIR    = Path(os.path.dirname(os.path.abspath(__file__))) / 'cache'

# 18 CT-RATE findings — keys match CSV column names exactly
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
            'pericardial fluid', 'fluid around the heart',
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
            'coronary artery calcifications are present',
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
            'gastric fundus herniating through the hiatus',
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
            'lymph nodes are enlarged by size criteria',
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
            'paraseptal emphysema', 'hyperinflated lungs with emphysema',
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
            'bibasilar atelectasis', 'basilar atelectasis', 'dependent atelectasis',
            'subsegmental atelectasis', 'lobar atelectasis',
        ],
        'negative': [
            'no atelectasis', 'no evidence of atelectasis',
            'lungs without atelectasis', 'no basilar atelectasis',
            'no subsegmental atelectasis',
        ],
    },
    'Lung nodule': {
        'positive': [
            'lung nodule', 'pulmonary nodule', 'lung nodule is present',
            'solitary pulmonary nodule', 'multiple pulmonary nodules',
            'ground glass nodule', 'solid lung nodule',
            'subsolid pulmonary nodule',
        ],
        'negative': [
            'no lung nodule', 'no pulmonary nodules',
            'no evidence of lung nodule', 'lungs are clear of nodules',
            'no focal nodular density',
        ],
    },
    'Lung opacity': {
        'positive': [
            'lung opacity', 'pulmonary opacity', 'there is lung opacity',
            'ground glass opacity', 'airspace opacity',
            'bilateral lung opacities', 'focal lung opacity',
            'diffuse lung opacity',
        ],
        'negative': [
            'no lung opacity', 'no pulmonary opacity',
            'lungs are clear', 'no airspace opacities',
            'no ground glass opacity',
        ],
    },
    'Pulmonary fibrotic sequela': {
        'positive': [
            'pulmonary fibrotic sequela', 'pulmonary fibrosis',
            'fibrotic changes in the lungs', 'lung fibrosis',
            'subpleural fibrosis', 'fibrotic scarring of the lung',
            'honeycombing', 'traction bronchiectasis',
        ],
        'negative': [
            'no pulmonary fibrosis', 'no fibrotic changes',
            'no fibrotic sequela', 'lungs without fibrosis',
            'no honeycombing', 'no fibrotic scarring',
        ],
    },
    'Pleural effusion': {
        'positive': [
            'pleural effusion', 'pleural effusion is present',
            'there is a pleural effusion', 'small pleural effusion',
            'moderate pleural effusion', 'large pleural effusion',
            'bilateral pleural effusions', 'trace pleural effusion',
        ],
        'negative': [
            'no pleural effusion', 'no pleural effusions',
            'pleural spaces are clear', 'no pleural fluid',
            'no significant pleural effusion',
        ],
    },
    'Mosaic attenuation pattern': {
        'positive': [
            'mosaic attenuation pattern', 'mosaic attenuation',
            'mosaic perfusion pattern', 'heterogeneous lung attenuation',
            'geographic areas of differing attenuation',
            'air trapping with mosaic pattern',
        ],
        'negative': [
            'no mosaic attenuation', 'no mosaic pattern',
            'lung attenuation is homogeneous', 'no heterogeneous lung density',
            'no air trapping pattern',
        ],
    },
    'Peribronchial thickening': {
        'positive': [
            'peribronchial thickening', 'peribronchial cuffing',
            'bronchial wall thickening', 'thickening of the bronchial walls',
            'peribronchovascular thickening',
        ],
        'negative': [
            'no peribronchial thickening', 'no bronchial wall thickening',
            'bronchial walls are normal', 'no peribronchial cuffing',
        ],
    },
    'Consolidation': {
        'positive': [
            'consolidation', 'airspace consolidation', 'consolidation is present',
            'lobar consolidation', 'segmental consolidation',
            'bilateral consolidation', 'patchy consolidation',
            'consolidation consistent with pneumonia',
        ],
        'negative': [
            'no consolidation', 'no airspace consolidation',
            'lungs without consolidation', 'no lobar consolidation',
            'no consolidative opacity',
        ],
    },
    'Bronchiectasis': {
        'positive': [
            'bronchiectasis', 'bronchiectasis is present',
            'cylindrical bronchiectasis', 'cystic bronchiectasis',
            'varicose bronchiectasis', 'bilateral bronchiectasis',
            'dilated bronchi consistent with bronchiectasis',
        ],
        'negative': [
            'no bronchiectasis', 'bronchi are not dilated',
            'no evidence of bronchiectasis', 'airways are normal',
        ],
    },
    'Interlobular septal thickening': {
        'positive': [
            'interlobular septal thickening', 'thickened interlobular septa',
            'septal thickening', 'Kerley lines',
            'interstitial septal thickening',
            'smooth interlobular septal thickening',
            'nodular interlobular septal thickening',
        ],
        'negative': [
            'no interlobular septal thickening', 'no septal thickening',
            'interlobular septa are normal', 'no Kerley lines',
            'no interstitial thickening',
        ],
    },
}

FINDINGS = list(FINDING_PROMPTS.keys())

CT_RATE_MERLIN_OVERLAP = [
    'Atelectasis', 'Cardiomegaly', 'Hiatal hernia', 'Lymphadenopathy',
    'Pleural effusion', 'Arterial wall calcification',
    'Coronary artery wall calcification',
]


def stem_to_path(stem: str) -> Path:
    """
    Convert a CT-RATE stem (e.g. 'valid_1_a_1') to its .nii.gz path.
    Directory layout: valid_fixed/{subject}/{subject_a}/{stem}.nii.gz
    e.g. valid_fixed/valid_1/valid_1_a/valid_1_a_1.nii.gz
    """
    subject_a   = stem.rsplit('_', 1)[0]          # 'valid_1_a'
    subject     = subject_a.rsplit('_', 1)[0]     # 'valid_1'
    return VALID_FIXED / subject / subject_a / f'{stem}.nii.gz'


def precompute_text_embeddings(text_encoder, device, findings=None):
    """Returns pos_mat, neg_mat each (n_findings, 512), L2-normalised."""
    if findings is None:
        findings = FINDINGS
    pos_list, neg_list = [], []
    with torch.no_grad():
        for finding in findings:
            p = F.normalize(text_encoder(FINDING_PROMPTS[finding]['positive']), dim=-1).mean(0)
            n = F.normalize(text_encoder(FINDING_PROMPTS[finding]['negative']), dim=-1).mean(0)
            pos_list.append(F.normalize(p, dim=0))
            neg_list.append(F.normalize(n, dim=0))
    return torch.stack(pos_list), torch.stack(neg_list)


def main(args):
    findings = CT_RATE_MERLIN_OVERLAP if args.merlin_overlap else FINDINGS

    CACHE_DIR.mkdir(exist_ok=True)

    label_df = pd.read_csv(LABEL_CSV)
    label_df['stem'] = label_df['VolumeName'].str.replace(r'\.nii\.gz$', '', regex=True)
    label_df['path'] = label_df['stem'].apply(lambda s: str(stem_to_path(s)))
    label_df = label_df[label_df['path'].apply(os.path.exists)].reset_index(drop=True)
    print(f'CT-RATE validation volumes found on disk: {len(label_df)}')

    device = args.device
    print(f'Device: {device}')

    # Cache image embeddings keyed by sorted stems
    stems_key     = '_'.join(sorted(label_df['stem'].tolist()))
    emb_cache_key = hashlib.md5(stems_key.encode()).hexdigest()[:12]
    emb_cache_path = CACHE_DIR / f'img_embs_ct_rate_{emb_cache_key}.pt'

    if emb_cache_path.exists():
        print(f'Loading cached image embeddings from {emb_cache_path}')
        img_embs = torch.load(emb_cache_path, weights_only=False)
    else:
        model    = Merlin().eval().to(device)
        datalist = [{'image': row['path']} for _, row in label_df.iterrows()]
        loader   = DataLoader(
            datalist    = datalist,
            cache_dir   = str(CACHE_DIR),
            batchsize   = args.batch_size,
            shuffle     = False,
            num_workers = args.num_workers,
        )
        all_embs = []
        with torch.no_grad():
            for batch in tqdm(loader, desc='Encoding images'):
                emb = F.normalize(model.model.encode_image(batch['image'].to(device))[0], dim=-1)
                all_embs.append(emb.cpu())
        img_embs = torch.cat(all_embs, dim=0)   # (N, 512)
        torch.save(img_embs, emb_cache_path)
        print(f'Saved image embeddings to {emb_cache_path}')
        del model

    # Encode text prompts (fast — no cache needed)
    print('Encoding text prompts...')
    model = Merlin().eval().to(device)
    pos_mat, neg_mat = precompute_text_embeddings(model.model.encode_text, device, findings=findings)
    del model

    img_embs = img_embs.to(device)   # (N, 512)
    pos_mat  = pos_mat.to(device)    # (18, 512)
    neg_mat  = neg_mat.to(device)    # (18, 512)

    pos_sim    = img_embs @ pos_mat.T    # (N, 18)
    neg_sim    = img_embs @ neg_mat.T    # (N, 18)
    preds_arr  = (pos_sim > neg_sim).cpu().numpy().astype(int)
    scores_arr = (pos_sim - neg_sim).cpu().numpy()

    if args.pred_csv:
        from pathlib import Path as _Path
        _Path(args.pred_csv).parent.mkdir(parents=True, exist_ok=True)
        _pred_df = pd.DataFrame(preds_arr, columns=findings)
        _pred_df.insert(0, 'scan_id', label_df['stem'].tolist())
        _pred_df.to_csv(args.pred_csv, index=False)
        print(f'Predictions saved to {args.pred_csv}')

    rng = np.random.default_rng(42)
    print('\n--- Results ---')
    metric_cols = ['f1', 'auroc', 'precision', 'sensitivity', 'specificity', 'accuracy']
    accum       = {m: [] for m in metric_cols}
    rows        = []

    for j, finding in enumerate(findings):
        if finding not in label_df.columns:
            print(f'  {finding:<45s}: column not found, skipping')
            continue
        y_true  = label_df[finding].values
        y_pred  = preds_arr[:, j]
        y_score = scores_arr[:, j]

        mask = y_true != -1
        if mask.sum() < 2 or len(np.unique(y_true[mask])) < 2:
            print(f'  {finding:<45s}: skipped (insufficient labels)')
            continue
        yt = y_true[mask]
        yp = y_pred[mask]
        ys = y_score[mask]

        pos_idx = np.where(yt == 1)[0]
        neg_idx = np.where(yt == 0)[0]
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
            'finding':       finding,
            'f1':            f1,
            'auroc':         auroc,
            'precision':     precision,
            'sensitivity':   sensitivity,
            'specificity':   specificity,
            'accuracy':      accuracy,
            'n_pos':         len(pos_idx),
            'n_neg_sampled': n_neg_used,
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
    print(
        f'Macro-avg Prec: {macro["precision"]:.4f}  '
        f'Sens: {macro["sensitivity"]:.4f}  '
        f'Spec: {macro["specificity"]:.4f}  '
        f'Acc: {macro["accuracy"]:.4f}'
    )

    rows.append({
        'finding':       'macro_avg',
        'f1':            macro['f1'],
        'auroc':         macro['auroc'],
        'precision':     macro['precision'],
        'sensitivity':   macro['sensitivity'],
        'specificity':   macro['specificity'],
        'accuracy':      macro['accuracy'],
        'n_pos':         '',
        'n_neg_sampled': '',
    })
    suffix   = 'merlin_overlap' if args.merlin_overlap else 'all'
    suffix  += '_unbalanced' if args.no_balance else '_balanced'
    csv_path = Path(os.path.dirname(os.path.abspath(__file__))) / f'eval_zero_shot_cls_ct_rate_{suffix}_metrics.csv'
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    print(f'Results saved to {csv_path}')

    if args.n_boot > 0:
        from bootstrap_utils import bootstrap_macro_auroc, format_boot_rows
        labels_mat = np.column_stack([
            label_df[f].values if f in label_df.columns else np.full(len(label_df), -1)
            for f in findings
        ])
        per_finding, macro_boots = bootstrap_macro_auroc(scores_arr, labels_mat, n_boot=args.n_boot)
        if len(macro_boots) > 0:
            ci = np.percentile(macro_boots, [2.5, 97.5])
            print(f'Bootstrap macro-avg AUROC (n={args.n_boot}): '
                  f'{macro_boots.mean():.4f} ± {macro_boots.std():.4f}  '
                  f'95% CI [{ci[0]:.4f}, {ci[1]:.4f}]')
        boot_dir = csv_path.parent / f'bootstrap_{args.n_boot}'
        boot_dir.mkdir(parents=True, exist_ok=True)
        boot_csv = boot_dir / f'bootstrap_auroc_{suffix}.csv'
        pd.DataFrame(format_boot_rows(findings, per_finding, macro_boots)).to_csv(boot_csv, index=False)
        print(f'Bootstrap results saved to {boot_csv}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--device',         default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--batch_size',     type=int, default=4)
    parser.add_argument('--num_workers',    type=int, default=4)
    parser.add_argument('--merlin_overlap', action='store_true',
                        help='Evaluate only the 7 findings shared with Merlin training set')
    parser.add_argument('--no_balance',     action='store_true',
                        help='Evaluate on all samples without balancing pos/neg')
    parser.add_argument('--pred_csv', default=None,
                        help='Path to save per-patient predicted findings CSV')
    parser.add_argument('--n_boot', type=int, default=0,
                        help='Number of bootstrap iterations for AUROC CI (0 = disabled)')
    main(parser.parse_args())
