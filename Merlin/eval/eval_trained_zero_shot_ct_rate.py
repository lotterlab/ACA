import argparse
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
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

EVAL_DIR  = Path(__file__).resolve().parent
REPO_ROOT = EVAL_DIR.parent
sys.path.insert(0, str(REPO_ROOT))

from merlin.models.build import TextEncoder
from train_merlin.dataset import ORGAN_NAMES
from train_merlin.models import (
    FVLMModel, MLPModel, SpatialTransformerModel, ACAModel, VISDBoostModel,
)


CT_RATE_ROOT = Path('/path/to/ctrate/dataset')
PACKED_DIR   = CT_RATE_ROOT / 'valid_fixed_merlin_packed'
FMAP_DIR     = CT_RATE_ROOT / 'valid_fixed_merlin_fmaps'
LABEL_CSV    = CT_RATE_ROOT / 'multi_abnormality_labels' / 'valid_predicted_labels.csv'

CKPT_PATH = REPO_ROOT / 'merlin' / 'models' / 'checkpoints' / \
            'i3_resnet_clinical_longformer_best_clip_04-02-2024_23-21-36_epoch_99.pt'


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

FINDING_ORGANS = {
    'Medical material':                   ['heart', 'aorta'],
    'Arterial wall calcification':        ['aorta', 'iliac_artery'],
    'Cardiomegaly':                       ['heart'],
    'Pericardial effusion':               ['heart'],
    'Coronary artery wall calcification': ['heart'],
    'Hiatal hernia':                      ['stomach', 'esophagus'],
    'Lymphadenopathy':                    None,
    'Emphysema':                          ['lung'],
    'Atelectasis':                        ['lung'],
    'Lung nodule':                        ['lung'],
    'Lung opacity':                       ['lung'],
    'Pulmonary fibrotic sequela':         ['lung'],
    'Pleural effusion':                   ['lung'],
    'Mosaic attenuation pattern':         ['lung'],
    'Peribronchial thickening':           ['lung', 'trachea'],
    'Consolidation':                      ['lung'],
    'Bronchiectasis':                     ['lung'],
    'Interlobular septal thickening':     ['lung'],
}



def build_text_encoder(device: str) -> TextEncoder:
    sd = torch.load(CKPT_PATH, map_location='cpu')
    text_state = {k.replace('encode_text.', ''): v
                  for k, v in sd.items() if k.startswith('encode_text.')}
    enc = TextEncoder()
    enc.load_state_dict(text_state, strict=True)
    return enc.eval().to(device)


def _cfg_matches(cfg: dict, model_type: str) -> bool:
    return cfg.get('model_type', '') == model_type


def load_model(checkpoint: str, model_type: str, device: str, config: str | None = None):
    import yaml
    ckpt  = torch.load(checkpoint, map_location='cpu')
    state = ckpt['model'] if 'model' in ckpt else ckpt

    cfg = {}
    if config and Path(config).exists():
        with open(config) as f:
            cfg = yaml.safe_load(f)
    else:
        ckpt_dir    = Path(checkpoint).parent
        configs_dir = REPO_ROOT / 'train_merlin' / 'configs'
        # Exact-stem match first, then prefix match — avoids confusing
        # config_spatial_transformer.yaml with config_spatial_transformer_layer3.yaml
        exact    = list(ckpt_dir.parent.glob('*.yaml')) + \
                   list(configs_dir.glob(f'**/config_{model_type}.yaml'))
        prefixed = list(configs_dir.glob(f'**/config_{model_type}_*.yaml'))
        candidates = exact + prefixed
        for c in candidates:
            with open(c) as f:
                loaded = yaml.safe_load(f)
            if _cfg_matches(loaded, model_type):
                cfg = loaded
                break

    if model_type == 'mlp':
        model = MLPModel(
            vis_in_dim      = cfg.get('vis_in_dim',      2048),
            text_in_dim     = cfg.get('text_dim',         512),
            proj_hidden_dim = cfg.get('proj_hidden_dim',  512),
            proj_out_dim    = cfg.get('proj_out_dim',     256),
        )
    elif model_type in ('aca_wo_scan', 'aca'):
        model = ACAModel(
            vis_in_dim           = cfg.get('vis_in_dim',          2048),
            text_in_dim          = cfg.get('text_dim',             512),
            inter_hidden_dim     = cfg.get('inter_hidden_dim',    1024),
            inter_out_dim        = cfg.get('inter_out_dim',       1024),
            inter_num_layers     = cfg.get('inter_num_layers',       2),
            inter_num_heads      = cfg.get('inter_num_heads',        4),
            inter_dropout        = cfg.get('inter_dropout',        0.1),
            inter_use_slot_embed = cfg.get('inter_use_slot_embed', True),
            proj_hidden_dim      = cfg.get('proj_hidden_dim',      512),
            proj_out_dim         = cfg.get('proj_out_dim',         256),
        )
    elif model_type == 'aca_wo_anatomy':
        model = ACAModel(
            vis_in_dim              = cfg.get('vis_in_dim',          2048),
            text_in_dim             = cfg.get('text_dim',             512),
            inter_hidden_dim        = cfg.get('inter_hidden_dim',    1024),
            inter_out_dim           = cfg.get('inter_out_dim',       1024),
            inter_num_layers        = cfg.get('inter_num_layers',       2),
            inter_num_heads         = cfg.get('inter_num_heads',        4),
            inter_dropout           = cfg.get('inter_dropout',        0.1),
            inter_use_slot_embed    = cfg.get('inter_use_slot_embed', True),
            proj_hidden_dim         = cfg.get('proj_hidden_dim',      512),
            proj_out_dim            = cfg.get('proj_out_dim',         256),
            use_report_mean_loss    = True,
            report_mean_shared_text = True,
            skip_organ_loss         = True,
        )
    elif model_type == 'fvlm':
        model = FVLMModel(
            ms_input_dim = cfg.get('ms_input_dim',  3840),
            vision_width = cfg.get('vision_width',  1024),
            embed_dim    = cfg.get('proj_out_dim',   256),
            text_dim     = cfg.get('text_dim',       512),
            num_heads    = cfg.get('fvlm_num_heads',   4),
            attn_dropout = cfg.get('fvlm_attn_dropout', 0.1),
        )
    elif model_type == 'spatial_transformer':
        model = SpatialTransformerModel(
            num_tokens      = cfg.get('num_tokens',       49),
            token_in_dim    = cfg.get('token_in_dim',   2048),
            text_dim        = cfg.get('text_dim',        512),
            hidden_dim      = cfg.get('hidden_dim',     1024),
            num_layers      = cfg.get('num_layers',        4),
            num_heads       = cfg.get('num_heads',         8),
            dropout         = cfg.get('dropout',         0.1),
            proj_hidden_dim = cfg.get('proj_hidden_dim', 512),
            proj_out_dim    = cfg.get('proj_out_dim',    256),
            use_mean_pool   = cfg.get('use_mean_pool',  False),
        )
        model._fmap_filename = cfg.get('fmap_filename', 'layer4_fmap.npy')
    elif model_type == 'visd_boost':
        model = VISDBoostModel(
            ms_input_dim = cfg.get('ms_input_dim',   3840),
            vision_width = cfg.get('vision_width',    256),
            embed_dim    = cfg.get('proj_out_dim',    256),
            text_dim     = cfg.get('text_dim',        512),
            num_heads    = cfg.get('num_heads',          4),
            attn_dropout = cfg.get('attn_dropout',    0.1),
            vq_num_codes = cfg.get('vq_num_codes',    512),
            vq_embed_dim = cfg.get('vq_embed_dim',    768),
            vq_vae_depth = cfg.get('vq_vae_depth',      2),
            vq_vae_heads = cfg.get('vq_vae_heads',     16),
            vq_commitment= cfg.get('vq_commitment',  0.25),
        )
        model.load_state_dict(state, strict=True)
        model.configure_phase(cfg.get('phase', 'finetune'))
        return model.eval().to(device)
    else:
        raise ValueError(f'Unknown model_type: {model_type!r}')

    model_keys = set(model.state_dict().keys())
    unexpected = set(state.keys()) - model_keys
    if unexpected:
        print(f'  [load_model] ignoring unexpected checkpoint keys: {unexpected}')
        state = {k: v for k, v in state.items() if k in model_keys}
    model.load_state_dict(state, strict=True)
    return model.eval().to(device)


def _proj_out_dim(model) -> int:
    if hasattr(model, 'visual_proj'):
        return model.visual_proj.net[-1].out_features
    if hasattr(model, 'vision_projs'):
        return model.vision_projs[0].out_features
    return 256



@torch.no_grad()
def encode_scan_mlp(data: dict, model, device: str) -> torch.Tensor | None:
    slot_ids = data['present'].nonzero(as_tuple=True)[0].tolist()
    if not slot_ids:
        return None
    feats = [model.visual_proj(data['embeddings'][i].unsqueeze(0).to(device)).squeeze(0)
             for i in slot_ids]
    return F.normalize(torch.stack(feats).mean(0), dim=0)


@torch.no_grad()
def encode_scan_transformer(data: dict, model, device: str) -> torch.Tensor | None:
    slot_ids = data['present'].nonzero(as_tuple=True)[0].tolist()
    if not slot_ids:
        return None
    embs_t  = data['embeddings'][slot_ids].to(device)
    pos_t   = data['positions'][slot_ids].to(device)
    slots_t = torch.tensor(slot_ids, dtype=torch.long, device=device)
    post = model.transformer.forward_batch([embs_t], [pos_t], [slots_t])
    return F.normalize(model.visual_proj(post[0]).mean(0), dim=0)


@torch.no_grad()
def encode_scan_fvlm(data: dict, model, device: str) -> torch.Tensor | None:
    slot_ids  = data['present'].nonzero(as_tuple=True)[0].tolist()
    ms_tokens = data.get('ms_tokens', {})
    feats = []
    for i in slot_ids:
        if i not in ms_tokens:
            continue
        feat = model.encode_organ(ms_tokens[i].to(device), i)
        feats.append(feat)
    if not feats:
        return None
    return F.normalize(torch.stack(feats).mean(0), dim=0)


@torch.no_grad()
def encode_scan_spatial(stem: str, model, device: str, fmap_dir: Path = FMAP_DIR) -> torch.Tensor | None:
    fmap_filename = getattr(model, '_fmap_filename', 'layer4_fmap.npy')
    fmap_path = fmap_dir / stem / fmap_filename
    if not fmap_path.exists():
        return None
    fmap   = np.load(fmap_path)                         # (C, D, H, W)
    t      = torch.from_numpy(fmap).mean(dim=1)         # (C, H, W)
    c, h, w = t.shape
    tokens = t.permute(1, 2, 0).reshape(1, h * w, c).to(device)
    return model.encode_scan(tokens).squeeze(0)         # (proj_out_dim,)



_BATCHED_TYPES = {'aca_wo_scan', 'aca', 'aca_wo_anatomy'}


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
        if not p.exists():
            return {'stem': stem, 'tokens': None}
        fmap   = np.load(p).astype(np.float32)              # (C, D, H, W)
        t      = torch.from_numpy(fmap).mean(dim=1)         # (C, H, W)
        c, h, w = t.shape
        tokens = t.permute(1, 2, 0).reshape(h * w, c)       # (H*W, C)
        return {'stem': stem, 'tokens': tokens}


@torch.no_grad()
def encode_dataset_spatial_batched(stems, fmap_dir, model, device, batch_size=64, num_workers=8):
    fmap_filename = getattr(model, '_fmap_filename', 'layer4_fmap.npy')
    dataset = FmapDataset(stems, fmap_dir, fmap_filename)
    loader  = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                         num_workers=num_workers, collate_fn=lambda x: x)
    results = {}
    for batch in tqdm(loader, desc='Encoding scans', unit='batch'):
        valid   = [s for s in batch if s['tokens'] is not None]
        for s in [s for s in batch if s['tokens'] is None]:
            results[s['stem']] = None
        if not valid:
            continue
        tokens = torch.stack([s['tokens'] for s in valid]).to(device)  # (B, H*W, C)
        embs   = model.encode_scan(tokens)                              # (B, proj_out_dim)
        for i, s in enumerate(valid):
            results[s['stem']] = F.normalize(embs[i], dim=0).cpu()
    return results


class CTRatePackedDataset(Dataset):
    def __init__(self, stems: list[str], packed_dir: Path):
        self.stems      = stems
        self.packed_dir = packed_dir

    def __len__(self):
        return len(self.stems)

    def __getitem__(self, idx):
        stem     = self.stems[idx]
        data     = torch.load(self.packed_dir / f'{stem}.pt', map_location='cpu', weights_only=False)
        slot_ids = data['present'].nonzero(as_tuple=True)[0].tolist()
        if not slot_ids:
            return {'stem': stem, 'embs': None, 'pos': None, 'slots': None}
        return {
            'stem':  stem,
            'embs':  data['embeddings'][slot_ids],
            'pos':   data['positions'][slot_ids],
            'slots': torch.tensor(slot_ids, dtype=torch.long),
        }


@torch.no_grad()
def encode_dataset_transformer_batched(
    stems, packed_dir, model, device, batch_size=64, num_workers=8,
):
    dataset = CTRatePackedDataset(stems, packed_dir)
    loader  = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                         num_workers=num_workers, collate_fn=lambda x: x)
    results = {}
    for batch in tqdm(loader, desc='Encoding scans', unit='batch'):
        valid   = [s for s in batch if s['embs'] is not None]
        invalid = [s for s in batch if s['embs'] is None]
        for s in invalid:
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
def encode_dataset_transformer_organ_dict_batched(stems, packed_dir, model, device,
                                                   batch_size=64, num_workers=8):
    """Returns {stem: {organ_name: (out_dim,) tensor}} — projected but not yet pooled."""
    dataset = CTRatePackedDataset(stems, packed_dir)
    loader  = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                         num_workers=num_workers, collate_fn=lambda x: x)
    results = {}
    for batch in tqdm(loader, desc='Encoding scans (organ dict)', unit='batch'):
        valid = [s for s in batch if s['embs'] is not None]
        for s in [s for s in batch if s['embs'] is None]:
            results[s['stem']] = {}
        if not valid:
            continue
        embs_list  = [s['embs'].to(device)  for s in valid]
        pos_list   = [s['pos'].to(device)   for s in valid]
        slots_list = [s['slots'].to(device) for s in valid]
        post = model.transformer.forward_batch(embs_list, pos_list, slots_list)
        for i, s in enumerate(valid):
            projected = model.visual_proj(post[i])   # (N_present, out_dim)
            names     = [ORGAN_NAMES[slot.item()] for slot in s['slots']]
            results[s['stem']] = {name: projected[k].cpu() for k, name in enumerate(names)}
    return results


@torch.no_grad()
def compute_scores_organ_guided(organ_dicts, stems, findings, finding_organs,
                                pos_mat, neg_mat, out_dim, device):
    """
    organ_dicts   : {stem: {organ_name: (out_dim,) tensor}} — unnormalized projections
    finding_organs: FINDING_ORGANS dict (finding → list[str] or None for systemic fallback)
    Returns preds_arr (n_scans, n_findings) int, scores_arr (n_scans, n_findings) float
    """
    n_scans, n_findings = len(stems), len(findings)
    scores = torch.zeros(n_scans, n_findings)
    for j, finding in enumerate(findings):
        organs = finding_organs.get(finding)   # None → all organs
        embs   = []
        for stem in stems:
            od         = organ_dicts.get(stem, {})
            candidates = [od[o] for o in organs if o in od] if organs else list(od.values())
            emb = F.normalize(torch.stack(candidates).mean(0), dim=0) if candidates \
                  else torch.zeros(out_dim)
            embs.append(emb)
        fe = torch.stack(embs).to(device)   # (n_scans, out_dim)
        scores[:, j] = ((fe * pos_mat[j]).sum(1) - (fe * neg_mat[j]).sum(1)).cpu()
    return (scores > 0).numpy().astype(int), scores.numpy()



@torch.no_grad()
def encode_finding_prompts(model, text_encoder, device: str, findings=None):
    """Returns pos_mat, neg_mat each (n_findings, proj_out_dim)."""
    if findings is None:
        findings = FINDINGS
    proj = model.text_proj
    pos_list, neg_list = [], []
    for finding in findings:
        p_raw = F.normalize(text_encoder(FINDING_PROMPTS[finding]['positive']), dim=-1).mean(0)
        n_raw = F.normalize(text_encoder(FINDING_PROMPTS[finding]['negative']), dim=-1).mean(0)
        pos_list.append(F.normalize(proj(p_raw.unsqueeze(0)).squeeze(0), dim=0))
        neg_list.append(F.normalize(proj(n_raw.unsqueeze(0)).squeeze(0), dim=0))
    return torch.stack(pos_list), torch.stack(neg_list)



def main(args):
    findings = CT_RATE_MERLIN_OVERLAP if args.merlin_overlap else FINDINGS

    label_df = pd.read_csv(LABEL_CSV)
    label_df['stem'] = label_df['VolumeName'].str.replace(r'\.nii\.gz$', '', regex=True)

    # keep only stems with packed files
    available = {p.stem for p in PACKED_DIR.glob('*.pt')}
    label_df  = label_df[label_df['stem'].isin(available)].reset_index(drop=True)
    stems     = label_df['stem'].tolist()
    print(f'Evaluating on {len(stems)} CT-RATE validation volumes')

    device = f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu'
    print(f'Device: {device}')
    print(f'Loading model ({args.model_type}) from {args.checkpoint} ...')
    model   = load_model(args.checkpoint, args.model_type, device, config=getattr(args, 'config', None))
    out_dim = _proj_out_dim(model)

    print('Encoding finding prompts ...')
    text_encoder     = build_text_encoder(device)
    pos_mat, neg_mat = encode_finding_prompts(model, text_encoder, device, findings=findings)
    del text_encoder

    use_organ_guided = (args.organ_pool == 'organ_guided' and args.model_type in _BATCHED_TYPES)
    if use_organ_guided:
        organ_dicts = encode_dataset_transformer_organ_dict_batched(
            stems, PACKED_DIR, model, device,
            batch_size=args.batch_size, num_workers=args.num_workers,
        )
        preds_arr, scores_arr = compute_scores_organ_guided(
            organ_dicts, stems, findings, FINDING_ORGANS,
            pos_mat.to(device), neg_mat.to(device), out_dim, device,
        )
    else:
        if args.organ_pool == 'organ_guided':
            print(f'Warning: --organ_pool organ_guided not supported for {args.model_type}, '
                  'falling back to mean pooling.')
        if args.model_type in _BATCHED_TYPES:
            emb_dict      = encode_dataset_transformer_batched(
                stems, PACKED_DIR, model, device,
                batch_size=args.batch_size, num_workers=args.num_workers,
            )
            img_embs_list = [
                emb_dict.get(s) if emb_dict.get(s) is not None else torch.zeros(out_dim)
                for s in stems
            ]
        elif args.model_type == 'spatial_transformer':
            fmap_dir = Path(args.fmap_dir) if args.fmap_dir else FMAP_DIR
            emb_dict = encode_dataset_spatial_batched(
                stems, fmap_dir, model, device,
                batch_size=args.batch_size, num_workers=args.num_workers,
            )
            img_embs_list = [
                emb_dict.get(s) if emb_dict.get(s) is not None else torch.zeros(out_dim)
                for s in stems
            ]
        else:
            encode_fn_map = {
                'mlp':        encode_scan_mlp,
                'fvlm':       encode_scan_fvlm,
                'visd_boost': encode_scan_fvlm,
            }
            encode_fn     = encode_fn_map.get(args.model_type, encode_scan_transformer)
            img_embs_list = []
            for stem in tqdm(stems, desc='Encoding scans'):
                data = torch.load(PACKED_DIR / f'{stem}.pt', map_location='cpu', weights_only=False)
                emb  = encode_fn(data, model, device)
                img_embs_list.append(emb.cpu() if emb is not None else torch.zeros(out_dim))
        img_embs   = torch.stack(img_embs_list).to(device)
        pos_sim    = img_embs @ pos_mat.to(device).T
        neg_sim    = img_embs @ neg_mat.to(device).T
        preds_arr  = (pos_sim > neg_sim).cpu().numpy().astype(int)
        scores_arr = (pos_sim - neg_sim).cpu().numpy()

    if args.pred_csv:
        from pathlib import Path as _Path
        _Path(args.pred_csv).parent.mkdir(parents=True, exist_ok=True)
        _pred_df = pd.DataFrame(preds_arr, columns=findings)
        _pred_df.insert(0, 'scan_id', stems)
        _pred_df.to_csv(args.pred_csv, index=False)
        print(f'Predictions saved to {args.pred_csv}')

    rng = np.random.default_rng(42)
    print('\n--- Results ---')
    rows        = []
    metric_cols = ['f1', 'auroc', 'precision', 'sensitivity', 'specificity', 'accuracy']
    accum       = {m: [] for m in metric_cols}

    for j, finding in enumerate(findings):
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
    print(f'Model: {args.model_type}  |  Checkpoint: {args.checkpoint}')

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
    ckpt_name = Path(args.checkpoint).stem
    if args.merlin_overlap and args.cross:
        prefix = 'eval_ct_rate_merlin_overlap_cross'
    elif args.merlin_overlap:
        prefix = 'eval_ct_rate_merlin_overlap_zero_shot'
    elif args.cross:
        prefix = 'eval_ct_rate_cross'
    else:
        prefix = 'eval_ct_rate_zero_shot'
    suffix   = '_organ_guided' if args.organ_pool == 'organ_guided' else ''
    suffix  += '_unbalanced' if args.no_balance else '_balanced'
    csv_path = Path(args.checkpoint).parent / f'{prefix}_{ckpt_name}{suffix}.csv'
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    print(f'Results saved to {csv_path}')

    if args.n_boot > 0:
        from bootstrap_utils import bootstrap_macro_auroc, format_boot_rows
        valid_fidx     = [j for j, f in enumerate(findings) if f in label_df.columns]
        valid_findings = [findings[j] for j in valid_fidx]
        labels_mat = np.column_stack([label_df[f].values for f in valid_findings])
        scores_mat = scores_arr[:, valid_fidx]
        per_finding, macro_boots = bootstrap_macro_auroc(scores_mat, labels_mat, n_boot=args.n_boot)
        if len(macro_boots) > 0:
            ci = np.percentile(macro_boots, [2.5, 97.5])
            print(f'Bootstrap macro-avg AUROC (n={args.n_boot}): '
                  f'{macro_boots.mean():.4f} ± {macro_boots.std():.4f}  '
                  f'95% CI [{ci[0]:.4f}, {ci[1]:.4f}]')
        boot_dir = Path(args.checkpoint).parent / f'bootstrap_{args.n_boot}'
        boot_dir.mkdir(parents=True, exist_ok=True)
        boot_csv = boot_dir / f'bootstrap_auroc_{prefix}_{ckpt_name}{suffix}.csv'
        pd.DataFrame(format_boot_rows(valid_findings, per_finding, macro_boots)).to_csv(boot_csv, index=False)
        print(f'Bootstrap results saved to {boot_csv}')

    if args.organ_pool == 'organ_guided':
        mapping_rows = [
            {'finding': f, 'primary_organs': ','.join(FINDING_ORGANS[f]) if FINDING_ORGANS[f] else 'ALL'}
            for f in findings
        ]
        mapping_path = Path(args.checkpoint).parent / 'finding_organ_mapping_ct_rate.csv'
        pd.DataFrame(mapping_rows).to_csv(mapping_path, index=False)
        print(f'Finding→organ mapping saved to {mapping_path}')


if __name__ == '__main__':
    _SUPPORTED = [
        'mlp', 'aca_wo_scan', 'aca', 'aca_wo_anatomy',
        'fvlm', 'spatial_transformer', 'visd_boost',
    ]
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint',  required=True,
                        help='Path to best.pt or epoch_XXX.pt')
    parser.add_argument('--model_type',  required=True, choices=_SUPPORTED)
    parser.add_argument('--config',      default=None,
                        help='Path to training config yaml (optional; auto-detected if omitted)')
    parser.add_argument('--fmap_dir',    default=None,
                        help='Override fmap directory (default: valid_fixed_merlin_fmaps)')
    parser.add_argument('--cross',          action='store_true',
                        help='Mark as cross-dataset eval (renames output CSV to eval_ct_rate_cross_*)')
    parser.add_argument('--merlin_overlap', action='store_true',
                        help='Evaluate only the 7 findings shared with Merlin training set')
    parser.add_argument('--organ_pool', choices=['mean', 'organ_guided'], default='mean',
                        help='mean: average all organ embs (default); '
                             'organ_guided: use per-finding anatomical organ subset')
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
    main(parser.parse_args())
