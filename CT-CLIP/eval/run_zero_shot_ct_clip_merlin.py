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

CTCLIP_CKPT     = ROOT / 'models' / 'CT-CLIP-Related' / 'CT-CLIP_v2.pt'
MERLIN_DATA_ROOT = Path('/path/to/merlin/dataset')
CT_DIR           = MERLIN_DATA_ROOT / 'merlin_data'
LABEL_CSV        = MERLIN_DATA_ROOT / 'zero_shot_findings_disease_cls.csv'
SPLITS_DIR       = ROOT / 'train_ct_clip' / 'splits' / 'Merlin'
CACHE_DIR        = Path(__file__).resolve().parent / 'cache'
OUT_DIR          = Path(__file__).resolve().parent / 'results' / 'ct_clip_merlin'


FINDING_PROMPTS = {
    "submucosal_edema": {
        "positive": [
            "submucosal edema", "submucosal edema is present", "there is submucosal edema",
            "bowel wall submucosal edema", "colonic submucosal edema", "small bowel submucosal edema",
            "diffuse submucosal edema", "focal submucosal edema",
        ],
        "negative": [
            "no submucosal edema", "no evidence of submucosal edema", "without submucosal edema",
            "no bowel wall edema", "bowel wall is normal", "no mural edema",
            "no submucosal thickening", "bowel wall without edema",
        ],
    },
    "renal_hypodensities": {
        "positive": [
            "renal hypodensity", "hypodense lesion in the kidney", "renal hypodense lesion",
            "hypodense renal lesion", "renal cortical hypodensity", "renal parenchymal hypodensity",
            "bilateral renal hypodensities", "multiple renal hypodense foci",
        ],
        "negative": [
            "no renal hypodensity", "no hypodense renal lesions", "kidneys without hypodense lesions",
            "kidneys are normal", "no renal lesions", "no renal masses or hypodensities",
            "renal parenchyma is normal", "no focal renal abnormalities",
        ],
    },
    "aortic_valve_calcification": {
        "positive": [
            "aortic valve calcification", "calcification of the aortic valve", "aortic valve is calcified",
            "aortic valve calcifications are present", "mild aortic valve calcification",
            "moderate aortic valve calcification", "severe aortic valve calcification",
            "calcified aortic valve leaflets",
        ],
        "negative": [
            "no aortic valve calcification", "aortic valve without calcification",
            "no calcification of the aortic valve", "aortic valve is normal",
            "no valvular calcification", "aortic valve leaflets are not calcified",
            "no significant aortic valve calcification",
        ],
    },
    "coronary_calcification": {
        "positive": [
            "coronary artery calcification", "coronary calcification", "calcification of the coronary arteries",
            "coronary artery calcifications are present", "mild coronary calcification",
            "moderate coronary calcification", "severe coronary calcification",
            "heavy coronary artery calcification", "calcified coronary arteries",
        ],
        "negative": [
            "no coronary calcification", "no coronary artery calcification",
            "coronary arteries without calcification", "coronary arteries are not calcified",
            "no coronary artery disease by calcium", "coronary arteries appear normal",
            "no significant coronary calcification",
        ],
    },
    "thrombosis": {
        "positive": [
            "thrombosis", "there is thrombosis", "thrombus is present",
            "deep vein thrombosis", "portal vein thrombosis", "mesenteric vein thrombosis",
            "inferior vena cava thrombosis", "filling defect consistent with thrombus",
            "acute thrombosis", "chronic thrombosis",
        ],
        "negative": [
            "no thrombosis", "no venous thrombosis", "no evidence of thrombosis",
            "no filling defect", "vessels are patent", "no thrombus identified",
            "no deep vein thrombosis", "no portal vein thrombosis",
        ],
    },
    "metastatic_disease": {
        "positive": [
            "metastatic disease", "metastasis", "metastatic lesion",
            "hepatic metastases", "pulmonary metastases", "osseous metastases",
            "metastatic foci", "findings consistent with metastatic disease",
            "multiple metastatic lesions", "bony metastases",
        ],
        "negative": [
            "no metastatic disease", "no metastasis", "no evidence of metastatic disease",
            "no metastatic lesions identified", "no hepatic metastases",
            "no osseous metastatic lesions", "no distant metastases",
            "no findings to suggest metastatic disease",
        ],
    },
    "pancreatic_atrophy": {
        "positive": [
            "pancreatic atrophy", "atrophy of the pancreas", "the pancreas is atrophic",
            "diffuse pancreatic atrophy", "focal pancreatic atrophy",
            "pancreatic parenchymal atrophy", "atrophic pancreas",
            "volume loss of the pancreas",
        ],
        "negative": [
            "no pancreatic atrophy", "pancreas without atrophy", "no evidence of pancreatic atrophy",
            "pancreas is normal in size", "pancreas appears normal",
            "no pancreatic volume loss", "normal pancreatic parenchyma",
        ],
    },
    "renal_cyst": {
        "positive": [
            "renal cyst", "renal cyst is present", "cyst in the kidney",
            "simple renal cyst", "bilateral renal cysts", "multiple renal cysts",
            "cortical renal cyst", "bosniak 1 renal cyst", "small renal cyst",
            "renal cortical cyst",
        ],
        "negative": [
            "no renal cyst", "no renal cysts", "kidneys without cysts",
            "no cystic renal lesions", "kidneys are normal", "no renal masses or cysts",
            "no focal renal cystic lesions",
        ],
    },
    "osteopenia": {
        "positive": [
            "osteopenia", "osteopenic bone", "reduced bone density consistent with osteopenia",
            "osteopenic bony structures", "diffuse osteopenia", "mild osteopenia",
            "moderate osteopenia", "decreased bone density", "demineralization of the bone",
        ],
        "negative": [
            "no osteopenia", "normal bone density", "no evidence of osteopenia",
            "bone density is normal", "no demineralization", "bony structures are normal",
            "no decreased bone mineralization",
        ],
    },
    "surgically_absent_gallbladder": {
        "positive": [
            "surgically absent gallbladder", "cholecystectomy", "gallbladder is surgically absent",
            "prior cholecystectomy", "status post cholecystectomy", "gallbladder has been removed",
            "no gallbladder consistent with prior cholecystectomy",
            "surgical clips in the gallbladder fossa",
        ],
        "negative": [
            "gallbladder is present", "gallbladder is normal", "no prior cholecystectomy",
            "gallbladder is intact", "gallbladder is visualized", "gallbladder is identified",
            "no evidence of prior cholecystectomy",
        ],
    },
    "atelectasis": {
        "positive": [
            "atelectasis", "atelectasis is present", "there is atelectasis",
            "bibasilar atelectasis", "basilar atelectasis", "dependent atelectasis",
            "subsegmental atelectasis", "plate-like atelectasis", "discoid atelectasis",
            "lobar atelectasis", "bilateral atelectasis",
        ],
        "negative": [
            "no atelectasis", "no evidence of atelectasis", "lungs without atelectasis",
            "lungs are clear", "no basilar atelectasis", "no subsegmental atelectasis",
            "no airspace opacities or atelectasis",
        ],
    },
    "abdominal_aortic_aneurysm": {
        "positive": [
            "abdominal aortic aneurysm", "aortic aneurysm", "there is an abdominal aortic aneurysm",
            "infrarenal aortic aneurysm", "suprarenal aortic aneurysm",
            "fusiform abdominal aortic aneurysm", "saccular aortic aneurysm",
            "aortic aneurysm measuring", "dilated abdominal aorta consistent with aneurysm",
        ],
        "negative": [
            "no abdominal aortic aneurysm", "aorta without aneurysm",
            "no evidence of abdominal aortic aneurysm", "aorta is normal in caliber",
            "no aortic aneurysm", "aorta is not aneurysmal",
            "no aortic dilatation",
        ],
    },
    "anasarca": {
        "positive": [
            "anasarca", "anasarca is present", "diffuse subcutaneous edema consistent with anasarca",
            "diffuse anasarca", "severe anasarca", "generalized anasarca",
            "diffuse soft tissue edema consistent with anasarca",
        ],
        "negative": [
            "no anasarca", "no diffuse edema", "no evidence of anasarca",
            "no soft tissue edema", "no subcutaneous edema", "soft tissues are normal",
            "no diffuse soft tissue swelling",
        ],
    },
    "hiatal_hernia": {
        "positive": [
            "hiatal hernia", "hiatus hernia", "there is a hiatal hernia",
            "small hiatal hernia", "moderate hiatal hernia", "large hiatal hernia",
            "sliding hiatal hernia", "paraesophageal hernia",
            "gastric fundus herniating through the hiatus",
        ],
        "negative": [
            "no hiatal hernia", "no hiatus hernia", "no evidence of hiatal hernia",
            "no hernia through the esophageal hiatus", "hiatus is normal",
            "no paraesophageal hernia", "no herniation through the diaphragmatic hiatus",
        ],
    },
    "lymphadenopathy": {
        "positive": [
            "lymphadenopathy", "enlarged lymph nodes", "there is lymphadenopathy",
            "retroperitoneal lymphadenopathy", "mesenteric lymphadenopathy",
            "pelvic lymphadenopathy", "mediastinal lymphadenopathy",
            "bulky lymphadenopathy", "lymph nodes are enlarged by size criteria",
        ],
        "negative": [
            "no lymphadenopathy", "lymph nodes are normal", "no enlarged lymph nodes",
            "no pathologically enlarged lymph nodes", "lymph nodes are not enlarged",
            "no lymph node enlargement", "no significant lymphadenopathy",
        ],
    },
    "prostatomegaly": {
        "positive": [
            "prostatomegaly", "enlarged prostate", "there is prostatomegaly",
            "prostate is enlarged", "benign prostatic hyperplasia", "prostate gland is enlarged",
            "mild prostatomegaly", "moderate prostatomegaly", "severe prostatomegaly",
        ],
        "negative": [
            "no prostatomegaly", "prostate is normal in size", "no enlarged prostate",
            "prostate gland is normal", "prostate is not enlarged",
            "prostate gland is within normal limits", "no prostate enlargement",
        ],
    },
    "biliary_ductal_dilation": {
        "positive": [
            "biliary ductal dilation", "dilated bile duct", "biliary ductal dilatation is present",
            "intrahepatic biliary ductal dilation", "extrahepatic biliary ductal dilation",
            "common bile duct dilation", "dilated common bile duct",
            "mild biliary ductal dilation", "moderate biliary ductal dilation",
        ],
        "negative": [
            "no biliary ductal dilation", "bile ducts are not dilated", "no biliary dilatation",
            "no intrahepatic biliary dilatation", "biliary ducts are normal",
            "common bile duct is normal in caliber", "no biliary ductal dilatation",
        ],
    },
    "cardiomegaly": {
        "positive": [
            "cardiomegaly", "enlarged heart", "there is cardiomegaly",
            "cardiac silhouette is enlarged", "mild cardiomegaly", "moderate cardiomegaly",
            "severe cardiomegaly", "globular cardiac enlargement",
        ],
        "negative": [
            "no cardiomegaly", "heart is normal in size", "no cardiac enlargement",
            "cardiac silhouette is normal", "heart size is normal",
            "no significant cardiomegaly", "heart is not enlarged",
        ],
    },
    "splenomegaly": {
        "positive": [
            "splenomegaly", "enlarged spleen", "there is splenomegaly",
            "spleen is enlarged", "mild splenomegaly", "moderate splenomegaly",
            "marked splenomegaly", "massive splenomegaly",
        ],
        "negative": [
            "no splenomegaly", "spleen is normal in size", "no splenic enlargement",
            "spleen is normal", "spleen is not enlarged",
            "spleen is within normal limits", "no significant splenomegaly",
        ],
    },
    "hepatomegaly": {
        "positive": [
            "hepatomegaly", "enlarged liver", "there is hepatomegaly",
            "liver is enlarged", "mild hepatomegaly", "moderate hepatomegaly",
            "marked hepatomegaly", "hepatic enlargement",
        ],
        "negative": [
            "no hepatomegaly", "liver is normal in size", "no hepatic enlargement",
            "liver is normal", "liver is not enlarged",
            "liver is within normal limits", "no significant hepatomegaly",
        ],
    },
    "atherosclerosis": {
        "positive": [
            "atherosclerosis", "atherosclerotic changes", "atherosclerosis is present",
            "aortic atherosclerosis", "vascular atherosclerosis", "mild atherosclerosis",
            "moderate atherosclerosis", "severe atherosclerosis",
            "calcified atherosclerotic plaque", "atherosclerotic calcifications",
        ],
        "negative": [
            "no atherosclerosis", "no atherosclerotic changes", "no evidence of atherosclerosis",
            "vasculature is normal", "no vascular calcifications", "no atherosclerotic disease",
            "no atherosclerotic calcifications",
        ],
    },
    "ascites": {
        "positive": [
            "ascites", "free fluid in the abdomen", "ascites is present",
            "small volume ascites", "moderate ascites", "large volume ascites",
            "trace ascites", "perihepatic free fluid", "pelvic free fluid consistent with ascites",
        ],
        "negative": [
            "no ascites", "no free fluid in the abdomen", "no evidence of ascites",
            "no peritoneal free fluid", "no free fluid", "peritoneal cavity is clear",
            "no abdominal free fluid",
        ],
    },
    "pleural_effusion": {
        "positive": [
            "pleural effusion", "pleural effusion is present", "there is a pleural effusion",
            "small pleural effusion", "moderate pleural effusion", "large pleural effusion",
            "bilateral pleural effusions", "right pleural effusion", "left pleural effusion",
            "trace pleural effusion",
        ],
        "negative": [
            "no pleural effusion", "no pleural effusions", "pleural spaces are clear",
            "no pleural fluid", "pleural spaces are clean", "lungs without pleural effusion",
            "no significant pleural effusion",
        ],
    },
    "hepatic_steatosis": {
        "positive": [
            "hepatic steatosis", "fatty liver", "hepatic steatosis is present",
            "mild hepatic steatosis", "moderate hepatic steatosis", "severe hepatic steatosis",
            "diffuse hepatic steatosis", "fatty infiltration of the liver",
        ],
        "negative": [
            "no hepatic steatosis", "no fatty liver", "no evidence of hepatic steatosis",
            "liver attenuation is normal", "no hepatic fat infiltration",
            "liver is normal in attenuation", "no fatty liver disease",
        ],
    },
    "appendicitis": {
        "positive": [
            "appendicitis", "there is appendicitis", "acute appendicitis",
            "findings consistent with appendicitis", "perforated appendicitis",
            "gangrenous appendicitis", "uncomplicated appendicitis",
        ],
        "negative": [
            "no appendicitis", "no evidence of appendicitis", "appendix is normal",
            "normal appendix", "appendix is visualized and is normal",
            "no acute appendicitis", "appendix is not inflamed",
        ],
    },
    "gallstones": {
        "positive": [
            "gallstones", "cholelithiasis", "gallstones are present",
            "multiple gallstones", "single gallstone", "calcified gallstones",
            "cholelithiasis with multiple stones", "gallbladder containing stones",
        ],
        "negative": [
            "no gallstones", "no cholelithiasis", "gallbladder without stones",
            "no gallbladder stones", "gallbladder is stone free",
            "no evidence of cholelithiasis", "no calculi within the gallbladder",
        ],
    },
    "hydronephrosis": {
        "positive": [
            "hydronephrosis", "there is hydronephrosis", "hydronephrosis is present",
            "mild hydronephrosis", "moderate hydronephrosis", "severe hydronephrosis",
            "bilateral hydronephrosis", "right hydronephrosis", "left hydronephrosis",
        ],
        "negative": [
            "no hydronephrosis", "no evidence of hydronephrosis", "kidneys without hydronephrosis",
            "no renal pelvis dilation", "no obstruction or hydronephrosis",
            "kidneys are normal without hydronephrosis", "no hydroureteronephrosis",
        ],
    },
    "bowel_obstruction": {
        "positive": [
            "bowel obstruction", "there is bowel obstruction", "bowel obstruction is present",
            "small bowel obstruction", "large bowel obstruction", "partial bowel obstruction",
            "complete bowel obstruction", "dilated bowel loops consistent with obstruction",
        ],
        "negative": [
            "no bowel obstruction", "no evidence of bowel obstruction", "no obstruction",
            "no small bowel obstruction", "bowel is not obstructed",
            "no evidence of bowel dilation or obstruction", "normal bowel gas pattern",
        ],
    },
    "free_air": {
        "positive": [
            "free air", "pneumoperitoneum", "free air is present",
            "intraperitoneal free air", "free intraperitoneal air",
            "subdiaphragmatic free air", "extraluminal free air",
        ],
        "negative": [
            "no free air", "no pneumoperitoneum", "no free air in the abdomen",
            "no intraperitoneal free air", "no extraluminal gas",
            "no evidence of pneumoperitoneum", "no free intraperitoneal gas",
        ],
    },
    "fracture": {
        "positive": [
            "fracture", "there is a fracture", "fracture is present",
            "rib fracture", "vertebral fracture", "compression fracture",
            "acute fracture", "chronic fracture", "displaced fracture",
            "nondisplaced fracture",
        ],
        "negative": [
            "no fracture", "no fractures", "no evidence of fracture",
            "no acute fracture", "bony structures are intact",
            "no osseous fracture", "no acute osseous abnormality",
        ],
    },
}

FINDINGS = list(FINDING_PROMPTS.keys())

# Merlin-side names for the 7 findings that also appear in CT-RATE
MERLIN_CT_RATE_OVERLAP = [
    'atelectasis', 'cardiomegaly', 'hiatal_hernia', 'lymphadenopathy',
    'pleural_effusion', 'atherosclerosis', 'coronary_calcification',
]


TARGET_SHAPE   = (480, 480, 240)
TARGET_SPACING = (1.5, 0.75, 0.75)


def load_ct_volume(path: Path) -> torch.Tensor:
    """Load, preprocess, and return (1, D, H, W) float32 tensor."""
    img   = nib.load(str(path))
    data  = img.get_fdata().astype(np.float32)
    zooms = img.header.get_zooms()
    xy_sp = float(zooms[0])
    z_sp  = float(zooms[2])

    data  = np.clip(data, -1000, 1000) / 1000.0
    data  = data.transpose(2, 0, 1)   # (D, H, W)

    t     = torch.from_numpy(data).unsqueeze(0).unsqueeze(0).float()  # (1,1,D,H,W)
    new_d = max(1, int(round(t.shape[2] * z_sp  / TARGET_SPACING[0])))
    new_h = max(1, int(round(t.shape[3] * xy_sp / TARGET_SPACING[1])))
    new_w = max(1, int(round(t.shape[4] * xy_sp / TARGET_SPACING[2])))
    t     = F.interpolate(t, size=(new_d, new_h, new_w), mode='trilinear', align_corners=False)
    t     = t.squeeze(0).squeeze(0).permute(1, 2, 0).numpy()  # (H, W, D)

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

    return out.permute(2, 0, 1).unsqueeze(0)  # (1, D, H, W)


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
            embs = clip.encode_text(toks)
            return F.normalize(embs.mean(0), dim=0)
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

    # ── val split + labels ────────────────────────────────────────────────────
    val_stems = set((SPLITS_DIR / 'test.txt').read_text().strip().splitlines())

    label_df = pd.read_csv(LABEL_CSV)
    label_df = label_df.rename(columns={'study id': 'stem'})
    label_df['stem'] = label_df['stem'].astype(str)
    label_df['path'] = label_df['stem'].apply(lambda s: CT_DIR / f'{s}.nii.gz')
    label_df = label_df[
        label_df['stem'].isin(val_stems) &
        label_df['path'].apply(lambda p: p.exists())
    ].reset_index(drop=True)
    stems = label_df['stem'].tolist()
    paths = label_df['path'].tolist()
    print(f'Merlin validation volumes: {len(stems)}')

    # ── image embeddings (cached) ─────────────────────────────────────────────
    cache_key  = hashlib.md5('_'.join(sorted(stems)).encode()).hexdigest()[:12]
    cache_path = CACHE_DIR / f'img_embs_ct_clip_merlin_{cache_key}.pt'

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
                embs = clip.encode_image(vols.to(device))   # (B, 512) L2-normed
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

    pos_sim    = img_embs @ pos_mat.to(device).T   # (N, 30)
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

    # ── all 30 findings ───────────────────────────────────────────────────────
    print('\n--- Results (all 30 findings) ---')
    rows_all, macro_all = compute_metrics(label_df, FINDINGS, preds_arr, scores_arr, no_balance=args.no_balance)
    print(f'\nMacro-avg (all 30) F1: {macro_all["f1"]:.4f}  AUROC: {macro_all["auroc"]:.4f}')

    bal_tag = 'unbalanced' if args.no_balance else 'balanced'
    csv_all = OUT_DIR / f'eval_zero_shot_ct_clip_merlin_{bal_tag}.csv'
    pd.DataFrame(rows_all).to_csv(csv_all, index=False)
    print(f'Results (all 30) saved to {csv_all}')

    if args.n_boot > 0:
        from bootstrap_utils import bootstrap_macro_auroc, format_boot_rows
        labels_mat_all = np.column_stack([
            label_df[f].values if f in label_df.columns else np.full(len(stems), -1)
            for f in FINDINGS
        ])
        pf_all, mb_all = bootstrap_macro_auroc(scores_arr, labels_mat_all, n_boot=args.n_boot)
        if len(mb_all) > 0:
            ci = np.percentile(mb_all, [2.5, 97.5])
            print(f'Bootstrap macro-avg AUROC all-30 (n={args.n_boot}): '
                  f'{mb_all.mean():.4f} ± {mb_all.std():.4f}  95% CI [{ci[0]:.4f}, {ci[1]:.4f}]')
        boot_dir = OUT_DIR / f'bootstrap_{args.n_boot}'
        boot_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(format_boot_rows(FINDINGS, pf_all, mb_all)).to_csv(
            boot_dir / f'bootstrap_auroc_{bal_tag}.csv', index=False)
        print(f'Bootstrap (all 30) saved to {boot_dir / f"bootstrap_auroc_{bal_tag}.csv"}')

    # ── CT-RATE overlap (7 findings) ──────────────────────────────────────────
    overlap_idx    = [FINDINGS.index(f) for f in MERLIN_CT_RATE_OVERLAP if f in FINDINGS]
    overlap_preds  = preds_arr[:, overlap_idx]
    overlap_scores = scores_arr[:, overlap_idx]

    print(f'\n--- Results (CT-RATE overlap, {len(MERLIN_CT_RATE_OVERLAP)} findings) ---')
    rows_ov, macro_ov = compute_metrics(
        label_df, MERLIN_CT_RATE_OVERLAP, overlap_preds, overlap_scores, no_balance=args.no_balance)
    print(f'\nMacro-avg (overlap) F1: {macro_ov["f1"]:.4f}  AUROC: {macro_ov["auroc"]:.4f}')

    csv_ov = OUT_DIR / f'eval_zero_shot_ct_clip_merlin_ct_rate_overlap_{bal_tag}.csv'
    pd.DataFrame(rows_ov).to_csv(csv_ov, index=False)
    print(f'Results (overlap) saved to {csv_ov}')

    if args.n_boot > 0:
        from bootstrap_utils import bootstrap_macro_auroc, format_boot_rows
        labels_mat_ov = np.column_stack([
            label_df[f].values if f in label_df.columns else np.full(len(stems), -1)
            for f in MERLIN_CT_RATE_OVERLAP
        ])
        pf_ov, mb_ov = bootstrap_macro_auroc(overlap_scores, labels_mat_ov, n_boot=args.n_boot)
        if len(mb_ov) > 0:
            ci = np.percentile(mb_ov, [2.5, 97.5])
            print(f'Bootstrap macro-avg AUROC overlap (n={args.n_boot}): '
                  f'{mb_ov.mean():.4f} ± {mb_ov.std():.4f}  95% CI [{ci[0]:.4f}, {ci[1]:.4f}]')
        boot_dir = OUT_DIR / f'bootstrap_{args.n_boot}'
        boot_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(format_boot_rows(MERLIN_CT_RATE_OVERLAP, pf_ov, mb_ov)).to_csv(
            boot_dir / f'bootstrap_auroc_ct_rate_overlap_{bal_tag}.csv', index=False)
        print(f'Bootstrap (overlap) saved to {boot_dir / f"bootstrap_auroc_ct_rate_overlap_{bal_tag}.csv"}')


if __name__ == '__main__':
    main()
