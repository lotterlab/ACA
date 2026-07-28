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

CTCLIP_CKPT     = ROOT / 'models' / 'CT-CLIP-Related' / 'CT-CLIP_v2.pt'
MERLIN_DATA_ROOT   = Path('/path/to/merlin/dataset')
LABEL_CSV          = MERLIN_DATA_ROOT / 'zero_shot_findings_disease_cls.csv'
MERLIN_PACKED_DIR  = MERLIN_DATA_ROOT / 'merlin_ctclip_packed'
MERLIN_FMAP_DIR    = MERLIN_DATA_ROOT / 'merlin_ctclip_fmaps'
MERLIN_SPLITS_DIR  = ROOT / 'train_ct_clip' / 'splits' / 'Merlin'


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
            "anasarca with diffuse soft tissue swelling",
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
            "prostate gland enlargement",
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
            "spleen is enlarged measuring",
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
            "liver is enlarged in craniocaudal dimension",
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
            "abdominal ascites",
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
            "hepatic fat deposition",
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
            "inflamed appendix consistent with appendicitis",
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
            "shadowing gallstones", "cholelithiasis with multiple stones",
            "gallbladder containing stones",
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
            "pelvicalyceal dilation consistent with hydronephrosis",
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
            "air-fluid levels consistent with bowel obstruction",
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
            "pneumoperitoneum is present",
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
    return torch.stack(pos_list), torch.stack(neg_list)             # (30, proj_out_dim)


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
    parser.add_argument('--gpu',         type=int, default=0)
    parser.add_argument('--batch_size',  type=int, default=64)
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--out_dir',     default=None,
                        help='Override output directory (default: config output_dir/zero_shot_merlin)')
    parser.add_argument('--no_balance',  action='store_true',
                        help='Evaluate on all samples without balancing pos/neg')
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

    # ── data paths — always Merlin eval set ──────────────────────────────────
    splits_dir = MERLIN_SPLITS_DIR
    if model_type == 'spatial_transformer':
        fmap_dir      = MERLIN_FMAP_DIR
        fmap_filename = cfg.get('fmap_filename', 'full_fmap_12.npy')
    else:
        packed_dir = MERLIN_PACKED_DIR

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

    # ── val split ─────────────────────────────────────────────────────────────
    val_stems = (splits_dir / 'test.txt').read_text().strip().splitlines()
    val_stems = [s.strip() for s in val_stems if s.strip()]

    # ── labels ────────────────────────────────────────────────────────────────
    label_df = pd.read_csv(LABEL_CSV)
    label_df = label_df.rename(columns={'study id': 'stem'})
    label_df['stem'] = label_df['stem'].astype(str)

    val_set  = set(val_stems)
    if model_type == 'spatial_transformer':
        available = {p.parent.name for p in fmap_dir.glob(f'*/{fmap_filename}')
                     if p.stat().st_size >= 3_000_000}
    else:
        available = {p.stem for p in packed_dir.glob('*.pt')}

    label_df = label_df[
        label_df['stem'].isin(val_set) & label_df['stem'].isin(available)
    ].reset_index(drop=True)
    stems = label_df['stem'].tolist()
    print(f'Evaluating on {len(stems)} Merlin validation scans')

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
    print(f'\nMacro-avg (all 30) F1:    {macro["f1"]:.4f}')
    print(f'Macro-avg (all 30) AUROC: {macro["auroc"]:.4f}')
    print(f'Macro-avg (all 30) Prec:  {macro["precision"]:.4f}  '
          f'Sens: {macro["sensitivity"]:.4f}  '
          f'Spec: {macro["specificity"]:.4f}  '
          f'Acc: {macro["accuracy"]:.4f}')

    # ── CT-RATE overlap macro-avg (7 findings) ────────────────────────────────
    overlap_rows = [r for r in rows if r['finding'] in MERLIN_CT_RATE_OVERLAP]
    overlap_macro = {
        m: float(np.nanmean([r[m] for r in overlap_rows if isinstance(r[m], float)]))
        for m in metric_cols
    }
    print(f'\nMacro-avg (CT-RATE overlap, {len(overlap_rows)} findings) '
          f'F1: {overlap_macro["f1"]:.4f}  AUROC: {overlap_macro["auroc"]:.4f}  '
          f'Prec: {overlap_macro["precision"]:.4f}  Sens: {overlap_macro["sensitivity"]:.4f}  '
          f'Spec: {overlap_macro["specificity"]:.4f}  Acc: {overlap_macro["accuracy"]:.4f}')
    print(f'Model: {model_type}  |  Checkpoint: {args.ckpt}')

    out_dir = Path(args.out_dir) if args.out_dir else Path(cfg['output_dir']) / 'zero_shot_merlin'
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_name = Path(args.ckpt).stem
    rows.append({
        'finding': 'macro_avg', 'f1': macro['f1'], 'auroc': macro['auroc'],
        'precision': macro['precision'], 'sensitivity': macro['sensitivity'],
        'specificity': macro['specificity'], 'accuracy': macro['accuracy'],
        'n_pos': '', 'n_neg_sampled': '',
    })
    bal_tag  = 'unbalanced' if args.no_balance else 'balanced'
    csv_all = out_dir / f'eval_zero_shot_merlin_{ckpt_name}_{bal_tag}.csv'
    pd.DataFrame(rows).to_csv(csv_all, index=False)
    print(f'Results (all 30) saved to {csv_all}')

    overlap_rows.append({
        'finding': 'macro_avg', 'f1': overlap_macro['f1'], 'auroc': overlap_macro['auroc'],
        'precision': overlap_macro['precision'], 'sensitivity': overlap_macro['sensitivity'],
        'specificity': overlap_macro['specificity'], 'accuracy': overlap_macro['accuracy'],
        'n_pos': '', 'n_neg_sampled': '',
    })
    csv_overlap = out_dir / f'eval_zero_shot_merlin_ct_rate_overlap_{ckpt_name}_{bal_tag}.csv'
    pd.DataFrame(overlap_rows).to_csv(csv_overlap, index=False)
    print(f'Results (CT-RATE overlap) saved to {csv_overlap}')

    if args.n_boot > 0:
        from bootstrap_utils import bootstrap_macro_auroc, format_boot_rows
        boot_dir = out_dir / f'bootstrap_{args.n_boot}'
        boot_dir.mkdir(parents=True, exist_ok=True)

        # All 30 findings
        valid_fidx     = [j for j, f in enumerate(FINDINGS) if f in label_df.columns]
        valid_findings = [FINDINGS[j] for j in valid_fidx]
        labels_mat = np.column_stack([label_df[f].values for f in valid_findings])
        scores_mat = scores_arr[:, valid_fidx]
        per_finding, macro_boots = bootstrap_macro_auroc(scores_mat, labels_mat, n_boot=args.n_boot)
        if len(macro_boots) > 0:
            ci = np.percentile(macro_boots, [2.5, 97.5])
            print(f'Bootstrap macro-avg AUROC all-30 (n={args.n_boot}): '
                  f'{macro_boots.mean():.4f} ± {macro_boots.std():.4f}  '
                  f'95% CI [{ci[0]:.4f}, {ci[1]:.4f}]')
        boot_csv = boot_dir / f'bootstrap_auroc_{ckpt_name}_{bal_tag}.csv'
        pd.DataFrame(format_boot_rows(valid_findings, per_finding, macro_boots)).to_csv(boot_csv, index=False)
        print(f'Bootstrap (all 30) saved to {boot_csv}')

        # CT-RATE overlap (7 findings)
        ov_fidx     = [j for j, f in enumerate(FINDINGS)
                       if f in MERLIN_CT_RATE_OVERLAP and f in label_df.columns]
        ov_findings = [FINDINGS[j] for j in ov_fidx]
        if ov_findings:
            ov_labels = np.column_stack([label_df[f].values for f in ov_findings])
            ov_scores = scores_arr[:, ov_fidx]
            ov_pf, ov_mb = bootstrap_macro_auroc(ov_scores, ov_labels, n_boot=args.n_boot)
            if len(ov_mb) > 0:
                ci_ov = np.percentile(ov_mb, [2.5, 97.5])
                print(f'Bootstrap macro-avg AUROC CT-RATE overlap (n={args.n_boot}): '
                      f'{ov_mb.mean():.4f} ± {ov_mb.std():.4f}  '
                      f'95% CI [{ci_ov[0]:.4f}, {ci_ov[1]:.4f}]')
            boot_csv_ov = boot_dir / f'bootstrap_auroc_ct_rate_overlap_{ckpt_name}_{bal_tag}.csv'
            pd.DataFrame(format_boot_rows(ov_findings, ov_pf, ov_mb)).to_csv(boot_csv_ov, index=False)
            print(f'Bootstrap (CT-RATE overlap) saved to {boot_csv_ov}')


if __name__ == '__main__':
    main()
