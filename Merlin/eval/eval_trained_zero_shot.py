import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    f1_score, roc_auc_score, precision_score, recall_score,  # recall_score used for sensitivity
    accuracy_score, confusion_matrix,
)
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from merlin.models.build import TextEncoder
from train_merlin.dataset import ORGAN_NAMES, NAME_TO_SLOT, NUM_ORGANS
from train_merlin.models import (MLPModel, ACAModel, FVLMModel,
                                   SpatialTransformerModel, VISDBoostModel)

DATA_ROOT   = '/path/to/merlin/dataset'
PACKED_ROOT = os.path.join(DATA_ROOT, 'merlin_packed_with_token')
CKPT_PATH = Path(__file__).resolve().parents[1] / 'merlin' / 'models' / 'checkpoints' / \
            'i3_resnet_clinical_longformer_best_clip_04-02-2024_23-21-36_epoch_99.pt'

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

FINDING_ORGANS = {
    'submucosal_edema':              ['small_bowel', 'colon'],
    'renal_hypodensities':           ['kidney'],
    'aortic_valve_calcification':    ['heart', 'aorta'],
    'coronary_calcification':        ['heart'],
    'thrombosis':                    ['portal_vein_and_splenic_vein', 'vena_cava', 'iliac_vena'],
    'metastatic_disease':            ['liver', 'lung', 'rib', 'lumbar_vertebrae', 'thoracic_vertebrae'],
    'pancreatic_atrophy':            ['pancreas'],
    'renal_cyst':                    ['kidney'],
    'osteopenia':                    ['lumbar_vertebrae', 'thoracic_vertebrae', 'rib'],
    'surgically_absent_gallbladder': ['gallbladder'],
    'atelectasis':                   ['lung'],
    'abdominal_aortic_aneurysm':     ['aorta'],
    'anasarca':                      None,
    'hiatal_hernia':                 ['stomach', 'esophagus'],
    'lymphadenopathy':               None,
    'prostatomegaly':                ['prostate'],
    'biliary_ductal_dilation':       ['liver', 'gallbladder'],
    'cardiomegaly':                  ['heart'],
    'splenomegaly':                  ['spleen'],
    'hepatomegaly':                  ['liver'],
    'atherosclerosis':               ['aorta', 'iliac_artery'],
    'ascites':                       ['liver', 'spleen'],
    'pleural_effusion':              ['lung'],
    'hepatic_steatosis':             ['liver'],
    'appendicitis':                  ['colon'],
    'gallstones':                    ['gallbladder'],
    'hydronephrosis':                ['kidney'],
    'bowel_obstruction':             ['small_bowel', 'colon'],
    'free_air':                      None,
    'fracture':                      ['rib', 'lumbar_vertebrae', 'thoracic_vertebrae'],
}

def build_text_encoder(device: str) -> TextEncoder:
    sd = torch.load(CKPT_PATH, map_location='cpu')
    text_state = {k.replace('encode_text.', ''): v
                  for k, v in sd.items() if k.startswith('encode_text.')}
    enc = TextEncoder()
    enc.load_state_dict(text_state, strict=True)
    enc.eval().to(device)
    return enc


def load_model(checkpoint: str, model_type: str, device: str, config: str | None = None) -> torch.nn.Module:
    import yaml
    ckpt  = torch.load(checkpoint, map_location='cpu')
    state = ckpt['model'] if 'model' in ckpt else ckpt

    cfg = {}
    if config and Path(config).exists():
        with open(config) as f:
            cfg = yaml.safe_load(f)
    else:
        # Resolve config alongside checkpoint or in train_merlin/configs/
        ckpt_dir = Path(checkpoint).parent
        configs_dir = Path(__file__).resolve().parents[1] / 'train_merlin' / 'configs'
        candidates = (
            list(ckpt_dir.parent.glob('*.yaml')) +
            list(configs_dir.glob(f'config_{model_type}*.yaml'))
        )
        for c in candidates:
            with open(c) as f:
                loaded = yaml.safe_load(f)
            if _cfg_matches(loaded, model_type):
                cfg = loaded
                break

    if model_type == 'mlp':
        model = MLPModel(
            vis_in_dim      = cfg.get('vis_in_dim',      2048),
            text_in_dim     = cfg.get('text_dim',          512),
            proj_hidden_dim = cfg.get('proj_hidden_dim',   512),
            proj_out_dim    = cfg.get('proj_out_dim',      256),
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
            ms_input_dim = cfg.get('ms_input_dim',   3840),
            vision_width = cfg.get('vision_width',   1024),
            embed_dim    = cfg.get('proj_out_dim',    256),
            text_dim     = cfg.get('text_dim',        512),
            num_heads    = cfg.get('fvlm_num_heads',    4),
            attn_dropout = cfg.get('fvlm_attn_dropout', 0.1),
        )
    elif model_type == 'spatial_transformer':
        model = SpatialTransformerModel(
            num_tokens      = cfg.get('num_tokens',        49),
            token_in_dim    = cfg.get('token_in_dim',    2048),
            text_dim        = cfg.get('text_dim',         512),
            hidden_dim      = cfg.get('hidden_dim',      1024),
            num_layers      = cfg.get('num_layers',          4),
            num_heads       = cfg.get('num_heads',           8),
            dropout         = cfg.get('dropout',          0.1),
            proj_hidden_dim = cfg.get('proj_hidden_dim',  512),
            proj_out_dim    = cfg.get('proj_out_dim',     256),
            use_mean_pool   = cfg.get('use_mean_pool',   False),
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
        model.eval().to(device)
        return model
    else:
        raise ValueError(f"Unknown model_type: {model_type!r}")

    model_keys = set(model.state_dict().keys())
    unexpected = set(state.keys()) - model_keys
    if unexpected:
        print(f'  [load_model] ignoring unexpected checkpoint keys: {unexpected}')
        state = {k: v for k, v in state.items() if k in model_keys}
    model.load_state_dict(state, strict=True)
    model.eval().to(device)
    return model


def _cfg_matches(cfg: dict, model_type: str) -> bool:
    """Check if a yaml config corresponds to the requested model_type string."""
    return cfg.get('model_type', '') == model_type


def _proj_out_dim(model) -> int:
    """Infer the contrastive embedding dimension from the model."""
    if hasattr(model, 'visual_proj'):
        return model.visual_proj.net[-1].out_features
    if hasattr(model, 'vision_projs'):
        return model.vision_projs[0].out_features
    return 256



@torch.no_grad()
def _load_packed(scan_path: Path):
    """Load packed .pt scan file. Returns dict or None if file is missing or corrupt."""
    if not scan_path.exists():
        return None
    try:
        return torch.load(scan_path, map_location='cpu', weights_only=False)
    except (EOFError, RuntimeError, Exception) as e:
        print(f'  [skip] corrupt packed file: {scan_path.name} ({e})')
        return None


@torch.no_grad()
def encode_scan_mlp(scan_dir: Path, model, device: str) -> torch.Tensor | None:
    data = _load_packed(scan_dir)
    if data is None:
        return None
    embeddings = data['embeddings']   # (44, 2048)
    present    = data['present']      # (44,) bool
    organ_feats = []
    for name in ORGAN_NAMES:
        slot = NAME_TO_SLOT[name]
        if not present[slot]:
            continue
        emb = embeddings[slot].to(device)
        organ_feats.append(model.visual_proj(emb.unsqueeze(0)).squeeze(0))
    if not organ_feats:
        return None
    return F.normalize(torch.stack(organ_feats).mean(0), dim=0)


@torch.no_grad()
def encode_scan_transformer(scan_dir: Path, model, device: str) -> torch.Tensor | None:
    data = _load_packed(scan_dir)
    if data is None:
        return None
    embeddings = data['embeddings']
    pos_mat    = data['positions']
    present    = data['present']
    organ_embs, positions, slots = [], [], []
    for name in ORGAN_NAMES:
        slot = NAME_TO_SLOT[name]
        if not present[slot]:
            continue
        organ_embs.append(embeddings[slot])
        positions.append(pos_mat[slot])
        slots.append(slot)
    if not organ_embs:
        return None
    embs_t  = torch.stack(organ_embs).to(device)
    pos_t   = torch.stack(positions).to(device)
    slots_t = torch.tensor(slots, dtype=torch.long, device=device)
    post = model.transformer.forward_batch([embs_t], [pos_t], [slots_t])
    projected = model.visual_proj(post[0])
    return F.normalize(projected.mean(0), dim=0)


@torch.no_grad()
def encode_scan_fvlm(scan_dir: Path, model, device: str) -> torch.Tensor | None:
    """FVLMModel: query cross-attn over ms_tokens per organ."""
    data = _load_packed(scan_dir)
    if data is None:
        return None
    ms_tokens = data['ms_tokens']   # dict {slot: (N, 3840)}
    organ_feats = []
    for name in ORGAN_NAMES:
        slot = NAME_TO_SLOT[name]
        if slot not in ms_tokens:
            continue
        tokens = ms_tokens[slot].to(device)
        feat = model.encode_organ(tokens, slot)
        organ_feats.append(feat)
    if not organ_feats:
        return None
    return F.normalize(torch.stack(organ_feats).mean(0), dim=0)


@torch.no_grad()
def encode_scan_spatial(scan_dir: Path, model, device: str) -> torch.Tensor | None:
    """SpatialTransformerModel: mean-pool feature map depth, run transformer, return CLS."""
    fmap_filename = getattr(model, '_fmap_filename', 'layer4_fmap.npy')
    fmap_path = Path(DATA_ROOT) / 'merlin_embeddings_native_res' / scan_dir.stem / fmap_filename
    if not fmap_path.exists():
        return None
    fmap = np.load(fmap_path)                         # (C, D, H, W)
    t    = torch.from_numpy(fmap).mean(dim=1)         # (C, H, W)
    c, h, w = t.shape
    tokens = t.permute(1, 2, 0).reshape(1, h * w, c).to(device)
    return model.encode_scan(tokens).squeeze(0)                   # (proj_out_dim,)



_BATCHED_TYPES = {'aca_wo_scan', 'aca', 'aca_wo_anatomy'}


class ScanEmbeddingDataset(Dataset):
    """Loads pre-extracted organ embeddings + positions for a list of scan IDs."""

    def __init__(self, scan_dirs: list[Path]):
        self.scan_dirs = scan_dirs

    def __len__(self):
        return len(self.scan_dirs)

    def __getitem__(self, idx):
        scan_path = self.scan_dirs[idx]
        data = _load_packed(scan_path)
        if data is None:
            return {'sid': scan_path.stem, 'embs': None, 'positions': None, 'slots': None}
        embeddings = data['embeddings']   # (44, 2048)
        pos_mat    = data['positions']    # (44, 44)
        present    = data['present']      # (44,) bool
        organ_embs, positions, slots = [], [], []
        for name in ORGAN_NAMES:
            slot = NAME_TO_SLOT[name]
            if not present[slot]:
                continue
            organ_embs.append(embeddings[slot])
            positions.append(pos_mat[slot])
            slots.append(slot)
        return {
            'sid':       scan_path.stem,
            'embs':      torch.stack(organ_embs) if organ_embs else None,
            'positions': torch.stack(positions)  if positions  else None,
            'slots':     torch.tensor(slots, dtype=torch.long) if slots else None,
        }


def _collate_scan_embs(batch):
    return batch   # keep as list — variable organ counts per scan


@torch.no_grad()
def encode_dataset_transformer(scan_dirs, model, device, batch_size=64, num_workers=8):
    """Batched encoding for transformer_ca-family models using pre-extracted embeddings."""
    dataset = ScanEmbeddingDataset(scan_dirs)
    loader  = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                         num_workers=num_workers, collate_fn=_collate_scan_embs)
    results = {}
    for batch in tqdm(loader, desc='Encoding scans', unit='batch'):
        valid   = [s for s in batch if s['embs'] is not None]
        invalid = [s for s in batch if s['embs'] is None]
        for s in invalid:
            results[s['sid']] = None

        if not valid:
            continue

        embs_list  = [s['embs'].to(device)     for s in valid]
        pos_list   = [s['positions'].to(device) for s in valid]
        slots_list = [s['slots'].to(device)     for s in valid]

        post = model.transformer.forward_batch(embs_list, pos_list, slots_list)
        for i, s in enumerate(valid):
            emb = F.normalize(model.visual_proj(post[i]).mean(0), dim=0)
            results[s['sid']] = emb.cpu()

    return results


@torch.no_grad()
def encode_dataset_transformer_organ_dict(scan_dirs, model, device, batch_size=64, num_workers=8):
    """Returns {scan_id: {organ_name: (out_dim,) tensor}} — projected but not yet pooled."""
    dataset = ScanEmbeddingDataset(scan_dirs)
    loader  = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                         num_workers=num_workers, collate_fn=_collate_scan_embs)
    results = {}
    for batch in tqdm(loader, desc='Encoding scans (organ dict)', unit='batch'):
        valid = [s for s in batch if s['embs'] is not None]
        for s in [s for s in batch if s['embs'] is None]:
            results[s['sid']] = {}
        if not valid:
            continue
        embs_list  = [s['embs'].to(device)     for s in valid]
        pos_list   = [s['positions'].to(device) for s in valid]
        slots_list = [s['slots'].to(device)     for s in valid]
        post = model.transformer.forward_batch(embs_list, pos_list, slots_list)
        for i, s in enumerate(valid):
            projected = model.visual_proj(post[i])   # (N_present, out_dim)
            names     = [ORGAN_NAMES[slot.item()] for slot in s['slots']]
            results[s['sid']] = {name: projected[k].cpu() for k, name in enumerate(names)}
    return results


@torch.no_grad()
def compute_scores_organ_guided(organ_dicts, scan_ids, findings, finding_organs,
                                pos_mat, neg_mat, out_dim, device):
    """
    organ_dicts   : {scan_id: {organ_name: (out_dim,) tensor}} — unnormalized projections
    finding_organs: FINDING_ORGANS dict (finding → list[str] or None for systemic fallback)
    Returns preds_arr (n_scans, n_findings) int, scores_arr (n_scans, n_findings) float
    """
    n_scans, n_findings = len(scan_ids), len(findings)
    scores = torch.zeros(n_scans, n_findings)
    for j, finding in enumerate(findings):
        organs = finding_organs.get(finding)   # None → all organs
        embs   = []
        for sid in scan_ids:
            od         = organ_dicts.get(sid, {})
            candidates = [od[o] for o in organs if o in od] if organs else list(od.values())
            emb = F.normalize(torch.stack(candidates).mean(0), dim=0) if candidates \
                  else torch.zeros(out_dim)
            embs.append(emb)
        fe = torch.stack(embs).to(device)   # (n_scans, out_dim)
        scores[:, j] = ((fe * pos_mat[j]).sum(1) - (fe * neg_mat[j]).sum(1)).cpu()
    return (scores > 0).numpy().astype(int), scores.numpy()


_ENCODE_FN = {
    'mlp':               encode_scan_mlp,
    'aca_wo_scan':       encode_scan_transformer,
    'aca':               encode_scan_transformer,
    'aca_wo_anatomy':    encode_scan_transformer,
    'fvlm':              encode_scan_fvlm,
    'visd_boost':        encode_scan_fvlm,
    'spatial_transformer': encode_scan_spatial,
}



@torch.no_grad()
def encode_finding_prompts(model, text_encoder, device: str):
    """Returns pos_mat, neg_mat each (n_findings, proj_out_dim)."""
    proj = model.text_proj
    pos_list, neg_list = [], []
    for finding in FINDINGS:
        p_raw = F.normalize(text_encoder(FINDING_PROMPTS[finding]['positive']), dim=-1).mean(0)
        n_raw = F.normalize(text_encoder(FINDING_PROMPTS[finding]['negative']), dim=-1).mean(0)
        pos_list.append(F.normalize(proj(p_raw.unsqueeze(0)).squeeze(0), dim=0))
        neg_list.append(F.normalize(proj(n_raw.unsqueeze(0)).squeeze(0), dim=0))
    return torch.stack(pos_list), torch.stack(neg_list)



def main(args):
    zs_df = pd.read_csv(os.path.join(DATA_ROOT, 'zero_shot_findings_disease_cls.csv'))
    test_ids = set(Path(os.path.join(
        os.path.dirname(os.path.abspath(__file__)), '..', 'train_merlin', 'splits', 'test.txt'
    )).read_text().splitlines())
    zs_df = zs_df[zs_df['study id'].astype(str).isin(test_ids)].copy().reset_index(drop=True)
    print(f'Test scans with labels: {len(zs_df)}')

    device = f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu'
    print(f'Device: {device}')

    print(f'Loading model ({args.model_type}) from {args.checkpoint} ...')
    model    = load_model(args.checkpoint, args.model_type, device, config=getattr(args, 'config', None))
    out_dim   = _proj_out_dim(model)
    scan_ids  = zs_df['study id'].astype(str).tolist()
    scan_dirs = [Path(PACKED_ROOT) / f'{sid}.pt' for sid in scan_ids]

    print('Loading Merlin TextEncoder and encoding finding prompts...')
    text_encoder = build_text_encoder(device)
    pos_mat, neg_mat = encode_finding_prompts(model, text_encoder, device)
    del text_encoder

    use_organ_guided = (args.organ_pool == 'organ_guided' and args.model_type in _BATCHED_TYPES)
    if use_organ_guided:
        organ_dicts = encode_dataset_transformer_organ_dict(
            scan_dirs, model, device,
            batch_size=args.batch_size, num_workers=args.num_workers,
        )
        preds_arr, scores_arr = compute_scores_organ_guided(
            organ_dicts, scan_ids, FINDINGS, FINDING_ORGANS,
            pos_mat.to(device), neg_mat.to(device), out_dim, device,
        )
    else:
        if args.organ_pool == 'organ_guided':
            print(f'Warning: --organ_pool organ_guided not supported for {args.model_type}, '
                  'falling back to mean pooling.')
        if args.model_type in _BATCHED_TYPES:
            emb_dict = encode_dataset_transformer(
                scan_dirs, model, device,
                batch_size  = args.batch_size,
                num_workers = args.num_workers,
            )
            img_embs_list = [
                emb_dict[sid] if (sid in emb_dict and emb_dict[sid] is not None)
                else torch.zeros(out_dim) for sid in scan_ids
            ]
        else:
            encode_fn = _ENCODE_FN[args.model_type]
            img_embs_list = []
            for scan_dir in tqdm(scan_dirs, desc='Encoding scans'):
                emb = encode_fn(scan_dir, model, device)
                img_embs_list.append(emb.cpu() if emb is not None else torch.zeros(out_dim))
        img_embs   = torch.stack(img_embs_list).to(device)
        pos_sim    = img_embs @ pos_mat.to(device).T
        neg_sim    = img_embs @ neg_mat.to(device).T
        preds_arr  = (pos_sim > neg_sim).cpu().numpy().astype(int)
        scores_arr = (pos_sim - neg_sim).detach().cpu().numpy()

    if args.pred_csv:
        from pathlib import Path as _Path
        _Path(args.pred_csv).parent.mkdir(parents=True, exist_ok=True)
        _pred_df = pd.DataFrame(preds_arr, columns=FINDINGS)
        _pred_df.insert(0, 'scan_id', scan_ids)
        _pred_df.to_csv(args.pred_csv, index=False)
        print(f'Predictions saved to {args.pred_csv}')

    rng = np.random.default_rng(42)
    print('\n--- Results ---')
    rows        = []
    metric_cols = ['f1', 'auroc', 'precision', 'sensitivity', 'specificity', 'accuracy']
    accum       = {m: [] for m in metric_cols}

    for j, finding in enumerate(FINDINGS):
        if finding not in zs_df.columns:
            continue
        y_true  = zs_df[finding].values
        y_pred  = preds_arr[:, j]
        y_score = scores_arr[:, j]
        mask    = y_true != -1
        if mask.sum() < 2 or len(np.unique(y_true[mask])) < 2:
            print(f'  {finding:<35s}: skipped')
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
            keep = np.concatenate([pos_idx, sampled_neg])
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
            'finding':      finding,
            'f1':           f1,
            'auroc':        auroc,
            'precision':    precision,
            'sensitivity':  sensitivity,
            'specificity':  specificity,
            'accuracy':     accuracy,
            'n_pos':        len(pos_idx),
            'n_neg_sampled': n_neg_used,
        })
        print(
            f'  {finding:<35s}: F1={f1:.4f}  AUROC={auroc:.4f}  '
            f'Prec={precision:.4f}  Sens={sensitivity:.4f}  '
            f'Spec={specificity:.4f}  Acc={accuracy:.4f}  '
            f'(pos={len(pos_idx)}, neg_used={n_neg_used})'
        )

    macro = {m: float(np.nanmean(accum[m])) for m in metric_cols}
    print(f'\nMacro-avg F1: {macro["f1"]:.4f}  (Merlin baseline: 0.741)')
    print(f'Macro-avg AUROC: {macro["auroc"]:.4f}')
    print(f'Macro-avg Precision: {macro["precision"]:.4f}  Sensitivity: {macro["sensitivity"]:.4f}  '
          f'Specificity: {macro["specificity"]:.4f}  Accuracy: {macro["accuracy"]:.4f}')
    print(f'Model: {args.model_type}  |  Checkpoint: {args.checkpoint}')

    # Save results CSV next to the checkpoint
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
    suffix    = '_organ_guided' if args.organ_pool == 'organ_guided' else ''
    suffix   += '_unbalanced' if args.no_balance else '_balanced'
    csv_path  = Path(args.checkpoint).parent / f'eval_zero_shot_metrics_{ckpt_name}{suffix}.csv'
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    print(f'Results saved to {csv_path}')

    if args.n_boot > 0:
        from bootstrap_utils import bootstrap_macro_auroc, format_boot_rows
        valid_fidx     = [j for j, f in enumerate(FINDINGS) if f in zs_df.columns]
        valid_findings = [FINDINGS[j] for j in valid_fidx]
        labels_mat = np.column_stack([zs_df[f].values for f in valid_findings])
        scores_mat = scores_arr[:, valid_fidx]
        per_finding, macro_boots = bootstrap_macro_auroc(scores_mat, labels_mat, n_boot=args.n_boot)
        if len(macro_boots) > 0:
            ci = np.percentile(macro_boots, [2.5, 97.5])
            print(f'Bootstrap macro-avg AUROC (n={args.n_boot}): '
                  f'{macro_boots.mean():.4f} ± {macro_boots.std():.4f}  '
                  f'95% CI [{ci[0]:.4f}, {ci[1]:.4f}]')
        boot_dir = Path(args.checkpoint).parent / f'bootstrap_{args.n_boot}'
        boot_dir.mkdir(parents=True, exist_ok=True)
        boot_csv = boot_dir / f'bootstrap_auroc_{ckpt_name}{suffix}.csv'
        pd.DataFrame(format_boot_rows(valid_findings, per_finding, macro_boots)).to_csv(boot_csv, index=False)
        print(f'Bootstrap results saved to {boot_csv}')

    if args.organ_pool == 'organ_guided':
        mapping_rows = [
            {'finding': f, 'primary_organs': ','.join(FINDING_ORGANS[f]) if FINDING_ORGANS[f] else 'ALL'}
            for f in FINDINGS
        ]
        mapping_path = Path(args.checkpoint).parent / f'finding_organ_mapping_zero_shot.csv'
        pd.DataFrame(mapping_rows).to_csv(mapping_path, index=False)
        print(f'Finding→organ mapping saved to {mapping_path}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True,
                        help='Path to best.pt or epoch_XXX.pt')
    parser.add_argument('--model_type', required=True,
                        choices=list(_ENCODE_FN.keys()))
    parser.add_argument('--config', default=None,
                        help='Path to training config yaml (optional; auto-detected if omitted)')
    parser.add_argument('--organ_pool', choices=['mean', 'organ_guided'], default='mean',
                        help='mean: average all organ embs (default); '
                             'organ_guided: use per-finding anatomical organ subset')
    parser.add_argument('--gpu',         type=int, default=0)
    parser.add_argument('--batch_size',  type=int, default=64)
    parser.add_argument('--num_workers', type=int, default=8)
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
    main(parser.parse_args())
