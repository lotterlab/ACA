import argparse
import hashlib
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    f1_score, roc_auc_score, precision_score, recall_score,  # recall_score used for sensitivity
    accuracy_score, confusion_matrix,
)
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from merlin import Merlin
from merlin.data import DataLoader

DATA_ROOT = "/path/to/merlin/dataset"
CT_DIR    = os.path.join(DATA_ROOT, "merlin_data")
CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")

# Presence/absence phrases covering sub-types, locations, and severities per finding,
# matching the paper's prompt generation strategy (Section 4.1).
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


def precompute_text_embeddings(text_encoder, device):
    """Returns dicts mapping finding → mean presence/absence embedding (512-dim, normalized)."""
    pos_embs, neg_embs = {}, {}
    with torch.no_grad():
        for finding, prompts in FINDING_PROMPTS.items():
            p = F.normalize(text_encoder(prompts["positive"]), dim=-1).mean(dim=0)
            n = F.normalize(text_encoder(prompts["negative"]), dim=-1).mean(dim=0)
            pos_embs[finding] = F.normalize(p, dim=0)
            neg_embs[finding] = F.normalize(n, dim=0)
    # Stack into matrices: (n_findings, 512)
    pos_mat = torch.stack([pos_embs[f] for f in FINDINGS])
    neg_mat = torch.stack([neg_embs[f] for f in FINDINGS])
    return pos_mat, neg_mat


def main(args):
    os.makedirs(CACHE_DIR, exist_ok=True)

    # Build test set: intersection of reports test split and zero-shot label file
    reports_df = pd.read_excel(os.path.join(DATA_ROOT, "reports_final.xlsx"))
    zs_df = pd.read_csv(os.path.join(DATA_ROOT, "zero_shot_findings_disease_cls.csv"))

    test_ids = set(reports_df[reports_df["Split"] == "test"]["study id"])
    zs_df = zs_df[zs_df["study id"].isin(test_ids)].copy()
    zs_df["path"] = zs_df["study id"].apply(lambda x: os.path.join(CT_DIR, f"{x}.nii.gz"))
    zs_df = zs_df[zs_df["path"].apply(os.path.exists)].reset_index(drop=True)
    print(f"Test scans with labels and CT files: {len(zs_df)}")

    device = args.device
    print(f"Device: {device}")

    # Image embeddings are keyed by sorted study IDs so the cache stays valid as
    # long as the test set and model weights don't change.
    scan_ids_key  = "_".join(sorted(zs_df["study id"].astype(str).tolist()))
    emb_cache_key = hashlib.md5(scan_ids_key.encode()).hexdigest()[:12]
    emb_cache_path = os.path.join(CACHE_DIR, f"img_embs_{emb_cache_key}.pt")

    if os.path.exists(emb_cache_path):
        print(f"Loading cached image embeddings from {emb_cache_path}")
        img_embs = torch.load(emb_cache_path, weights_only=False)  # (N, 512)
    else:
        model = Merlin().eval().to(device)
        datalist = [{"image": row["path"]} for _, row in zs_df.iterrows()]
        loader = DataLoader(
            datalist=datalist,
            cache_dir=CACHE_DIR,
            batchsize=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
        )
        all_embs = []
        with torch.no_grad():
            for batch in tqdm(loader, desc="Encoding images"):
                emb = F.normalize(model.model.encode_image(batch["image"].to(device))[0], dim=-1)
                all_embs.append(emb.cpu())
        img_embs = torch.cat(all_embs, dim=0)  # (N, 512)
        torch.save(img_embs, emb_cache_path)
        print(f"Saved image embeddings to {emb_cache_path}")
        del model

    # Pre-compute text embeddings for all 30 findings (fast, no cache needed)
    print("Encoding text prompts...")
    model = Merlin().eval().to(device)
    pos_mat, neg_mat = precompute_text_embeddings(model.model.encode_text, device)
    del model

    img_embs = img_embs.to(device)   # (N, 512)
    pos_mat  = pos_mat.to(device)    # (30, 512)
    neg_mat  = neg_mat.to(device)    # (30, 512)

    pos_sim    = img_embs @ pos_mat.T   # (N, 30)
    neg_sim    = img_embs @ neg_mat.T   # (N, 30)
    preds_arr  = (pos_sim > neg_sim).cpu().numpy().astype(int)   # (N, 30)
    scores_arr = (pos_sim - neg_sim).cpu().numpy()               # continuous score for AUROC

    if args.pred_csv:
        from pathlib import Path as _Path
        _Path(args.pred_csv).parent.mkdir(parents=True, exist_ok=True)
        _pred_df = pd.DataFrame(preds_arr, columns=FINDINGS)
        _pred_df.insert(0, 'scan_id', zs_df["study id"].tolist())
        _pred_df.to_csv(args.pred_csv, index=False)
        print(f'Predictions saved to {args.pred_csv}')

    # Evaluate per finding (skip samples with label -1).
    # Negatives are subsampled to match the positive count, matching the paper's
    # balanced evaluation protocol (Section 4.1): "we balance the number of positive
    # and negative examples for each finding."
    rng = np.random.default_rng(42)
    print("\n--- Results ---")
    metric_cols = ['f1', 'auroc', 'precision', 'sensitivity', 'specificity', 'accuracy']
    accum       = {m: [] for m in metric_cols}
    rows        = []

    for j, finding in enumerate(FINDINGS):
        y_true  = zs_df[finding].values
        y_pred  = preds_arr[:, j]
        y_score = scores_arr[:, j]
        mask    = y_true != -1
        if mask.sum() < 2 or len(np.unique(y_true[mask])) < 2:
            print(f"  {finding:<35s}: skipped")
            continue

        yt = y_true[mask]
        yp = y_pred[mask]
        ys = y_score[mask]
        pos_idx = np.where(yt == 1)[0]
        neg_idx = np.where(yt == 0)[0]
        n_pos   = len(pos_idx)

        if args.no_balance:
            yt_k, yp_k, ys_k = yt, yp, ys
            n_neg_used = len(neg_idx)
        else:
            sampled_neg = rng.choice(neg_idx, size=min(n_pos, len(neg_idx)), replace=False)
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
            'finding':       finding,
            'f1':            f1,
            'auroc':         auroc,
            'precision':     precision,
            'sensitivity':   sensitivity,
            'specificity':   specificity,
            'accuracy':      accuracy,
            'n_pos':         n_pos,
            'n_neg_sampled': n_neg_used,
        })
        print(
            f"  {finding:<35s}: F1={f1:.4f}  AUROC={auroc:.4f}  "
            f"Prec={precision:.4f}  Sens={sensitivity:.4f}  "
            f"Spec={specificity:.4f}  Acc={accuracy:.4f}  "
            f"(pos={n_pos}, neg_used={n_neg_used})"
        )

    macro = {m: float(np.nanmean(accum[m])) for m in metric_cols}
    print(f"\nMacro-avg F1: {macro['f1']:.4f}  (paper: 0.741)")
    print(f"Macro-avg AUROC: {macro['auroc']:.4f}")
    print(f"Macro-avg Precision: {macro['precision']:.4f}  Sensitivity: {macro['sensitivity']:.4f}  "
          f"Specificity: {macro['specificity']:.4f}  Accuracy: {macro['accuracy']:.4f}")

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
    bal_tag  = 'unbalanced' if args.no_balance else 'balanced'
    csv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), f'eval_zero_shot_cls_metrics_{bal_tag}.csv')
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    print(f"Results saved to {csv_path}")

    if args.n_boot > 0:
        from bootstrap_utils import bootstrap_macro_auroc, format_boot_rows
        from pathlib import Path
        labels_mat = np.column_stack([
            zs_df[f].values if f in zs_df.columns else np.full(len(zs_df), -1)
            for f in FINDINGS
        ])
        per_finding, macro_boots = bootstrap_macro_auroc(scores_arr, labels_mat, n_boot=args.n_boot)
        if len(macro_boots) > 0:
            ci = np.percentile(macro_boots, [2.5, 97.5])
            print(f'Bootstrap macro-avg AUROC (n={args.n_boot}): '
                  f'{macro_boots.mean():.4f} ± {macro_boots.std():.4f}  '
                  f'95% CI [{ci[0]:.4f}, {ci[1]:.4f}]')
        boot_dir = Path(csv_path).parent / f'bootstrap_{args.n_boot}'
        boot_dir.mkdir(parents=True, exist_ok=True)
        boot_csv = boot_dir / f'bootstrap_auroc_{bal_tag}.csv'
        pd.DataFrame(format_boot_rows(FINDINGS, per_finding, macro_boots)).to_csv(boot_csv, index=False)
        print(f'Bootstrap results saved to {boot_csv}')


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device",      default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch_size",  type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--no_balance",  action="store_true",
                        help="Evaluate on all samples without balancing pos/neg")
    parser.add_argument('--pred_csv', default=None,
                        help='Path to save per-patient predicted findings CSV')
    parser.add_argument("--n_boot", type=int, default=0,
                        help="Number of bootstrap iterations for AUROC CI (0 = disabled)")
    main(parser.parse_args())
