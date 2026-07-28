import argparse
import sys
from pathlib import Path

CTCLIP_ROOT = Path('/path/to/ctclip/repo')

import pandas as pd
import torch
from tqdm import tqdm
from transformers import BertTokenizer, BertModel
from ct_clip import CTCLIP
from transformer_maskgit import CTViT

CKPT_PATH      = CTCLIP_ROOT / 'models' / 'CT-CLIP-Related' / 'CT-CLIP_v2.pt'
MERLIN_DATASET = Path("/path/to/merlin/dataset")
REPORTS_XLSX   = MERLIN_DATASET / 'reports_final.xlsx'
TEXT_EMB_DIR   = MERLIN_DATASET / 'merlin_ctclip_text_embeddings'
OUTPUT_DIR     = MERLIN_DATASET / 'merlin_ctclip_report_text_embeddings'


def build_clip(device):
    tokenizer    = BertTokenizer.from_pretrained('microsoft/BiomedVLP-CXR-BERT-specialized',
                                                 do_lower_case=True)
    text_encoder = BertModel.from_pretrained('microsoft/BiomedVLP-CXR-BERT-specialized')
    text_encoder.resize_token_embeddings(len(tokenizer))
    image_encoder = CTViT(dim=512, codebook_size=8192, image_size=480, patch_size=20,
                          temporal_patch_size=10, spatial_depth=4, temporal_depth=4,
                          dim_head=32, heads=8)
    clip = CTCLIP(image_encoder=image_encoder, text_encoder=text_encoder,
                  dim_image=294912, dim_text=768, dim_latent=512,
                  extra_latent_projection=False, use_mlm=False,
                  downsample_image_embeds=False, use_all_token_embeds=False)
    clip.load(str(CKPT_PATH), device=device)
    clip.eval().to(device)
    print(f'✓ CT-CLIP text encoder loaded on {device}')
    return clip, BertTokenizer.from_pretrained('microsoft/BiomedVLP-CXR-BERT-specialized',
                                               do_lower_case=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--rank',       type=int, default=0)
    parser.add_argument('--world_size', type=int, default=1)
    parser.add_argument('--gpu',        type=int, default=0)
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = f'cuda:{args.gpu}'
    clip, tokenizer = build_clip(device)

    df = pd.read_excel(REPORTS_XLSX)[['study id', 'Findings']].dropna(subset=['Findings'])
    df['study id'] = df['study id'].astype(str).str.strip()
    df = df.drop_duplicates(subset=['study id'])
    scan_ids = df['study id'].tolist()
    findings = dict(zip(df['study id'], df['Findings']))

    my_ids = scan_ids[args.rank::args.world_size]
    print(f'Rank {args.rank}/{args.world_size} | GPU {args.gpu} | '
          f'{len(my_ids)}/{len(scan_ids)} scans assigned')

    for scan_id in tqdm(my_ids, desc=f'rank {args.rank}'):
        out_path = OUTPUT_DIR / f'{scan_id}.pt'
        if out_path.exists():
            continue

        # derive scan-level is_normal from per-organ embeddings
        per_organ_path = TEXT_EMB_DIR / f'{scan_id}.pt'
        if per_organ_path.exists():
            per_organ = torch.load(per_organ_path, weights_only=True)
            is_normal = bool(per_organ['is_normal'].all().item())
        else:
            is_normal = False

        text = findings.get(scan_id, '')
        if not text:
            continue

        tokens = tokenizer([text], return_tensors='pt', padding='max_length',
                           truncation=True, max_length=512).to(device)
        with torch.no_grad():
            emb = clip.encode_text(tokens)  # (1, 512), L2-normed

        torch.save({'text_embedding': emb[0].cpu().float(), 'is_normal': is_normal},
                   out_path)

    print(f'\nRank {args.rank} done. Embeddings saved to {OUTPUT_DIR}')


if __name__ == '__main__':
    main()
