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
CTRATE_DATASET = Path("/path/to/ctrate/dataset")
REPORTS_DIR    = CTRATE_DATASET / 'radiology_text_reports'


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


def load_report_texts(split):
    csv_name = 'train_reports.csv' if split == 'train' else 'validation_reports.csv'
    df = pd.read_csv(REPORTS_DIR / csv_name)
    vol_to_text = {}
    for _, row in df.iterrows():
        vol_id      = str(row['VolumeName']).replace('.nii.gz', '').strip()
        findings    = str(row.get('Findings_EN',    '') or '').strip()
        impressions = str(row.get('Impressions_EN', '') or '').strip()
        parts = [s for s in [findings, impressions] if s]
        if parts:
            vol_to_text[vol_id] = ' '.join(parts)
    return vol_to_text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--rank',       type=int, default=0)
    parser.add_argument('--world_size', type=int, default=1)
    parser.add_argument('--gpu',        type=int, default=0)
    parser.add_argument('--split',      type=str, default='train',
                        choices=['train', 'valid'])
    args = parser.parse_args()

    text_emb_dir = CTRATE_DATASET / f'{args.split}_fixed_ctclip_text_embeddings'
    output_dir   = CTRATE_DATASET / f'{args.split}_fixed_ctclip_report_text_embeddings'
    output_dir.mkdir(parents=True, exist_ok=True)

    device = f'cuda:{args.gpu}'
    clip, tokenizer = build_clip(device)

    vol_to_text = load_report_texts(args.split)
    all_ids     = sorted(vol_to_text.keys())
    my_ids      = all_ids[args.rank::args.world_size]
    print(f'Rank {args.rank}/{args.world_size} | GPU {args.gpu} | '
          f'{len(my_ids)}/{len(all_ids)} scans assigned')

    for vol_id in tqdm(my_ids, desc=f'rank {args.rank}'):
        out_path = output_dir / f'{vol_id}.pt'
        if out_path.exists():
            continue

        # derive scan-level is_normal from per-organ embeddings
        per_organ_path = text_emb_dir / f'{vol_id}.pt'
        if per_organ_path.exists():
            per_organ = torch.load(per_organ_path, weights_only=True)
            is_normal = bool(per_organ['is_normal'].all().item())
        else:
            is_normal = False

        text   = vol_to_text[vol_id]
        tokens = tokenizer([text], return_tensors='pt', padding='max_length',
                           truncation=True, max_length=512).to(device)
        with torch.no_grad():
            emb = clip.encode_text(tokens)  # (1, 512), L2-normed

        torch.save({'text_embedding': emb[0].cpu().float(), 'is_normal': is_normal},
                   out_path)

    print(f'\nRank {args.rank} done. Embeddings saved to {output_dir}')


if __name__ == '__main__':
    main()
