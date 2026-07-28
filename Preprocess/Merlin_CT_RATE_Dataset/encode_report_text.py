import argparse
import os
import sys
from pathlib import Path

MERLIN_ROOT = Path('/path/to/merlin/repo')

import pandas as pd
import torch
from tqdm import tqdm
from merlin.models.build import TextEncoder

CKPT_PATH = MERLIN_ROOT / 'merlin' / 'models' / 'checkpoints' / \
            'i3_resnet_clinical_longformer_best_clip_04-02-2024_23-21-36_epoch_99.pt'

CTRATE_DATASET = Path("/path/to/ctrate/dataset")
REPORTS_DIR    = CTRATE_DATASET / 'radiology_text_reports'


def build_text_encoder(device):
    sd = torch.load(CKPT_PATH, map_location='cpu')
    text_state = {k.replace('encode_text.', ''): v for k, v in sd.items()
                  if k.startswith('encode_text.')}
    enc = TextEncoder()
    enc.load_state_dict(text_state, strict=True)
    enc.eval().to(device)
    print('✓ Merlin TextEncoder loaded')
    return enc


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

    TEXT_EMB_DIR = CTRATE_DATASET / f'{args.split}_fixed_merlin_text_embeddings'
    OUTPUT_DIR   = CTRATE_DATASET / f'{args.split}_fixed_merlin_report_text_embeddings'
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    device  = f'cuda:{args.gpu}'
    encoder = build_text_encoder(device)

    vol_to_text = load_report_texts(args.split)
    all_ids     = sorted(vol_to_text.keys())
    my_ids      = all_ids[args.rank::args.world_size]
    print(f'Rank {args.rank}/{args.world_size} | GPU {args.gpu} | '
          f'{len(my_ids)}/{len(all_ids)} scans assigned')

    for vol_id in tqdm(my_ids, desc=f'rank {args.rank}'):
        out_path = OUTPUT_DIR / f'{vol_id}.pt'
        if out_path.exists():
            continue

        # derive scan-level is_normal from per-organ embeddings
        text_emb_path = TEXT_EMB_DIR / f'{vol_id}.pt'
        if text_emb_path.exists():
            per_organ = torch.load(text_emb_path, weights_only=True)
            is_normal = bool(per_organ['is_normal'].all().item())
        else:
            is_normal = False

        text = vol_to_text[vol_id]
        with torch.no_grad():
            emb = encoder([text])
        text_embedding = emb[0].cpu().float()  # (512,)

        torch.save({'text_embedding': text_embedding, 'is_normal': is_normal}, out_path)

    print(f'\nRank {args.rank} done. Embeddings saved to {OUTPUT_DIR}')


if __name__ == '__main__':
    main()
