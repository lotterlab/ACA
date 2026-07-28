import argparse
from pathlib import Path
import json
import os
import sys

MERLIN_ROOT = Path('/path/to/merlin/repo')

import torch
from tqdm import tqdm
from merlin.models.build import TextEncoder

CKPT_PATH = MERLIN_ROOT / 'merlin' / 'models' / 'checkpoints' / \
            'i3_resnet_clinical_longformer_best_clip_04-02-2024_23-21-36_epoch_99.pt'

CTRATE_DATASET = Path("/path/to/ctrate/dataset")
INPUT_DIR      = CTRATE_DATASET / 'organ_text_fixed'

ORGAN_NAMES = [
    'spleen', 'kidney', 'gallbladder', 'liver', 'stomach', 'pancreas',
    'adrenal_gland', 'lung', 'esophagus', 'trachea', 'thyroid_gland',
    'small_bowel', 'colon', 'urinary_bladder', 'prostate', 'sacrum',
    'lumbar_vertebrae', 'thoracic_vertebrae', 'cervical_vertebrae', 'heart',
    'aorta', 'pulmonary_vein', 'brachiocephalic_trunk', 'subclavian_artery',
    'common_carotid_artery', 'brachiocephalic_vein', 'vena_cava',
    'portal_vein_and_splenic_vein', 'iliac_artery', 'iliac_vena', 'humerus',
    'scapula', 'clavicula', 'femur', 'hip', 'spinal_cord', 'gluteus',
    'autochthon', 'iliopsoas', 'brain', 'skull', 'rib', 'sternum',
    'costal_cartilages',
]
NUM_ORGANS = len(ORGAN_NAMES)


def build_text_encoder(device):
    sd = torch.load(CKPT_PATH, map_location='cpu')
    text_state = {k.replace('encode_text.', ''): v for k, v in sd.items()
                  if k.startswith('encode_text.')}
    enc = TextEncoder()
    enc.load_state_dict(text_state, strict=True)
    enc.eval().to(device)
    print('✓ Merlin TextEncoder loaded')
    return enc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--rank',       type=int, default=0)
    parser.add_argument('--world_size', type=int, default=1)
    parser.add_argument('--gpu',        type=int, default=0)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--split',      type=str, default='train',
                        choices=['train', 'valid'])
    parser.add_argument('--case_list',  type=str, default=None)
    args = parser.parse_args()

    OUTPUT_DIR = CTRATE_DATASET / f'{args.split}_fixed_merlin_text_embeddings'
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device  = f'cuda:{args.gpu}'
    encoder = build_text_encoder(device)

    if args.case_list:
        with open(args.case_list) as f:
            scan_ids = [l.strip() for l in f if l.strip()]
        all_json = [INPUT_DIR / f'{sid}.json' for sid in scan_ids]
        all_json = [p for p in all_json if p.exists()]
    else:
        all_json = sorted(INPUT_DIR.glob(f'{args.split}_*.json'))
    my_json = all_json[args.rank::args.world_size]
    print(f'Rank {args.rank}/{args.world_size} | GPU {args.gpu} | '
          f'{len(my_json)}/{len(all_json)} scans assigned')

    for json_path in tqdm(my_json, desc=f'rank {args.rank}'):
        scan_id  = json_path.stem
        out_path = OUTPUT_DIR / f'{scan_id}.pt'
        if out_path.exists():
            continue

        data         = json.loads(json_path.read_text())
        descriptions = data['descriptions']
        normality    = data['normality']

        texts = [descriptions.get(o, f'{o} shows no significant abnormalities.')
                 for o in ORGAN_NAMES]
        is_normal = torch.tensor(
            [normality.get(o, True) for o in ORGAN_NAMES], dtype=torch.bool)

        all_embs = []
        with torch.no_grad():
            for i in range(0, NUM_ORGANS, args.batch_size):
                embs = encoder(texts[i:i + args.batch_size])
                all_embs.append(embs.cpu().float())
        text_embeddings = torch.cat(all_embs, dim=0)  # (44, 512)

        torch.save({'text_embeddings': text_embeddings, 'is_normal': is_normal}, out_path)

    print(f'\nRank {args.rank} done. Embeddings saved to {OUTPUT_DIR}')


if __name__ == '__main__':
    main()
