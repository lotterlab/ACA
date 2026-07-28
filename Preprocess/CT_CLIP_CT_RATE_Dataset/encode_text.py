import argparse
import json
import sys
from pathlib import Path

CTCLIP_ROOT = Path('/path/to/ctclip/repo')

import torch
from tqdm import tqdm
from transformers import BertTokenizer, BertModel
from ct_clip import CTCLIP
from transformer_maskgit import CTViT

CKPT_PATH      = CTCLIP_ROOT / 'models' / 'CT-CLIP-Related' / 'CT-CLIP_v2.pt'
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
    return clip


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

    output_dir = CTRATE_DATASET / f'{args.split}_fixed_ctclip_text_embeddings'
    output_dir.mkdir(parents=True, exist_ok=True)
    device    = f'cuda:{args.gpu}'
    clip      = build_clip(device)
    tokenizer = BertTokenizer.from_pretrained('microsoft/BiomedVLP-CXR-BERT-specialized',
                                              do_lower_case=True)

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
        out_path = output_dir / f'{scan_id}.pt'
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
                tokens = tokenizer(texts[i:i + args.batch_size], return_tensors='pt',
                                   padding='max_length', truncation=True,
                                   max_length=512).to(device)
                embs = clip.encode_text(tokens)  # (n, 512), L2-normed
                all_embs.append(embs.cpu().float())
        text_embeddings = torch.cat(all_embs, dim=0)  # (44, 512)

        torch.save({'text_embeddings': text_embeddings, 'is_normal': is_normal}, out_path)

    print(f'\nRank {args.rank} done. Embeddings saved to {output_dir}')


if __name__ == '__main__':
    main()
