import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import nibabel as nib
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import BertTokenizer, BertModel

CTCLIP_ROOT = Path('/path/to/ctclip/repo')
sys.path.insert(0, str(Path(__file__).parent.parent))

from ct_clip import CTCLIP
from transformer_maskgit import CTViT
from organ_position import (
    compute_centroids,
    compute_position_embeddings,
    compute_patch_position_embeddings,
)

CTRATE_DATASET = Path("/path/to/ctrate/dataset")
CKPT_PATH      = CTCLIP_ROOT / 'models' / 'CT-CLIP-Related' / 'CT-CLIP_v2.pt'
CONV_CSV       = Path(__file__).parent.parent / 'conversion.csv'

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
NUM_ORGANS   = len(ORGAN_NAMES)
NAME_TO_SLOT = {name: i for i, name in enumerate(ORGAN_NAMES)}

STRIDE_D, STRIDE_H, STRIDE_W = 20, 40, 40  # maps (240,480,480) → (12,12,12)
VOL_SHAPE  = (240, 480, 480)
TOKEN_GRID = (12, 12, 12)


def build_clip(device):
    tokenizer    = BertTokenizer.from_pretrained('microsoft/BiomedVLP-CXR-BERT-specialized', do_lower_case=True)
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
    print(f'✓ CT-CLIP loaded on {device}')
    return clip


def build_lut(device):
    df = pd.read_csv(CONV_CSV)
    group_to_name = {}
    for _, row in df.iterrows():
        gidx = int(row['grouping_index'])
        if gidx not in group_to_name:
            group_to_name[gidx] = row['grouping_name']
    max_label = int(df['Index'].max())
    lut = torch.zeros(max_label + 1, dtype=torch.int32, device=device)
    for _, row in df.iterrows():
        lut[int(row['Index'])] = int(row['grouping_index'])
    return lut, max_label, group_to_name


def _center_crop_pad(tensor_hwz, target=(480, 480, 240), pad_value=0.0):
    h, w, d = tensor_hwz.shape
    dh, dw, dd = target
    h_start = max((h - dh) // 2, 0);  h_end = min(h_start + dh, h)
    w_start = max((w - dw) // 2, 0);  w_end = min(w_start + dw, w)
    d_start = max((d - dd) // 2, 0);  d_end = min(d_start + dd, d)
    t = tensor_hwz[h_start:h_end, w_start:w_end, d_start:d_end]
    ph0 = (dh - t.size(0)) // 2;  ph1 = dh - t.size(0) - ph0
    pw0 = (dw - t.size(1)) // 2;  pw1 = dw - t.size(1) - pw0
    pd0 = (dd - t.size(2)) // 2;  pd1 = dd - t.size(2) - pd0
    return F.pad(t, (pd0, pd1, pw0, pw1, ph0, ph1), value=pad_value)


def preprocess_ct(ct_path, meta_row, device):
    slope     = float(meta_row['RescaleSlope'].iloc[0])
    intercept = float(meta_row['RescaleIntercept'].iloc[0])
    xy_sp     = float(meta_row['XYSpacing'].iloc[0][1:][:-2].split(',')[0])
    z_sp      = float(meta_row['ZSpacing'].iloc[0])
    img = nib.load(str(ct_path)).get_fdata()
    img = slope * img + intercept
    img = np.clip(img, -1000, 1000)
    img = img.transpose(2, 0, 1)  # (Z, H, W)
    t = torch.tensor(img, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
    scaling   = [z_sp / 1.5, xy_sp / 0.75, xy_sp / 0.75]
    new_shape = [int(t.shape[2 + i] * scaling[i]) for i in range(3)]
    t = F.interpolate(t, size=new_shape, mode='trilinear', align_corners=False)
    t = t[0, 0].permute(1, 2, 0) / 1000.0  # (H, W, D)
    t = _center_crop_pad(t, target=(480, 480, 240), pad_value=-1.0)
    return t.permute(2, 0, 1).unsqueeze(0).unsqueeze(0).cpu()  # (1, 1, 240, 480, 480)


def preprocess_seg(seg_path, meta_row, device):
    xy_sp = float(meta_row['XYSpacing'].iloc[0][1:][:-2].split(',')[0])
    z_sp  = float(meta_row['ZSpacing'].iloc[0])
    seg = nib.load(str(seg_path)).get_fdata().astype(np.int32).transpose(2, 0, 1)
    t = torch.tensor(seg, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
    scaling   = [z_sp / 1.5, xy_sp / 0.75, xy_sp / 0.75]
    new_shape = [int(t.shape[2 + i] * scaling[i]) for i in range(3)]
    t = F.interpolate(t, size=new_shape, mode='nearest')
    t = t[0, 0].to(torch.int32).permute(1, 2, 0)  # (H, W, D)
    t = _center_crop_pad(t.float(), target=(480, 480, 240), pad_value=0.0).to(torch.int32)
    return t.permute(2, 0, 1).cpu()  # (240, 480, 480)


def pool_tokens(tokens_bthwd, target=TOKEN_GRID):
    b, t, h, w, d = tokens_bthwd.shape
    x = tokens_bthwd.permute(0, 4, 1, 2, 3)
    x = F.adaptive_avg_pool3d(x, target)
    return x.permute(0, 2, 3, 4, 1)


def extract_and_pack(clip, ct_tensor, seg_tensor, text_path, stem, fmap_out,
                     lut, max_label, group_to_name, device):
    if not text_path.exists():
        return None
    text_data = torch.load(text_path, weights_only=True)

    ct_gpu  = ct_tensor.to(device)
    seg_gpu = seg_tensor.to(device)

    with torch.no_grad():
        spatial_native, full_native = clip.encode_image_multiscale(ct_gpu)
        # both: (1, 24, 24, 24, 512)

    scan_fmap_dir = fmap_out / stem
    scan_fmap_dir.mkdir(parents=True, exist_ok=True)
    np.save(scan_fmap_dir / 'spatial_fmap.npy',
            spatial_native[0].permute(3,0,1,2).cpu().float().numpy())  # (512, 24, 24, 24)
    np.save(scan_fmap_dir / 'full_fmap.npy',
            full_native[0].permute(3,0,1,2).cpu().float().numpy())     # (512, 24, 24, 24)

    spatial_pooled = pool_tokens(spatial_native)[0]   # (12, 12, 12, 512)
    full_pooled    = pool_tokens(full_native)[0]       # (12, 12, 12, 512)

    np.save(scan_fmap_dir / 'spatial_fmap_12.npy',
            spatial_pooled.permute(3,0,1,2).cpu().float().numpy())  # (512, 12, 12, 12)
    np.save(scan_fmap_dir / 'full_fmap_12.npy',
            full_pooled.permute(3,0,1,2).cpu().float().numpy())     # (512, 12, 12, 12)

    seg_grouped = lut[seg_gpu.clamp(0, max_label).long()]
    valid_ids   = torch.unique(seg_grouped[seg_grouped > 0])
    if not valid_ids.numel():
        return None

    centroids = compute_centroids(seg_grouped)
    pos_embs  = compute_position_embeddings(centroids, num_groups=NUM_ORGANS, vol_shape=VOL_SHAPE)

    embeddings_t = torch.zeros(NUM_ORGANS, 512,        dtype=torch.float32)
    positions_t  = torch.zeros(NUM_ORGANS, NUM_ORGANS, dtype=torch.float32)
    present_t    = torch.zeros(NUM_ORGANS,             dtype=torch.bool)
    tokens_d     = {}
    patch_pos_d  = {}

    for organ_id in valid_ids:
        oid        = int(organ_id.item())
        organ_name = group_to_name.get(oid)
        slot       = NAME_TO_SLOT.get(organ_name)
        if slot is None:
            continue

        binary     = (seg_grouped == organ_id).float()
        organ_mask = F.max_pool3d(
            binary[None, None],
            kernel_size=(STRIDE_D, STRIDE_H, STRIDE_W),
            stride=(STRIDE_D, STRIDE_H, STRIDE_W),
        ).squeeze() > 0  # (12, 12, 12)

        if not organ_mask.any():
            continue

        spatial_patches = spatial_pooled[organ_mask]   # (N, 512)
        full_patches    = full_pooled[organ_mask]       # (N, 512)
        ms_tokens       = torch.cat([spatial_patches, full_patches], dim=1)  # (N, 1024)
        embedding       = F.normalize(full_patches.mean(0), p=2, dim=0)      # (512,)

        patch_pos = compute_patch_position_embeddings(
            organ_mask, patch_stride=(STRIDE_D, STRIDE_H, STRIDE_W), vol_shape=VOL_SHAPE)

        embeddings_t[slot] = embedding.cpu().float()
        present_t[slot]    = True
        tokens_d[slot]     = ms_tokens.cpu().float()
        patch_pos_d[slot]  = torch.from_numpy(patch_pos.astype(np.float32))
        if oid in pos_embs:
            positions_t[slot] = torch.from_numpy(pos_embs[oid].astype(np.float32))

    if not present_t.any():
        return None

    return {
        'embeddings':      embeddings_t,       # (44, 512)
        'positions':       positions_t,        # (44, 44)
        'present':         present_t,          # (44,)
        'tokens':          tokens_d,           # {slot: (N, 1024)}
        'patch_positions': patch_pos_d,        # {slot: (N, N)}
        'text_embeddings': text_data['text_embeddings'],  # (44, 512)
        'is_normal':       text_data['is_normal'],        # (44,)
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--rank',       type=int, default=0)
    parser.add_argument('--world_size', type=int, default=1)
    parser.add_argument('--gpu',        type=int, default=0)
    parser.add_argument('--split',      type=str, default='train', choices=['train', 'valid'])
    parser.add_argument('--todo_list',  type=str, default=None)
    args = parser.parse_args()

    ct_base   = CTRATE_DATASET / f'{args.split}_fixed'
    seg_base  = CTRATE_DATASET / 'ts_seg' / 'ts_total' / f'{args.split}_fixed'
    meta_csv  = CTRATE_DATASET / 'metadata' / (
        'validation_metadata.csv' if args.split == 'valid' else 'train_metadata.csv')
    text_dir  = CTRATE_DATASET / f'{args.split}_fixed_ctclip_text_embeddings'
    out_dir   = CTRATE_DATASET / f'{args.split}_fixed_ctclip_packed_downsampled'
    fmap_dir  = CTRATE_DATASET / f'{args.split}_fixed_ctclip_fmaps'
    out_dir.mkdir(parents=True, exist_ok=True)
    fmap_dir.mkdir(parents=True, exist_ok=True)

    device = f'cuda:{args.gpu}'
    clip   = build_clip(device)
    lut, max_label, group_to_name = build_lut(device)
    meta_df = pd.read_csv(meta_csv)

    if args.todo_list:
        with open(args.todo_list) as f:
            rels = [l.strip() for l in f if l.strip()]
        all_ct = [ct_base / r for r in rels]
    else:
        all_ct = sorted(ct_base.glob('**/*.nii.gz'))

    my_ct = all_ct[args.rank::args.world_size]
    print(f'Rank {args.rank}/{args.world_size} | GPU {args.gpu} | '
          f'{len(my_ct)}/{len(all_ct)} volumes assigned')

    skipped = errors = done = 0
    for ct_path in tqdm(my_ct, desc=f'rank {args.rank}'):
        stem     = ct_path.name.replace('.nii.gz', '')
        out_path = out_dir / f'{stem}.pt'
        if out_path.exists():
            skipped += 1
            continue

        seg_path  = seg_base / ct_path.relative_to(ct_base)
        text_path = text_dir / f'{stem}.pt'

        if not seg_path.exists():
            print(f'  [warn] seg not found: {seg_path}')
            errors += 1
            continue
        if not text_path.exists():
            print(f'  [warn] text emb not found: {text_path}')
            errors += 1
            continue

        meta_row = meta_df[meta_df['VolumeName'] == ct_path.name]
        if meta_row.empty:
            print(f'  [warn] no metadata for {ct_path.name}')
            errors += 1
            continue

        try:
            ct_tensor  = preprocess_ct(ct_path, meta_row, device)
            seg_tensor = preprocess_seg(seg_path, meta_row, device)
        except Exception as e:
            print(f'  [error] preprocessing {stem}: {e}')
            errors += 1
            continue

        try:
            payload = extract_and_pack(clip, ct_tensor, seg_tensor, text_path, stem,
                                       fmap_dir, lut, max_label, group_to_name, device)
        except Exception as e:
            print(f'  [error] extraction {stem}: {e}')
            errors += 1
            continue

        if payload is None:
            print(f'  [skip] no organs found: {stem}')
            skipped += 1
            continue

        torch.save(payload, out_path)
        done += 1

    print(f'\nRank {args.rank} finished | done={done}  skipped={skipped}  errors={errors}')
    print(f'Output: {out_dir}')


if __name__ == '__main__':
    main()
