import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import BertTokenizer, BertModel

from monai.data import Dataset, DataLoader, list_data_collate
from monai.transforms import (
    Compose, LoadImaged, Orientationd,
    Spacingd, ScaleIntensityRanged, SpatialPadd, CenterSpatialCropd,
    EnsureTyped,
)

CTCLIP_ROOT = Path('/path/to/ctclip/repo')
sys.path.insert(0, str(Path(__file__).parent.parent))

from ct_clip import CTCLIP
from transformer_maskgit import CTViT
from organ_position import (
    compute_centroids,
    compute_position_embeddings,
    compute_patch_position_embeddings,
)

MERLIN_DATASET = Path("/path/to/merlin/dataset")
CKPT_PATH      = CTCLIP_ROOT / 'models' / 'CT-CLIP-Related' / 'CT-CLIP_v2.pt'
CONV_CSV       = Path(__file__).parent.parent / 'conversion.csv'

CT_BASE   = MERLIN_DATASET / 'merlin_data'
SEG_BASE  = MERLIN_DATASET / 'totalsegmentator_segmentations'
TEXT_DIR  = MERLIN_DATASET / 'merlin_ctclip_text_embeddings'
OUT_DIR   = MERLIN_DATASET / 'merlin_ctclip_packed'
FMAP_DIR  = MERLIN_DATASET / 'merlin_ctclip_fmaps'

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


preprocessing_transform = Compose([
    LoadImaged(keys=['ct', 'seg'], image_only=True, ensure_channel_first=True),
    Orientationd(keys=['ct', 'seg'], axcodes='RAS'),
    Spacingd(keys=['ct'],  pixdim=(0.75, 0.75, 1.5), mode='bilinear'),
    Spacingd(keys=['seg'], pixdim=(0.75, 0.75, 1.5), mode='nearest'),
    ScaleIntensityRanged(keys=['ct'], a_min=-1000, a_max=1000, b_min=-1.0, b_max=1.0, clip=True),
    SpatialPadd(keys=['ct', 'seg'], spatial_size=[480, 480, 240]),
    CenterSpatialCropd(keys=['ct', 'seg'], roi_size=[480, 480, 240]),
    EnsureTyped(keys=['ct'],  dtype=torch.float32),
    EnsureTyped(keys=['seg'], dtype=torch.int32),
])


def pool_tokens(tokens_bthwd, target=TOKEN_GRID):
    b, t, h, w, d = tokens_bthwd.shape
    x = tokens_bthwd.permute(0, 4, 1, 2, 3)
    x = F.adaptive_avg_pool3d(x, target)
    return x.permute(0, 2, 3, 4, 1)


def extract_and_pack(clip, ct_tensor, seg_tensor, text_path, stem,
                     lut, max_label, group_to_name, device):
    if not text_path.exists():
        return None
    text_data = torch.load(text_path, weights_only=True)

    # MONAI gives (1, H, W, D); CT-ViT expects (1, 1, D, H, W)
    ct_dhw  = ct_tensor[0].permute(2, 0, 1)
    seg_dhw = seg_tensor[0].permute(2, 0, 1).long()
    ct_gpu  = ct_dhw.unsqueeze(0).unsqueeze(0).to(device)  # (1, 1, 240, 480, 480)
    seg_gpu = seg_dhw.to(device)

    with torch.no_grad():
        spatial_native, full_native = clip.encode_image_multiscale(ct_gpu)
        # both: (1, 24, 24, 24, 512)

    scan_fmap_dir = FMAP_DIR / stem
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
    parser.add_argument('--todo_list',  type=str, default=None)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FMAP_DIR.mkdir(parents=True, exist_ok=True)

    device = f'cuda:{args.gpu}'
    clip   = build_clip(device)
    lut, max_label, group_to_name = build_lut(device)

    if args.todo_list:
        with open(args.todo_list) as f:
            stems = [l.strip() for l in f if l.strip()]
        all_ct = [CT_BASE / f'{s}.nii.gz' for s in stems]
    else:
        all_ct = sorted(CT_BASE.glob('*.nii.gz'))

    my_ct = all_ct[args.rank::args.world_size]
    print(f'Rank {args.rank}/{args.world_size} | GPU {args.gpu} | '
          f'{len(my_ct)}/{len(all_ct)} volumes assigned')

    data_dicts = []
    for ct_path in my_ct:
        stem      = ct_path.name.replace('.nii.gz', '')
        seg_path  = SEG_BASE / f'{stem}.nii'
        text_path = TEXT_DIR / f'{stem}.pt'
        if (OUT_DIR / f'{stem}.pt').exists():
            continue
        if not seg_path.exists():
            print(f'  [warn] seg not found: {seg_path}')
            continue
        if not text_path.exists():
            print(f'  [warn] text emb not found: {text_path}')
            continue
        data_dicts.append({'ct': str(ct_path), 'seg': str(seg_path), 'stem': stem})

    print(f'Processing {len(data_dicts)} volumes')

    dataset = Dataset(data=data_dicts, transform=preprocessing_transform)
    loader  = DataLoader(dataset, batch_size=1, num_workers=4,
                         pin_memory=True, collate_fn=list_data_collate)

    skipped = errors = done = 0
    for batch in tqdm(loader, desc=f'rank {args.rank}'):
        stem       = batch['stem'][0]
        ct_tensor  = batch['ct'][0]   # (1, H, W, D)
        seg_tensor = batch['seg'][0]  # (1, H, W, D)
        text_path  = TEXT_DIR / f'{stem}.pt'

        try:
            payload = extract_and_pack(clip, ct_tensor, seg_tensor, text_path, stem,
                                       lut, max_label, group_to_name, device)
        except Exception as e:
            print(f'  [error] extraction {stem}: {e}')
            errors += 1
            continue

        if payload is None:
            print(f'  [skip] no organs found: {stem}')
            skipped += 1
            continue

        torch.save(payload, OUT_DIR / f'{stem}.pt')
        done += 1

    print(f'\nRank {args.rank} finished | done={done}  skipped={skipped}  errors={errors}')
    print(f'Output: {OUT_DIR}')


if __name__ == '__main__':
    main()
