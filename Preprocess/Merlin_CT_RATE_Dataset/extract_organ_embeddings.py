import os
import sys
import warnings
import argparse
import functools
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd

from monai.data import Dataset, DataLoader, list_data_collate
from monai.transforms import (
    Compose, LoadImaged, Orientationd,
    Spacingd, ScaleIntensityRanged, SpatialPadd, CenterSpatialCropd,
    EnsureTyped,
)

sys.path.insert(0, str(Path(__file__).parent.parent))
from organ_position import compute_centroids, compute_position_embeddings, compute_patch_position_embeddings

from merlin.models.build import ImageEncoder
from merlin.utils import download_file

warnings.filterwarnings("ignore")
print = functools.partial(print, flush=True)

parser = argparse.ArgumentParser()
parser.add_argument("--gpu",        type=int,  default=0)
parser.add_argument("--rank",       type=int,  default=0)
parser.add_argument("--world_size", type=int,  default=1)
parser.add_argument("--todo_list",  type=str,  default=None)
parser.add_argument("--split",      type=str,  default="train", choices=["train", "valid"])
args = parser.parse_args()

device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}  (rank {args.rank}/{args.world_size})")

REPO_ID         = "stanfordmimi/Merlin"
CHECKPOINT_NAME = "i3_resnet_clinical_longformer_best_clip_04-02-2024_23-21-36_epoch_99.pt"
MERLIN_ROOT     = Path('/path/to/merlin/repo')
LOCAL_CKPT_DIR  = str(MERLIN_ROOT / "merlin" / "models" / "checkpoints")
checkpoint_path = os.path.join(LOCAL_CKPT_DIR, CHECKPOINT_NAME)

if not os.path.exists(checkpoint_path):
    download_file(repo_id=REPO_ID, filename=CHECKPOINT_NAME, local_dir=LOCAL_CKPT_DIR)

image_encoder = ImageEncoder(ImageEmbedding=False, PhenotypeCls=False, FiveYearPred=False)
state_dict    = torch.load(checkpoint_path, map_location="cpu")
image_encoder.load_state_dict(
    {k.replace("encode_image.", ""): v for k, v in state_dict.items()
     if k.startswith("encode_image.")}, strict=True)
print("✓ Checkpoint loaded")


class MultiScaleI3ResNet(torch.nn.Module):
    def __init__(self, i3_resnet):
        super().__init__()
        self.stem   = torch.nn.Sequential(i3_resnet.conv1, i3_resnet.bn1,
                                          i3_resnet.relu, i3_resnet.maxpool)
        self.layer1 = i3_resnet.layer1
        self.layer2 = i3_resnet.layer2
        self.layer3 = i3_resnet.layer3
        self.layer4 = i3_resnet.layer4

    def forward(self, x):
        x  = self.stem(x)
        f1 = self.layer1(x)
        f2 = self.layer2(f1)
        f3 = self.layer3(f2)          # (B, 1024, 20, 14, 14)
        f4 = self.layer4(f3)          # (B, 2048, 10,  7,  7)
        target = f4.shape[2:]
        f1 = F.adaptive_avg_pool3d(f1, target)
        f2 = F.adaptive_avg_pool3d(f2, target)
        f3_pooled = F.adaptive_avg_pool3d(f3, target)
        return [f1, f2, f3_pooled, f4], f3, f4


ms_encoder = MultiScaleI3ResNet(image_encoder.i3_resnet).to(device)
ms_encoder.eval()
print("✓ MultiScaleI3ResNet ready")

STAGE_DIMS   = [256, 512, 1024, 2048]
TOTAL_DIM    = sum(STAGE_DIMS)  # 3840
PATCH_KERNEL = (16, 32, 32)

conversion_path = str(Path(__file__).parent.parent / 'conversion.csv')
df              = pd.read_csv(conversion_path)
label_to_group  = dict(zip(df['Index'], df['grouping_index']))
group_to_name   = {int(r['grouping_index']): r['grouping_name'] for _, r in df.iterrows()}
max_label       = int(df['Index'].max())
lut             = torch.zeros(max_label + 1, dtype=torch.int32, device=device)
for ts_label, group_idx in label_to_group.items():
    lut[ts_label] = group_idx
NUM_GROUPS = len(group_to_name)
print(f"✓ Organ grouping map loaded ({NUM_GROUPS} groups)")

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
NAME_TO_SLOT = {name: slot for slot, name in enumerate(ORGAN_NAMES)}

CTRATE_DATASET = Path("/path/to/ctrate/dataset")
SPLIT        = args.split
CT_BASE      = CTRATE_DATASET / f"{SPLIT}_fixed"
SEG_BASE     = CTRATE_DATASET / f"ts_seg/ts_total/{SPLIT}_fixed"
TEXT_EMB_DIR = CTRATE_DATASET / f"{SPLIT}_fixed_merlin_text_embeddings"
PACKED_OUT   = CTRATE_DATASET / f"{SPLIT}_fixed_merlin_packed"
FMAP_OUT     = CTRATE_DATASET / f"{SPLIT}_fixed_merlin_fmaps"

BATCH_SIZE   = 4
NUM_WORKERS  = 4
SAVE_WORKERS = 4

PACKED_OUT.mkdir(parents=True, exist_ok=True)
FMAP_OUT.mkdir(parents=True, exist_ok=True)
save_executor = ThreadPoolExecutor(max_workers=SAVE_WORKERS)

preprocessing_transform = Compose([
    LoadImaged(keys=["ct", "seg"], image_only=True, ensure_channel_first=True),
    Orientationd(keys=["ct", "seg"], axcodes="RAS"),
    Spacingd(keys=["ct"],  pixdim=(1.5, 1.5, 3), mode="bilinear"),
    Spacingd(keys=["seg"], pixdim=(1.5, 1.5, 3), mode="nearest"),
    ScaleIntensityRanged(keys=["ct"], a_min=-1000, a_max=1000, b_min=0.0, b_max=1.0, clip=True),
    SpatialPadd(keys=["ct", "seg"], spatial_size=[224, 224, 160]),
    CenterSpatialCropd(keys=["ct", "seg"], roi_size=[224, 224, 160]),
    EnsureTyped(keys=["ct"],  dtype=torch.float32),
    EnsureTyped(keys=["seg"], dtype=torch.int32),
])


def extract_features_ms(ct_batch):
    x = ct_batch.permute(0, 1, 4, 2, 3)   # (B, 1, D, H, W)
    x = torch.cat((x, x, x), dim=1)        # (B, 3, D, H, W)
    with torch.no_grad(), torch.cuda.amp.autocast(dtype=torch.float16):
        pooled_fmaps, f3_native, f4_native = ms_encoder(x)
    return pooled_fmaps, f3_native, f4_native


def extract_and_pack(ms_feature_maps, seg_tensor, stem):
    seg_dhw = seg_tensor.squeeze(0).permute(2, 0, 1)
    seg_vol = lut[seg_dhw.clamp(0, max_label).long()]

    valid_organ_ids = torch.unique(seg_vol[seg_vol > 0])
    if not valid_organ_ids.numel():
        return {}

    text_path = TEXT_EMB_DIR / f"{stem}.pt"
    if not text_path.exists():
        print(f"  WARNING: no text embedding for {stem}, skipping")
        return {}
    text_data = torch.load(text_path, weights_only=True)

    centroids      = compute_centroids(seg_vol)
    pos_embeddings = compute_position_embeddings(centroids, NUM_GROUPS, vol_shape=(160, 224, 224))

    ms_spatial = [fm.permute(1, 2, 3, 0) for fm in ms_feature_maps]  # 4 × (10, 7, 7, C_i)
    f4_spatial = ms_spatial[-1]   # (10, 7, 7, 2048)

    embeddings_t = torch.zeros(NUM_ORGANS, 2048,        dtype=torch.float32)
    positions_t  = torch.zeros(NUM_ORGANS, NUM_ORGANS,  dtype=torch.float32)
    present_t    = torch.zeros(NUM_ORGANS,              dtype=torch.bool)
    ms_tokens_d  = {}
    patch_pos_d  = {}

    patch_counts = {}
    for organ_id in valid_organ_ids:
        organ_id_int = organ_id.item()
        organ_name   = group_to_name.get(organ_id_int, f"group_{organ_id_int}")
        slot         = NAME_TO_SLOT.get(organ_name)
        if slot is None:
            continue

        organ_binary   = (seg_vol == organ_id).float()
        organ_presence = F.max_pool3d(
            organ_binary.unsqueeze(0).unsqueeze(0),
            kernel_size=PATCH_KERNEL, stride=PATCH_KERNEL, padding=0,
        ).squeeze()  # (10, 7, 7)

        organ_mask = organ_presence > 0
        n_patches  = organ_mask.sum().item()
        if n_patches == 0:
            continue

        patch_pos_np = compute_patch_position_embeddings(organ_mask)
        organ_tokens = f4_spatial[organ_mask]                          # (N, 2048)
        embedding    = F.normalize(organ_tokens.mean(dim=0), p=2, dim=0)  # (2048,)
        ms_tok       = torch.cat([fm[organ_mask] for fm in ms_spatial], dim=1)  # (N, 3840)

        embeddings_t[slot] = embedding.cpu().float()
        if organ_id_int in pos_embeddings:
            positions_t[slot] = torch.from_numpy(pos_embeddings[organ_id_int].astype(np.float32))
        ms_tokens_d[slot] = ms_tok.cpu().float()
        patch_pos_d[slot] = torch.from_numpy(patch_pos_np.astype(np.float32))
        present_t[slot]   = True
        patch_counts[organ_id_int] = n_patches

    if not present_t.any():
        return {}

    payload = {
        'embeddings':      embeddings_t,       # (44, 2048)
        'positions':       positions_t,        # (44, 44)
        'present':         present_t,          # (44,)
        'ms_tokens':       ms_tokens_d,        # {slot: (N, 3840)}
        'patch_positions': patch_pos_d,        # {slot: (N, N)}
        'text_embeddings': text_data['text_embeddings'],  # (44, 512)
        'is_normal':       text_data['is_normal'],        # (44,)
    }
    save_executor.submit(torch.save, payload, PACKED_OUT / f"{stem}.pt")
    return patch_counts


grp_patch_sum  = defaultdict(float)
grp_patch_vols = defaultdict(int)

if args.todo_list:
    with open(args.todo_list) as f:
        rels = [l.strip() for l in f if l.strip()]
    all_ct_paths = [CT_BASE / r for r in rels]
else:
    all_ct_paths = sorted(CT_BASE.glob("**/*.nii.gz"))

ct_paths = all_ct_paths[args.rank::args.world_size]
print(f"\nFound {len(ct_paths)} volumes assigned to rank {args.rank}")

data_dicts = []
for i, ct_path in enumerate(ct_paths):
    rel      = ct_path.relative_to(CT_BASE)
    seg_path = SEG_BASE / rel
    stem     = ct_path.name.replace('.nii.gz', '')
    if (PACKED_OUT / f"{stem}.pt").exists() and (FMAP_OUT / stem / "layer4_fmap.npy").exists():
        print(f"[{i+1}/{len(ct_paths)}] Skipping {rel} (already done)")
        continue
    if not seg_path.exists():
        print(f"[{i+1}/{len(ct_paths)}] WARNING: no seg for {rel}, skipping")
        continue
    data_dicts.append({"ct": str(ct_path), "seg": str(seg_path), "stem": stem})

print(f"\nProcessing {len(data_dicts)} volumes")

dataset = Dataset(data=data_dicts, transform=preprocessing_transform)
loader  = DataLoader(dataset, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS,
                     pin_memory=True, collate_fn=list_data_collate)

for batch_idx, batch in enumerate(loader):
    ct_gpu  = batch["ct"].to(device)   # (B, 1, 224, 224, 160)
    seg_gpu = batch["seg"].to(device)  # (B, 1, 224, 224, 160)
    stems   = batch["stem"]
    print(f"\n[Batch {batch_idx+1}/{len(loader)}] {len(stems)} volumes ...")

    pooled_fmaps, f3_native, f4_native = extract_features_ms(ct_gpu)

    for j in range(len(stems)):
        stem = stems[j]
        print(f"  Extracting {stem} ...")
        vol_fmaps = [fm[j] for fm in pooled_fmaps]

        if not (PACKED_OUT / f"{stem}.pt").exists():
            patch_counts = extract_and_pack(vol_fmaps, seg_gpu[j], stem)
            for organ_id_int, n_patches in patch_counts.items():
                grp_patch_sum[organ_id_int]  += n_patches
                grp_patch_vols[organ_id_int] += 1

        fmap_dir = FMAP_OUT / stem
        if not (fmap_dir / "layer4_fmap.npy").exists():
            fmap_dir.mkdir(parents=True, exist_ok=True)
            save_executor.submit(np.save, fmap_dir / "layer3_fmap.npy",
                                 f3_native[j].cpu().float().numpy())  # (1024, 20, 14, 14)
            save_executor.submit(np.save, fmap_dir / "layer4_fmap.npy",
                                 f4_native[j].cpu().float().numpy())  # (2048, 10, 7, 7)

        print(f"  ✓ Queued {stem}")

    del ct_gpu, seg_gpu, pooled_fmaps, f3_native, f4_native
    torch.cuda.empty_cache()

save_executor.shutdown(wait=True)
print("✓ All saves complete")

patch_rows = []
for g, n_vols in sorted(grp_patch_vols.items(),
                        key=lambda kv: grp_patch_sum[kv[0]] / kv[1], reverse=True):
    patch_rows.append({'group_id': g, 'group_name': group_to_name.get(g, f"group_{g}"),
                       'avg_patches': round(grp_patch_sum[g] / n_vols, 2), 'volumes': n_vols})
patch_df = pd.DataFrame(patch_rows)
csv_name = f'avg_patches_per_group_rank{args.rank}.csv'
patch_df.to_csv(PACKED_OUT / csv_name, index=False)
print(f"✓ Summary saved to {PACKED_OUT / csv_name}")
