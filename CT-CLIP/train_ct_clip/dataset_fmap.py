from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

class FmapDataset(Dataset):
    def __init__(self, fmap_dir: Path, report_text_dir: Path, scan_ids: list[str],
                 fmap_filename: str = 'layer4_fmap.npy',
                 pool_to: Optional[Tuple[int, int, int]] = None):
        self.fmap_dir        = Path(fmap_dir)
        self.report_text_dir = Path(report_text_dir)
        self.scan_ids        = scan_ids
        self.fmap_filename   = fmap_filename
        self.pool_to         = pool_to   # e.g. (12, 12, 12) for CT-CLIP fmaps

    def __len__(self) -> int:
        return len(self.scan_ids)

    def __getitem__(self, idx: int) -> dict:
        scan_id = self.scan_ids[idx]

        fmap = np.load(self.fmap_dir / scan_id / self.fmap_filename)  # (C, D, H, W)
        t = torch.from_numpy(fmap)                                     # (C, D, H, W)
        if self.pool_to is not None:
            t = F.adaptive_avg_pool3d(t.unsqueeze(0), self.pool_to).squeeze(0)  # (C, D', H', W')
        t = t.mean(dim=1)                                              # (C, H, W)
        c, h, w = t.shape
        tokens = t.permute(1, 2, 0).reshape(h * w, c)                 # (H*W, C)

        text_data      = torch.load(self.report_text_dir / f'{scan_id}.pt', weights_only=True)
        text_embedding = text_data['text_embedding'].float()   # (512,)

        return {
            'tokens':         tokens,
            'text_embedding': text_embedding,
            'scan_id':        scan_id,
            'patient_id':     scan_id,
        }


def collate_fn(batch: list[dict]) -> dict:
    return {
        'tokens':         torch.stack([b['tokens']         for b in batch]),
        'text_embedding': torch.stack([b['text_embedding'] for b in batch]),
        'scan_ids':       [b['scan_id']    for b in batch],
        'patient_ids':    [b['patient_id'] for b in batch],
    }


def build_fmap_dataset(
    fmap_dir:        str,
    report_text_dir: str,
    split_file:      str,
    fmap_filename:   str = 'layer4_fmap.npy',
    pool_to:         Optional[Tuple[int, int, int]] = None,
) -> FmapDataset:
    fmap_dir        = Path(fmap_dir)
    report_text_dir = Path(report_text_dir)
    scan_ids        = [l.strip() for l in Path(split_file).read_text().splitlines() if l.strip()]

    valid = [
        sid for sid in scan_ids
        if (fmap_dir / sid / fmap_filename).exists()
        and (fmap_dir / sid / fmap_filename).stat().st_size > 3_000_000
        and (report_text_dir / f'{sid}.pt').exists()
    ]
    if len(valid) < len(scan_ids):
        print(f'  [FmapDataset] {len(scan_ids) - len(valid)} scan(s) missing/empty fmap or text — skipped')
    return FmapDataset(fmap_dir, report_text_dir, valid, fmap_filename, pool_to=pool_to)
