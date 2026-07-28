from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

class FmapDataset(Dataset):
    def __init__(self, fmap_dir: Path, report_text_dir: Path, scan_ids: list[str],
                 fmap_filename: str = 'layer4_fmap.npy'):
        self.fmap_dir        = Path(fmap_dir)
        self.report_text_dir = Path(report_text_dir)
        self.scan_ids        = scan_ids
        self.fmap_filename   = fmap_filename

    def __len__(self) -> int:
        return len(self.scan_ids)

    def __getitem__(self, idx: int) -> dict:
        scan_id = self.scan_ids[idx]

        fmap = np.load(self.fmap_dir / scan_id / self.fmap_filename)  # (C, D, H, W)
        t = torch.from_numpy(fmap).mean(dim=1)                        # (C, H, W)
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
) -> FmapDataset:
    fmap_dir        = Path(fmap_dir)
    report_text_dir = Path(report_text_dir)
    scan_ids        = [l.strip() for l in Path(split_file).read_text().splitlines() if l.strip()]

    valid = [
        sid for sid in scan_ids
        if (fmap_dir / sid / fmap_filename).exists()
        and (report_text_dir / f'{sid}.pt').exists()
    ]
    if len(valid) < len(scan_ids):
        print(f'  [FmapDataset] {len(scan_ids) - len(valid)} scan(s) missing fmap or text — skipped')
    return FmapDataset(fmap_dir, report_text_dir, valid, fmap_filename)
