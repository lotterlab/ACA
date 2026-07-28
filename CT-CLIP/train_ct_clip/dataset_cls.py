from pathlib import Path

import torch
from torch.utils.data import Dataset

from .dataset import ORGAN_NAMES, NAME_TO_SLOT, NUM_ORGANS, collate_fn as organ_collate_fn


class CTRATECLSDataset(Dataset):
    """
    Same packed .pt files as CTRATEDataset, plus the full-report text embedding from
    report_text_dir/{scan_id}.pt for scan-level contrastive loss.

    Scans without a report embedding file are skipped at build time.
    """

    def __init__(self, packed_paths: list[Path], report_text_dir: Path,
                 restrict_slots: list[int] | None = None):
        self.packed_paths    = packed_paths
        self.report_text_dir = Path(report_text_dir)
        self.restrict_slots  = set(restrict_slots) if restrict_slots is not None else None

    def __len__(self):
        return len(self.packed_paths)

    def __getitem__(self, idx: int) -> dict:
        path    = self.packed_paths[idx]
        scan_id = path.stem
        data    = torch.load(path, weights_only=False)

        present  = data['present']
        slot_ids = present.nonzero(as_tuple=True)[0].tolist()
        if self.restrict_slots is not None:
            slot_ids = [s for s in slot_ids if s in self.restrict_slots]

        report = torch.load(
            self.report_text_dir / f'{scan_id}.pt', weights_only=True)

        return {
            'embeddings':            {i: data['embeddings'][i] for i in slot_ids},
            'positions':             {i: data['positions'][i]  for i in slot_ids},
            'tokens':                {i: data['tokens'][i]     for i in slot_ids if i in data['tokens']},
            'patch_positions':       {i: data['patch_positions'][i] for i in slot_ids if i in data['patch_positions']},
            'text_embeddings':       data['text_embeddings'],       # (44, 512)
            'is_normal':             data['is_normal'],             # (44,) bool
            'present':               present,
            'report_text_embedding': report['text_embedding'].float(),  # (512,)
            'scan_id':               scan_id,
            'patient_id':            scan_id,
        }


def collate_fn(batch: list[dict]) -> dict:
    base = organ_collate_fn(batch)
    base['report_text_embeddings'] = torch.stack(
        [item['report_text_embedding'] for item in batch])
    return base


def build_cls_dataset(
    packed_dir:      str,
    report_text_dir: str,
    split_file:      str,
    restrict_slots:  list[int] | None = None,
) -> CTRATECLSDataset:
    packed_dir      = Path(packed_dir)
    report_text_dir = Path(report_text_dir)
    scan_ids = [l.strip() for l in Path(split_file).read_text().splitlines() if l.strip()]

    valid_paths = [
        packed_dir / f'{sid}.pt'
        for sid in scan_ids
        if (packed_dir / f'{sid}.pt').exists()
        and (report_text_dir / f'{sid}.pt').exists()
    ]
    n_skipped = len(scan_ids) - len(valid_paths)
    if n_skipped:
        print(f'  [CTRATECLSDataset] {n_skipped} scan(s) missing packed or report embedding — skipped')
    return CTRATECLSDataset(valid_paths, report_text_dir, restrict_slots=restrict_slots)
