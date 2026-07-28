import torch
from torch.utils.data import Dataset
from pathlib import Path

from .dataset import collate_fn as organ_collate_fn


class MerlinCLSDataset(Dataset):
    """
    Same packed .pt files as MerlinDataset, plus the full-report text embedding from
    merlin_report_text_embeddings/{scan_id}.pt for scan-level CLS contrastive loss.

    Scans without a report embedding file are skipped at build time.
    """

    def __init__(self, packed_paths: list[Path], report_text_dir: Path):
        self.packed_paths    = packed_paths
        self.report_text_dir = Path(report_text_dir)

    def __len__(self):
        return len(self.packed_paths)

    def __getitem__(self, idx: int) -> dict:
        path    = self.packed_paths[idx]
        scan_id = path.stem
        data    = torch.load(path, weights_only=False)

        present  = data['present']
        slot_ids = present.nonzero(as_tuple=True)[0].tolist()

        report = torch.load(
            self.report_text_dir / f'{scan_id}.pt', weights_only=True)

        return {
            'embeddings':           {i: data['embeddings'][i] for i in slot_ids},
            'positions':            {i: data['positions'][i]   for i in slot_ids},
            'ms_tokens':            {i: data['ms_tokens'][i]   for i in slot_ids if i in data['ms_tokens']},
            'patch_positions':      {i: data['patch_positions'][i] for i in slot_ids if i in data['patch_positions']},
            'text_embeddings':      data['text_embeddings'],       # (44, 512)
            'is_normal':            data['is_normal'],             # (44,) bool
            'present':              present,
            'report_text_embedding': report['text_embedding'].float(),  # (512,)
            'scan_id':              scan_id,
            'patient_id':           scan_id,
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
) -> MerlinCLSDataset:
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
        print(f'  [CLSDataset] {n_skipped} scan(s) missing packed or report embedding — skipped')
    return MerlinCLSDataset(valid_paths, report_text_dir)
