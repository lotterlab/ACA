from pathlib import Path

import torch
from torch.utils.data import Dataset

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
NAME_TO_SLOT = {name: i for i, name in enumerate(ORGAN_NAMES)}
NUM_ORGANS   = len(ORGAN_NAMES)


class CTRATEDataset(Dataset):
    def __init__(self, packed_paths: list[Path], restrict_slots: list[int] | None = None):
        self.packed_paths   = packed_paths
        self.restrict_slots = set(restrict_slots) if restrict_slots is not None else None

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

        return {
            'embeddings':      {i: data['embeddings'][i]  for i in slot_ids},
            'positions':       {i: data['positions'][i]   for i in slot_ids},
            'tokens':          {i: data['tokens'][i]      for i in slot_ids if i in data['tokens']},
            'patch_positions': {i: data['patch_positions'][i] for i in slot_ids if i in data['patch_positions']},
            'text_embeddings': data['text_embeddings'],  # (44, 512)
            'is_normal':       data['is_normal'],        # (44,) bool
            'present':         present,
            'scan_id':         scan_id,
            'patient_id':      scan_id,
        }


def collate_fn(batch: list[dict]) -> dict:
    return {
        'embeddings':      [item['embeddings']      for item in batch],
        'positions':       [item['positions']       for item in batch],
        'tokens':          [item['tokens']          for item in batch],
        'patch_positions': [item['patch_positions'] for item in batch],
        'text_embeddings': torch.stack([item['text_embeddings'] for item in batch]),
        'is_normal':       torch.stack([item['is_normal']       for item in batch]),
        'present':         torch.stack([item['present']         for item in batch]),
        'scan_ids':        [item['scan_id']    for item in batch],
        'patient_ids':     [item['patient_id'] for item in batch],
    }


def build_split_dataset(packed_dir: str, split_file: str,
                        restrict_slots: list[int] | None = None) -> 'CTRATEDataset':
    packed_dir = Path(packed_dir)
    scan_ids   = [l.strip() for l in Path(split_file).read_text().splitlines() if l.strip()]
    paths      = [packed_dir / f'{sid}.pt' for sid in scan_ids]
    return CTRATEDataset(paths, restrict_slots=restrict_slots)
