from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..dataset import NUM_ORGANS, ORGAN_NAMES
from ..losses import organ_itc_loss, scan_itc_loss
from .inter_organ_transformer import InterOrganTransformer
from .mlp import ProjectionHead


class ACAModel(nn.Module):
    """
    Inter-anatomy transformer adapting frozen CT foundation model embeddings.

    Uses pre-computed per-organ mean embeddings (batch['embeddings']).
    An InterOrganTransformer contextualizes embeddings across all present anatomies.
    Aligned via organ_itc_loss (L_anatomy) and optionally scan_itc_loss (L_scan).
    """

    def __init__(
        self,
        # Visual input dim (e.g. 2048 for Merlin I3ResNet)
        vis_in_dim:              int   = 2048,
        # Text encoder output dim
        text_in_dim:             int   = 512,
        # Inter-organ transformer
        inter_hidden_dim:        int   = 1024,
        inter_out_dim:           int   = 1024,
        inter_num_layers:        int   = 2,
        inter_num_heads:         int   = 4,
        inter_dropout:           float = 0.1,
        inter_use_slot_embed:    bool  = True,
        # Projection heads
        proj_hidden_dim:         int   = 512,
        proj_out_dim:            int   = 256,
        temp_init:               float = 0.07,
        # Scan-level report loss (L_scan)
        use_report_mean_loss:    bool  = False,
        report_mean_shared_text: bool  = False,
        # Soft target options
        use_normal_normal:       bool  = True,
        # Skip per-organ ITC loss (report-only ablation)
        skip_organ_loss:         bool  = False,
    ):
        super().__init__()
        self.use_normal_normal    = use_normal_normal
        self.skip_organ_loss      = skip_organ_loss

        self.transformer = InterOrganTransformer(
            in_dim         = vis_in_dim,
            hidden_dim     = inter_hidden_dim,
            out_dim        = inter_out_dim,
            num_layers     = inter_num_layers,
            heads          = inter_num_heads,
            dropout        = inter_dropout,
            use_slot_embed = inter_use_slot_embed,
            num_slots      = NUM_ORGANS,
        )
        self.visual_proj = ProjectionHead(inter_out_dim, proj_hidden_dim,      proj_out_dim)
        self.text_proj   = ProjectionHead(text_in_dim,   proj_hidden_dim // 2, proj_out_dim)
        self.temp        = nn.Parameter(torch.tensor(temp_init))

        self.use_report_mean_loss    = use_report_mean_loss
        self.report_mean_shared_text = report_mean_shared_text
        if use_report_mean_loss:
            self.temp_scan = nn.Parameter(torch.tensor(temp_init))
            if not report_mean_shared_text:
                self.report_text_proj = ProjectionHead(text_in_dim, proj_hidden_dim // 2, proj_out_dim)

    def _build_embs_mean(
        self,
        b: int,
        embeddings_list: list,
        positions_list:  list,
        device: torch.device,
    ):
        embs_dict = embeddings_list[b]
        pos_dict  = positions_list[b]
        if not embs_dict:
            return None, None, None
        slots = sorted(embs_dict.keys())
        embs  = torch.stack([embs_dict[s].to(device) for s in slots])
        pos   = torch.stack([pos_dict[s].to(device)  for s in slots])
        return embs, pos, slots

    def forward(self, batch: dict, device: torch.device) -> tuple:
        """
        Returns:
            (total_loss, organ_losses, organ_i2t, organ_t2i)
            total_loss is None if no active organs in batch.
        """
        embeddings_list = batch['embeddings']
        positions_list  = batch['positions']
        text_embeddings = batch['text_embeddings'].to(device)
        is_normal_batch = batch['is_normal'].to(device)
        patient_ids     = batch['patient_ids']

        self.temp.data.clamp_(0.001, 0.5)

        B = len(embeddings_list)

        organ_embs_list: list            = []
        pos_list:        list            = []
        slots_list:      list            = []
        slot_to_entries: dict[int, list] = defaultdict(list)
        valid_b_indices: list[int]       = []

        for b in range(B):
            embs, pos, slots = self._build_embs_mean(
                b, embeddings_list, positions_list, device)
            if embs is None:
                continue
            valid_b_indices.append(b)
            t_idx = len(organ_embs_list)
            organ_embs_list.append(embs)
            pos_list.append(pos)
            slots_list.append(torch.tensor(slots, dtype=torch.long, device=device))
            for local_idx, slot in enumerate(slots):
                slot_to_entries[slot].append((t_idx, local_idx, b))

        if not organ_embs_list:
            return None, {}, {}, {}

        post_transformer_embs = self.transformer.forward_batch(
            organ_embs_list, pos_list, slots_list)

        total_loss   = None
        organ_losses = {}
        organ_i2t    = {}
        organ_t2i    = {}

        if not self.skip_organ_loss:
            for slot in range(NUM_ORGANS):
                entries = slot_to_entries.get(slot)
                if not entries:
                    continue

                orig_b_idxs     = [bi for _, _, bi in entries]
                is_normal_organ = is_normal_batch[orig_b_idxs, slot]

                if is_normal_organ.all():
                    continue

                img_feats_raw  = torch.stack([
                    post_transformer_embs[ti][li] for ti, li, _ in entries
                ])
                text_feats_raw = text_embeddings[orig_b_idxs, slot]

                img_feats  = self.visual_proj(img_feats_raw)
                text_feats = self.text_proj(text_feats_raw)
                pids       = [patient_ids[bi] for _, _, bi in entries]

                loss, li2t, lt2i, _, _ = organ_itc_loss(
                    img_feats, text_feats, is_normal_organ, self.temp,
                    patient_ids=pids,
                    use_normal_normal=self.use_normal_normal,
                )
                if loss is None:
                    continue

                organ_name               = ORGAN_NAMES[slot]
                organ_losses[organ_name] = loss.detach()
                organ_i2t[organ_name]    = li2t.detach()
                organ_t2i[organ_name]    = lt2i.detach()
                total_loss               = loss if total_loss is None else total_loss + loss

        if self.use_report_mean_loss:
            self.temp_scan.data.clamp_(0.001, 0.5)
            mean_scan_feats = torch.stack([
                F.normalize(self.visual_proj(post_transformer_embs[ti]).mean(0), dim=0)
                for ti in range(len(post_transformer_embs))
            ])                                                                  # (B_valid, proj_out_dim)
            report_embs  = batch['report_text_embeddings'].to(device)          # (B, 512)
            valid_report = report_embs[valid_b_indices]                        # (B_valid, 512)
            text_proj    = self.text_proj if self.report_mean_shared_text else self.report_text_proj
            report_feats = text_proj(valid_report)                             # (B_valid, proj_out_dim)
            scan_loss, _, _, _, _ = scan_itc_loss(mean_scan_feats, report_feats, self.temp_scan)
            if scan_loss is not None:
                organ_losses['__scan__'] = scan_loss.detach()
                total_loss = total_loss + scan_loss if total_loss is not None else scan_loss

        return total_loss, organ_losses, organ_i2t, organ_t2i
