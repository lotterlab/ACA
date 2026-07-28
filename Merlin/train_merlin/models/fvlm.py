import torch
import torch.nn as nn
import torch.nn.functional as F

from ..dataset import NUM_ORGANS, ORGAN_NAMES
from ..losses import organ_itc_loss


class FVLMModel(nn.Module):
    """
    fVLM-style contrastive alignment using Merlin ms_tokens.

    Per organ, a learnable query token attends (cross-attention) to the organ's
    patch tokens (N, ms_input_dim) projected to vision_width, producing a single
    (vision_width,) feature that is then projected to contrastive space via
    per-organ linear heads.

    Visual: ms_tokens[slot] (N, 3840) → token_proj → (N, vision_width)
            → cross-attn with query_tokens[slot] → (vision_width,)
            → vision_projs[slot] → L2 norm → (embed_dim,)
    Text:   (512,) → text_proj → L2 norm → (embed_dim,)
    Loss:   organ_itc_loss per active organ.
    """

    def __init__(
        self,
        ms_input_dim:      int   = 3840,
        vision_width:      int   = 1024,
        embed_dim:         int   = 256,
        text_dim:          int   = 512,
        num_heads:         int   = 4,
        attn_dropout:      float = 0.1,
        temp_init:         float = 0.07,
        use_normal_normal: bool  = True,
    ):
        super().__init__()
        self.vision_width      = vision_width
        self.use_normal_normal = use_normal_normal

        self.token_proj = nn.Linear(ms_input_dim, vision_width)

        self.query_tokens = nn.Parameter(torch.zeros(NUM_ORGANS, vision_width))

        self.attention = nn.MultiheadAttention(
            embed_dim   = vision_width,
            num_heads   = num_heads,
            dropout     = attn_dropout,
            batch_first = True,
        )

        self.vision_projs = nn.ModuleList([
            nn.Linear(vision_width, embed_dim) for _ in range(NUM_ORGANS)
        ])

        self.text_proj = nn.Linear(text_dim, embed_dim)

        self.temp = nn.Parameter(torch.tensor(temp_init))

    def _roi_feature(self, tokens: torch.Tensor, slot: int) -> torch.Tensor:
        """Cross-attend query_tokens[slot] over patch tokens. Returns (vision_width,)."""
        query = self.query_tokens[slot].view(1, 1, -1)
        key   = value = tokens.unsqueeze(0)
        out, _ = self.attention(query, key, value)
        return out.squeeze(0).squeeze(0)

    def forward(self, batch: dict, device: torch.device) -> tuple:
        """
        Returns:
            (total_loss, organ_losses, organ_i2t, organ_t2i)
            total_loss is None if no active organs in batch.
        """
        text_embeddings = batch['text_embeddings'].to(device)
        is_normal_batch = batch['is_normal'].to(device)
        present_batch   = batch['present'].to(device)
        patient_ids     = batch['patient_ids']

        ms_tokens_list = [
            {slot: t.to(device) for slot, t in sample.items()}
            for sample in batch['ms_tokens']
        ]

        self.temp.data.clamp_(0.001, 0.5)

        abnormal_present   = (~is_normal_batch) & present_batch
        active_organ_slots = torch.where(abnormal_present.sum(0) > 0)[0]

        total_loss   = None
        organ_losses = {}
        organ_i2t    = {}
        organ_t2i    = {}

        for organ_slot_t in active_organ_slots:
            slot       = organ_slot_t.item()
            organ_name = ORGAN_NAMES[slot]

            present_idxs = [
                b for b in range(len(ms_tokens_list))
                if present_batch[b, slot] and slot in ms_tokens_list[b]
            ]
            if not present_idxs:
                continue

            img_feats = []
            for b in present_idxs:
                tokens = self.token_proj(ms_tokens_list[b][slot])
                feat   = self._roi_feature(tokens, slot)
                feat   = self.vision_projs[slot](feat)
                img_feats.append(F.normalize(feat, dim=-1))
            img_feats = torch.stack(img_feats)

            text_feats = F.normalize(
                self.text_proj(text_embeddings[present_idxs, slot]), dim=-1
            )

            is_normal_organ = is_normal_batch[present_idxs, slot]
            pids = [patient_ids[b] for b in present_idxs]

            loss, li2t, lt2i, _, _ = organ_itc_loss(
                img_feats, text_feats, is_normal_organ, self.temp,
                patient_ids=pids,
                use_normal_normal=self.use_normal_normal,
            )
            if loss is None:
                continue

            organ_losses[organ_name] = loss.detach()
            organ_i2t[organ_name]    = li2t.detach()
            organ_t2i[organ_name]    = lt2i.detach()
            total_loss = loss if total_loss is None else total_loss + loss

        return total_loss, organ_losses, organ_i2t, organ_t2i

    @torch.no_grad()
    def encode_organ(self, ms_tokens: torch.Tensor, organ_slot: int) -> torch.Tensor:
        """Returns L2-normalised projected visual feature. (embed_dim,)"""
        tokens = self.token_proj(ms_tokens)
        feat   = self._roi_feature(tokens, organ_slot)
        feat   = self.vision_projs[organ_slot](feat)
        return F.normalize(feat, dim=-1)

    @torch.no_grad()
    def encode_text(self, text_embedding: torch.Tensor) -> torch.Tensor:
        """Returns L2-normalised projected text feature."""
        return F.normalize(self.text_proj(text_embedding), dim=-1)
