import torch
import torch.nn as nn
import torch.nn.functional as F

from ..dataset import NUM_ORGANS, ORGAN_NAMES
from ..losses import organ_itc_loss


class ProjectionHead(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), p=2, dim=-1)


class MLPModel(nn.Module):
    """
    Baseline: project pre-computed mean organ embeddings into contrastive space.

    Visual: (2048,) Merlin I3ResNet mean embedding → ProjectionHead → (proj_out_dim,)
    Text:   (512,)  Merlin TextEncoder output      → ProjectionHead → (proj_out_dim,)
    Loss:   organ_itc_loss (symmetric cross-entropy with soft targets)
    """

    def __init__(
        self,
        vis_in_dim:        int   = 2048,
        text_in_dim:       int   = 512,
        proj_hidden_dim:   int   = 512,
        proj_out_dim:      int   = 256,
        temp_init:         float = 0.07,
        use_normal_normal: bool  = True,
    ):
        super().__init__()
        self.use_normal_normal = use_normal_normal
        self.visual_proj = ProjectionHead(vis_in_dim, proj_hidden_dim, proj_out_dim)
        self.text_proj   = ProjectionHead(text_in_dim, proj_hidden_dim // 2, proj_out_dim)
        self.temp        = nn.Parameter(torch.tensor(temp_init))

    def forward(
        self,
        batch:  dict,
        device: torch.device,
    ) -> tuple:
        """
        Returns:
            (total_loss, organ_losses, organ_i2t, organ_t2i)
            total_loss is None if no active organs in batch.
        """
        embeddings_list      = batch['embeddings']           # list[B] of {slot: (2048,)}
        text_embeddings_batch = batch['text_embeddings'].to(device)  # (B, 44, 512)
        is_normal_batch      = batch['is_normal'].to(device)         # (B, 44)
        present_batch        = batch['present'].to(device)           # (B, 44)
        patient_ids          = batch['patient_ids']                  # list[B]

        self.temp.data.clamp_(0.001, 0.5)

        total_loss   = None
        organ_losses = {}
        organ_i2t    = {}
        organ_t2i    = {}

        for slot in range(NUM_ORGANS):
            idx = present_batch[:, slot].nonzero(as_tuple=True)[0]
            if len(idx) == 0:
                continue

            is_normal_organ = is_normal_batch[idx, slot]
            if is_normal_organ.all():
                continue

            img_feats_raw = torch.stack([
                embeddings_list[b.item()][slot].to(device) for b in idx
            ])  # (N, 2048)

            text_feats_raw = text_embeddings_batch[idx, slot]  # (N, 512)
            img_feats  = self.visual_proj(img_feats_raw)        # (N, proj_out_dim)
            text_feats = self.text_proj(text_feats_raw)         # (N, proj_out_dim)

            pids = [patient_ids[b.item()] for b in idx]

            loss, li2t, lt2i, _, _ = organ_itc_loss(
                img_feats, text_feats, is_normal_organ, self.temp,
                patient_ids=pids,
                use_normal_normal=self.use_normal_normal,
            )
            if loss is None:
                continue

            organ_name = ORGAN_NAMES[slot]
            organ_losses[organ_name] = loss.detach()
            organ_i2t[organ_name]    = li2t.detach()
            organ_t2i[organ_name]    = lt2i.detach()
            total_loss = loss if total_loss is None else total_loss + loss

        return total_loss, organ_losses, organ_i2t, organ_t2i
