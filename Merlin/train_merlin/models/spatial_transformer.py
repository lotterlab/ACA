import torch
import torch.nn as nn
import torch.nn.functional as F

from ..losses import scan_itc_loss
from .mlp import ProjectionHead


class SpatialTransformerModel(nn.Module):
    """
    ViT-style scan-level contrastive model operating on a spatial feature map.

    Visual pipeline:
        tokens (B, num_tokens, token_in_dim)
        → token_proj: Linear(token_in_dim, hidden_dim)      → (B, num_tokens, hidden_dim)
        + pos_embed:  nn.Parameter(1, num_tokens, hidden_dim)
        prepend CLS:  nn.Parameter(1, 1, hidden_dim)        → (B, num_tokens+1, hidden_dim)
        → TransformerEncoder (norm_first, GELU, batch_first)
        → CLS output [:, 0, :]                              → (B, hidden_dim)
        → visual_proj: ProjectionHead → L2 norm             → (B, proj_out_dim)

    Text pipeline:
        (B, text_dim=512)
        → text_proj: ProjectionHead → L2 norm               → (B, proj_out_dim)

    Loss: scan_itc_loss — symmetric CLIP-style hard-diagonal ITC.
    Returns: (total_loss, {'scan': loss}, sim_i2t, sim_t2i)
    """

    def __init__(
        self,
        num_tokens:      int   = 49,
        token_in_dim:    int   = 2048,
        text_dim:        int   = 512,
        hidden_dim:      int   = 1024,
        num_layers:      int   = 4,
        num_heads:       int   = 8,
        dropout:         float = 0.1,
        proj_hidden_dim: int   = 512,
        proj_out_dim:    int   = 256,
        temp_init:       float = 0.07,
        use_mean_pool:   bool  = False,
    ):
        super().__init__()
        assert hidden_dim % num_heads == 0, \
            f'hidden_dim ({hidden_dim}) must be divisible by num_heads ({num_heads})'

        self.use_mean_pool = use_mean_pool
        self.token_proj = nn.Linear(token_in_dim, hidden_dim)
        self.pos_embed  = nn.Parameter(torch.zeros(1, num_tokens, hidden_dim))
        if not use_mean_pool:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, hidden_dim))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model         = hidden_dim,
            nhead           = num_heads,
            dim_feedforward = hidden_dim * 4,
            dropout         = dropout,
            activation      = 'gelu',
            batch_first     = True,
            norm_first      = True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers          = num_layers,
            enable_nested_tensor = False,
        )

        self.visual_proj = ProjectionHead(hidden_dim, proj_hidden_dim,      proj_out_dim)
        self.text_proj   = ProjectionHead(text_dim,   proj_hidden_dim // 2, proj_out_dim)
        self.temp        = nn.Parameter(torch.tensor(temp_init))

    def _encode_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        """
        Args:
            tokens: (B, num_tokens, token_in_dim)
        Returns:
            (B, hidden_dim)
        """
        B = tokens.shape[0]
        x = self.token_proj(tokens) + self.pos_embed            # (B, num_tokens, hidden_dim)
        if self.use_mean_pool:
            x = self.transformer(x)
            return x.mean(dim=1)                                # (B, hidden_dim)
        cls = self.cls_token.expand(B, -1, -1)                  # (B,  1, hidden_dim)
        x   = torch.cat([cls, x], dim=1)                        # (B, num_tokens+1, hidden_dim)
        x   = self.transformer(x)
        return x[:, 0, :]                                       # (B, hidden_dim)

    def forward(self, batch: dict, device: torch.device) -> tuple:
        """
        Returns:
            (total_loss, organ_losses, sim_i2t, sim_t2i)
            total_loss is None when all scans in batch are normal.
        """
        tokens         = batch['tokens'].to(device)          # (B, 49, 2048)
        text_embedding = batch['text_embedding'].to(device)  # (B, 512)

        self.temp.data.clamp_(0.001, 0.5)

        cls_out    = self._encode_tokens(tokens)                    # (B, hidden_dim)
        img_feats  = self.visual_proj(cls_out)                      # (B, proj_out_dim)
        text_feats = self.text_proj(text_embedding)                 # (B, proj_out_dim)

        loss, li2t, lt2i, sim_i2t, sim_t2i = scan_itc_loss(
            img_feats, text_feats, self.temp,
        )
        if loss is None:
            return None, {}, {}, {}

        return loss, {'scan': loss.detach()}, sim_i2t, sim_t2i

    @torch.no_grad()
    def encode_scan(self, tokens: torch.Tensor) -> torch.Tensor:
        """
        Args:
            tokens: (B, 49, 2048)
        Returns:
            L2-normalised projected visual feature (B, proj_out_dim)
        """
        cls_out = self._encode_tokens(tokens)
        return self.visual_proj(cls_out)

    @torch.no_grad()
    def encode_text(self, text_embedding: torch.Tensor) -> torch.Tensor:
        """Returns projected text feature. (B, proj_out_dim)"""
        return self.text_proj(text_embedding)
