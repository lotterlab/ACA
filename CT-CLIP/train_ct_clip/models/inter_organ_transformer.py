import torch
import torch.nn as nn


class InterOrganTransformer(nn.Module):
    """
    Transformer-based inter-organ aggregation for a batch of CT scans.

    Each organ receives positional information via (1) a projection of its 44-dim
    distance vector and (2) an optional learnable slot embedding.

    Args:
        in_dim         : input organ embedding dimension
        hidden_dim     : transformer d_model; linear projection added if != in_dim
        out_dim        : per-organ output dimension after transformer (unused internally,
                         kept for downstream projection compatibility)
        num_layers     : TransformerEncoderLayer blocks
        heads          : attention heads (must divide hidden_dim)
        dropout        : dropout rate in transformer and after positional encoding
        use_slot_embed : add learnable nn.Embedding(num_slots, hidden_dim) by slot index
        num_slots      : number of organ slots (44)
    """

    def __init__(
        self,
        in_dim:         int   = 2048,
        hidden_dim:     int   = 1024,
        out_dim:        int   = 1024,
        num_layers:     int   = 2,
        heads:          int   = 4,
        dropout:        float = 0.1,
        use_slot_embed: bool  = True,
        num_slots:      int   = 44,
    ):
        super().__init__()
        assert hidden_dim % heads == 0, \
            f"hidden_dim ({hidden_dim}) must be divisible by heads ({heads})"

        self.hidden_dim = hidden_dim
        self.out_dim    = out_dim
        self.num_heads  = heads

        self.input_proj = (
            nn.Linear(in_dim, hidden_dim, bias=False)
            if in_dim != hidden_dim else nn.Identity()
        )

        self.pos_proj = nn.Sequential(
            nn.Linear(num_slots, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )

        self.slot_embed = (
            nn.Embedding(num_slots, hidden_dim) if use_slot_embed else None
        )

        self.pos_drop = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )

    def forward_batch(
        self,
        organ_embs_list:  list[torch.Tensor],
        positions_list:   list[torch.Tensor],
        organ_slots_list: list[torch.Tensor],
    ) -> list[torch.Tensor]:
        """
        Process a batch of scans with variable organ counts.

        Args:
            organ_embs_list  : list[B] of (N_i, in_dim)
            positions_list   : list[B] of (N_i, 44)  — per-organ distance vectors
            organ_slots_list : list[B] of (N_i,) long — slot indices 0–43

        Returns:
            post_transformer_organ_embs : list[B] of (N_i, hidden_dim)
        """
        B       = len(organ_embs_list)
        lengths = [e.shape[0] for e in organ_embs_list]
        N_max   = max(lengths)
        device  = organ_embs_list[0].device

        projected = [self.input_proj(e) for e in organ_embs_list]

        encoded = []
        for embs, positions, organ_slots in zip(projected, positions_list, organ_slots_list):
            pe = self.pos_proj(positions)
            if self.slot_embed is not None:
                pe = pe + self.slot_embed(organ_slots)
            encoded.append(self.pos_drop(embs + pe))

        padded = torch.zeros(B, N_max, self.hidden_dim, device=device)
        for i, (seq, L) in enumerate(zip(encoded, lengths)):
            padded[i, :L] = seq

        pad_mask = torch.ones(B, N_max, dtype=torch.bool, device=device)
        for i, L in enumerate(lengths):
            pad_mask[i, :L] = False

        x_out = self.transformer(padded, src_key_padding_mask=pad_mask)

        return [x_out[i, :L] for i, L in enumerate(lengths)]
