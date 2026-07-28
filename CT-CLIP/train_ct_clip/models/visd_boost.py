import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from ..dataset import NUM_ORGANS, ORGAN_NAMES
from ..losses import organ_itc_loss


class _FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )
    def forward(self, x):
        return self.net(x)


class _Attention(nn.Module):
    def __init__(self, dim, heads=8, dim_head=64, dropout=0.):
        super().__init__()
        inner_dim = dim_head * heads
        self.heads = heads
        self.scale  = dim_head ** -0.5
        self.norm   = nn.LayerNorm(dim)
        self.attend = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(dropout)
        self.to_qkv  = nn.Linear(dim, inner_dim * 3, bias=False)
        project_out  = not (heads == 1 and dim_head == dim)
        self.to_out  = nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout)) \
                       if project_out else nn.Identity()

    def forward(self, x):
        x = self.norm(x)
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.heads), qkv)
        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        attn = self.dropout(self.attend(dots))
        out  = torch.matmul(attn, v)
        out  = rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)


class _Transformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout=0.):
        super().__init__()
        self.norm   = nn.LayerNorm(dim)
        self.layers = nn.ModuleList([
            nn.ModuleList([
                _Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout),
                _FeedForward(dim, mlp_dim, dropout=dropout),
            ])
            for _ in range(depth)
        ])

    def forward(self, x):
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x)   + x
        return self.norm(x)


class _ViT_VAE(nn.Module):
    """Token encoder: (B, N, indim) → (B, N, dim)."""
    def __init__(self, indim, dim, depth, heads, mlp_dim, dim_head=64, dropout=0.):
        super().__init__()
        self.input1      = nn.Linear(indim, indim * 2)
        self.input2      = nn.Linear(indim * 2, dim)
        self.transformer = _Transformer(dim, depth, heads, dim_head, mlp_dim, dropout)

    def forward(self, x):
        x = self.input1(x)
        x = self.input2(x)
        return self.transformer(x)


class _ViT_VAE_Decoder(nn.Module):
    """Token decoder: (B, N, dim) → (B, N, indim)."""
    def __init__(self, indim, dim, depth, heads, mlp_dim, dim_head=64, dropout=0.):
        super().__init__()
        self.output1     = nn.Linear(dim, indim * 2)
        self.output2     = nn.Linear(indim * 2, indim)
        self.transformer = _Transformer(dim, depth, heads, dim_head, mlp_dim, dropout)

    def forward(self, x):
        x = self.transformer(x)
        x = self.output1(x)
        return self.output2(x)


class _ExponentialMovingAverage(nn.Module):
    def __init__(self, init_value, decay):
        super().__init__()
        self.decay   = decay
        self.counter = 0
        self.register_buffer('hidden', torch.zeros_like(init_value))

    def forward(self, value):
        self.counter += 1
        self.hidden.sub_((self.hidden - value) * (1 - self.decay))
        return self.hidden / (1 - self.decay ** self.counter)


class _VectorQuantizerEMA(nn.Module):
    """EMA-based VQ layer.

    In inference mode (train_vqvae=False) returns only quantized.
    In training mode (train_vqvae=True) returns (quantized, commitment_loss).
    """
    def __init__(self, embedding_dim, num_embeddings, commitment_cost, decay, epsilon=1e-5):
        super().__init__()
        self.embedding_dim   = embedding_dim
        self.num_embeddings  = num_embeddings
        self.commitment_cost = commitment_cost
        self.epsilon         = epsilon

        embeddings = torch.empty(num_embeddings, embedding_dim)
        nn.init.xavier_uniform_(embeddings)
        self.register_buffer('embeddings', embeddings)
        self.ema_dw           = _ExponentialMovingAverage(self.embeddings, decay)
        self.ema_cluster_size = _ExponentialMovingAverage(
            torch.zeros(num_embeddings), decay)

    def get_code_indices(self, flat_x):
        distances = (
            torch.sum(flat_x ** 2, dim=1, keepdim=True)
            + torch.sum(self.embeddings ** 2, dim=1)
            - 2. * torch.matmul(flat_x, self.embeddings.t())
        )
        return torch.argmin(distances, dim=1)

    def quantize(self, indices):
        return F.embedding(indices, self.embeddings)

    def forward(self, x, train_vqvae=False):
        x     = x.contiguous()
        flat  = x.reshape(-1, self.embedding_dim)
        idxs  = self.get_code_indices(flat)
        q     = self.quantize(idxs).view_as(x)

        if not train_vqvae:
            return q.contiguous()

        # EMA codebook update
        with torch.no_grad():
            one_hot = F.one_hot(idxs, self.num_embeddings).float()
            updated_size = self.ema_cluster_size(one_hot.sum(0))
            n = updated_size.sum()
            updated_size = (updated_size + self.epsilon) / (n + self.num_embeddings * self.epsilon) * n
            dw = one_hot.t() @ flat
            updated_w = self.ema_dw(dw)
            self.embeddings.data = updated_w / updated_size.unsqueeze(1)

        commit_loss = self.commitment_cost * F.mse_loss(x, q.detach())
        q = x + (q - x).detach()  # straight-through estimator
        return q.contiguous(), commit_loss


# CT-CLIP causal-transformer dim and spatial-transformer dim
_MAIN_DIM   = 512    # tokens[:, 512:1024]  post causal transformer
_CTX_DIM    = 512    # tokens[:, 0:512]     post spatial transformer
_MAIN_SLICE = slice(512, 1024)
_CTX_SLICE  = slice(0,   512)


class VISDBoostModel(nn.Module):
    """
    Standalone ViSD-Boost for CT-CLIP tokens.

    Args:
        ms_input_dim   : total tokens dim (default 1024).
        vision_width   : internal feature dim for VQ-VAE and attention (256).
        embed_dim      : final contrastive embedding dim (256).
        text_dim       : text embedding input dim (512).
        num_heads      : attention heads for aggregation (4).
        attn_dropout   : dropout in aggregation attention.
        vq_num_codes   : codebook size (512).
        vq_embed_dim   : VQ latent dimension (1024).
        vq_vae_depth   : depth of ViT_VAE transformer (2).
        vq_vae_heads   : heads in ViT_VAE transformer (16).
        vq_commitment  : VQ commitment cost β (0.25).
        temp_init      : initial temperature for contrastive loss.
        use_normal_normal : pass-through to organ_itc_loss.
    """

    def __init__(
        self,
        ms_input_dim:   int   = 1024,
        vision_width:   int   = 256,
        embed_dim:      int   = 256,
        text_dim:       int   = 512,
        num_heads:      int   = 4,
        attn_dropout:   float = 0.1,
        vq_num_codes:   int   = 512,
        vq_embed_dim:   int   = 1024,
        vq_vae_depth:   int   = 2,
        vq_vae_heads:   int   = 16,
        vq_commitment:  float = 0.25,
        temp_init:      float = 0.07,
        use_normal_normal: bool = True,
    ):
        super().__init__()
        self.vision_width      = vision_width
        self.use_normal_normal = use_normal_normal

        # Token projections
        self.token_proj_main = nn.Linear(_MAIN_DIM, vision_width)
        self.token_proj_ctx  = nn.Linear(_CTX_DIM,  vision_width)

        # VQ-VAE: anatomy condition + encoder/codebook/decoder
        self.id_proj    = nn.Linear(1, vision_width)
        self.vq_encoder = _ViT_VAE(
            indim=vision_width, dim=vq_embed_dim,
            depth=vq_vae_depth, heads=vq_vae_heads,
            mlp_dim=vq_embed_dim * 2,
        )
        self.vq_layer   = _VectorQuantizerEMA(
            embedding_dim=vq_embed_dim,
            num_embeddings=vq_num_codes,
            commitment_cost=vq_commitment,
            decay=0.99,
        )
        self.vq_decoder = _ViT_VAE_Decoder(
            indim=vision_width, dim=vq_embed_dim,
            depth=vq_vae_depth, heads=vq_vae_heads,
            mlp_dim=vq_embed_dim * 2,
        )

        # Hybrid fusion (phase 3)
        self.res_proj1 = nn.ModuleList([nn.Linear(vision_width * 2, vision_width)
                                        for _ in range(NUM_ORGANS)])
        self.res_proj2 = nn.ModuleList([nn.Linear(vision_width, vision_width)
                                        for _ in range(NUM_ORGANS)])

        # Aggregation attention + per-organ projection heads
        self.query_tokens = nn.Parameter(torch.zeros(NUM_ORGANS, vision_width))
        self.attention    = nn.MultiheadAttention(
            embed_dim=vision_width, num_heads=num_heads,
            dropout=attn_dropout, batch_first=True,
        )
        self.vision_projs = nn.ModuleList([nn.Linear(vision_width, embed_dim)
                                           for _ in range(NUM_ORGANS)])

        # Text projection
        self.text_proj = nn.Linear(text_dim, embed_dim)

        self.temp = nn.Parameter(torch.tensor(temp_init))

        # Set via configure_phase(); controls forward path
        self._phase = 'contrastive'

    # ── helpers ───────────────────────────────────────────────────────────────

    def configure_phase(self, phase: str):
        """Switch between 'contrastive', 'vqvae', 'finetune'."""
        assert phase in ('contrastive', 'vqvae', 'finetune'), f'Unknown phase: {phase!r}'
        self._phase = phase

    def _vqvae_params(self):
        return list(self.id_proj.parameters()) + \
               list(self.vq_encoder.parameters()) + \
               list(self.vq_layer.parameters()) + \
               list(self.vq_decoder.parameters())

    def _alignment_params(self):
        return (list(self.token_proj_main.parameters()) +
                list(self.token_proj_ctx.parameters()) +
                list(self.res_proj1.parameters()) +
                list(self.res_proj2.parameters()) +
                [self.query_tokens] +
                list(self.attention.parameters()) +
                list(self.vision_projs.parameters()) +
                list(self.text_proj.parameters()) +
                [self.temp])

    def _normalize_feats(self, feats: torch.Tensor):
        """Normalize to [-0.5, 0.5]; return (norm, min, max)."""
        f        = feats.clone()
        feat_min = f.min()
        f        = f - feat_min
        feat_max = f.max().clamp(min=1e-8)
        f        = f / feat_max - 0.5
        return f, feat_min, feat_max

    def _run_vqvae(self, main_feats: torch.Tensor, slot: int, train: bool):
        """
        Run VQ-VAE on main_feats (N, vision_width).
        train=True  → returns (recon_feats, total_loss)
        train=False → returns (recon_feats, None)
        """
        norm_feats, feat_min, feat_max = self._normalize_feats(main_feats)

        slot_t      = torch.tensor([[float(slot)]], device=main_feats.device)
        cond        = self.id_proj(slot_t)                               # (1, vision_width)
        enc_input   = torch.cat([cond, norm_feats], dim=0).unsqueeze(0)  # (1, N+1, vw)
        z           = self.vq_encoder(enc_input)[:, 1:]                   # (1, N, vq_dim)

        if train:
            z_q, commit_loss = self.vq_layer(z, train_vqvae=True)        # (1, N, vq_dim)
        else:
            z_q = self.vq_layer(z, train_vqvae=False)
            commit_loss = None

        recon_norm  = self.vq_decoder(z_q).squeeze(0)                    # (N, vision_width)
        recon_feats = (recon_norm + 0.5) * feat_max + feat_min           # denormalize

        if train:
            recon_loss  = F.mse_loss(norm_feats, recon_norm)
            return recon_feats, recon_loss + commit_loss
        return recon_feats, None

    def _roi_feature(self, tokens: torch.Tensor, slot: int) -> torch.Tensor:
        """Cross-attend query_tokens[slot] over tokens. Returns (vision_width,)."""
        query = self.query_tokens[slot].view(1, 1, -1)
        key   = value = tokens.unsqueeze(0)
        out, _ = self.attention(query, key, value)
        return out.squeeze(0).squeeze(0)

    # ── forward ───────────────────────────────────────────────────────────────

    def forward(self, batch: dict, device: torch.device):
        """
        Returns (total_loss, organ_losses_dict, organ_i2t_dict, organ_t2i_dict).
        total_loss is None if no active organs in batch.
        """
        self.temp.data.clamp_(0.001, 0.5)

        phase = self._phase

        if phase == 'vqvae':
            return self._forward_vqvae(batch, device)
        elif phase == 'contrastive':
            return self._forward_contrastive(batch, device)
        else:  # finetune
            return self._forward_finetune(batch, device)

    # ── phase 1: contrastive (fVLM-style, VQ-VAE bypassed) ───────────────────

    def _forward_contrastive(self, batch: dict, device: torch.device):
        text_embeddings = batch['text_embeddings'].to(device)
        is_normal_batch = batch['is_normal'].to(device)
        present_batch   = batch['present'].to(device)
        patient_ids     = batch['patient_ids']

        tokens_list = [
            {slot: t.to(device) for slot, t in sample.items()}
            for sample in batch['tokens']
        ]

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
                b for b in range(len(tokens_list))
                if present_batch[b, slot] and slot in tokens_list[b]
            ]
            if not present_idxs:
                continue

            img_feats = []
            for b in present_idxs:
                tok  = tokens_list[b][slot]                         # (N, 1024)
                main = self.token_proj_main(tok[:, _MAIN_SLICE])    # (N, vw)
                feat = self._roi_feature(main, slot)                # (vw,)
                feat = self.vision_projs[slot](feat)                # (embed_dim,)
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

    # ── phase 2: VQ-VAE training (normal organs only) ─────────────────────────

    def _forward_vqvae(self, batch: dict, device: torch.device):
        is_normal_batch = batch['is_normal'].to(device)
        present_batch   = batch['present'].to(device)

        tokens_list = [
            {slot: t.to(device) for slot, t in sample.items()}
            for sample in batch['tokens']
        ]

        normal_present = is_normal_batch & present_batch
        active_slots   = torch.where(normal_present.sum(0) > 0)[0]

        total_loss   = None
        organ_losses = {}

        for organ_slot_t in active_slots:
            slot = organ_slot_t.item()

            present_normal_idxs = [
                b for b in range(len(tokens_list))
                if normal_present[b, slot] and slot in tokens_list[b]
            ]
            if not present_normal_idxs:
                continue

            slot_loss = None
            for b in present_normal_idxs:
                tok = tokens_list[b][slot]                                     # (N, 1024)
                with torch.no_grad():
                    main_feats = self.token_proj_main(tok[:, _MAIN_SLICE])     # (N, vw)
                _, vq_loss = self._run_vqvae(main_feats, slot, train=True)
                slot_loss = vq_loss if slot_loss is None else slot_loss + vq_loss

            if slot_loss is not None:
                organ_losses[ORGAN_NAMES[slot]] = slot_loss.detach()
                total_loss = slot_loss if total_loss is None else total_loss + slot_loss

        return total_loss, organ_losses, {}, {}

    # ── phase 3: fine-tune hybrid fusion (VQ-VAE frozen) ─────────────────────

    def _forward_finetune(self, batch: dict, device: torch.device):
        text_embeddings = batch['text_embeddings'].to(device)
        is_normal_batch = batch['is_normal'].to(device)
        present_batch   = batch['present'].to(device)
        patient_ids     = batch['patient_ids']

        tokens_list = [
            {slot: t.to(device) for slot, t in sample.items()}
            for sample in batch['tokens']
        ]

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
                b for b in range(len(tokens_list))
                if present_batch[b, slot] and slot in tokens_list[b]
            ]
            if not present_idxs:
                continue

            img_feats = []
            for b in present_idxs:
                tok  = tokens_list[b][slot]                                   # (N, 1024)
                main = self.token_proj_main(tok[:, _MAIN_SLICE])              # (N, vw)
                ctx  = self.token_proj_ctx(tok[:, _CTX_SLICE])                # (N, vw)

                with torch.no_grad():
                    recon, _ = self._run_vqvae(main, slot, train=False)       # (N, vw)

                # Hybrid fusion
                original = torch.cat([ctx, main],  dim=0)                     # (2N, vw)
                vae_side = torch.cat([ctx, recon], dim=0)                     # (2N, vw)
                hybrid   = torch.cat([original, vae_side], dim=-1)           # (2N, 2*vw)
                hybrid   = self.res_proj1[slot](hybrid)                       # (2N, vw)
                hybrid   = self.res_proj2[slot](hybrid)                       # (2N, vw)

                feat = self._roi_feature(hybrid, slot)                        # (vw,)
                feat = self.vision_projs[slot](feat)                          # (embed_dim,)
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

    # ── eval API ──────────────────────────────────────────────────────────────

    @torch.no_grad()
    def encode_organ(self, tokens: torch.Tensor, organ_slot: int) -> torch.Tensor:
        """
        Encode a single organ for zero-shot eval.
        Uses hybrid path (phase 3); falls back to contrastive path if phase != finetune.
        Returns L2-normalised (embed_dim,) feature.
        """
        if self._phase in ('contrastive', 'vqvae'):
            main = self.token_proj_main(tokens[:, _MAIN_SLICE])
            feat = self._roi_feature(main, organ_slot)
            feat = self.vision_projs[organ_slot](feat)
            return F.normalize(feat, dim=-1)

        # finetune / inference
        main  = self.token_proj_main(tokens[:, _MAIN_SLICE])
        ctx   = self.token_proj_ctx(tokens[:, _CTX_SLICE])
        recon, _ = self._run_vqvae(main, organ_slot, train=False)

        original = torch.cat([ctx, main],  dim=0)
        vae_side = torch.cat([ctx, recon], dim=0)
        hybrid   = torch.cat([original, vae_side], dim=-1)
        hybrid   = self.res_proj1[organ_slot](hybrid)
        hybrid   = self.res_proj2[organ_slot](hybrid)

        feat = self._roi_feature(hybrid, organ_slot)
        feat = self.vision_projs[organ_slot](feat)
        return F.normalize(feat, dim=-1)

    @torch.no_grad()
    def encode_text(self, text_embedding: torch.Tensor) -> torch.Tensor:
        """Returns L2-normalised projected text feature."""
        return F.normalize(self.text_proj(text_embedding), dim=-1)
