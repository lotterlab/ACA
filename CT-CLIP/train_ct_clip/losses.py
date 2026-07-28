import numpy as np
import torch
import torch.nn.functional as F


def build_semantic_targets(
    is_normal:         torch.Tensor,
    patient_ids:       list[str] | None = None,
    raw_texts:         list[str] | None = None,
    use_normal_normal: bool             = True,
    nn_cap:            float            = 1.0,
) -> torch.Tensor:
    """
    Build fVLM-style soft label matrix.

    Diagonal = 1. Off-diagonal set to 1 for:
        1. normal-normal pairs (is_normal[i] & is_normal[j]) — if use_normal_normal, scaled by nn_cap
        2. same-patient pairs (patient_ids[i] == patient_ids[j])
        3. identical-text pairs (raw_texts[i] == raw_texts[j])
    Rows normalised to sum to 1.
    """
    N       = is_normal.shape[0]
    targets = torch.zeros(N, N)
    targets.fill_diagonal_(1.0)

    off_diag  = ~np.eye(N, dtype=bool)
    normal_np = is_normal.cpu().numpy()

    if use_normal_normal:
        normal_normal  = (normal_np[:, None] & normal_np[None, :]).astype(float)
        normal_normal *= off_diag.astype(float)
        targets += torch.from_numpy(normal_normal * nn_cap).float()

    if patient_ids is not None:
        pids     = np.array(patient_ids)
        same_pt  = (pids[:, None] == pids[None, :]).astype(float)
        same_pt *= off_diag.astype(float)
        targets += torch.from_numpy(same_pt).float()

    if raw_texts is not None:
        texts_arr  = np.array(raw_texts)
        text_match = (texts_arr[:, None] == texts_arr[None, :]).astype(float)
        text_match *= off_diag.astype(float)
        targets += torch.from_numpy(text_match).float()

    row_sums = targets.sum(dim=1, keepdim=True).clamp(min=1e-8)
    return targets / row_sums


def scan_itc_loss(
    image_feat: torch.Tensor,
    text_feat:  torch.Tensor,
    temp:       torch.Tensor,
):
    """
    Symmetric CLIP-style contrastive loss at the scan level.

    Hard diagonal targets: each scan matches only its own report.
    No is_normal masking — the full batch always contributes signal.

    Returns (loss, loss_i2t, loss_t2i, sim_i2t, sim_t2i).
    loss is None when batch size < 2.
    """
    N = image_feat.shape[0]

    sim_i2t = image_feat @ text_feat.t() / temp
    sim_t2i = text_feat  @ image_feat.t() / temp

    if N < 2:
        return None, None, None, sim_i2t, sim_t2i

    targets  = torch.arange(N, device=image_feat.device)
    loss_i2t = F.cross_entropy(sim_i2t, targets)
    loss_t2i = F.cross_entropy(sim_t2i, targets)

    return (loss_i2t + loss_t2i) / 2, loss_i2t, loss_t2i, sim_i2t, sim_t2i


def organ_itc_loss(
    image_feat:        torch.Tensor,
    text_feat:         torch.Tensor,
    is_normal:         torch.Tensor,
    temp:              torch.Tensor,
    patient_ids:       list[str] | None = None,
    raw_texts:         list[str] | None = None,
    use_normal_normal: bool             = True,
    nn_cap:            float            = 1.0,
):
    """
    Symmetric cross-entropy contrastive loss with soft semantic targets.

    Returns (loss, loss_i2t, loss_t2i, sim_i2t, sim_t2i).
    loss / loss_i2t / loss_t2i are None when batch provides no useful signal.
    """
    N = image_feat.shape[0]

    sim_i2t = image_feat @ text_feat.t() / temp
    sim_t2i = text_feat  @ image_feat.t() / temp

    if N < 2:
        return None, None, None, sim_i2t, sim_t2i

    with torch.no_grad():
        semantic = build_semantic_targets(
            is_normal, patient_ids, raw_texts,
            use_normal_normal, nn_cap=nn_cap,
        ).to(image_feat.device)

    if semantic.unique().numel() == 1:
        return None, None, None, sim_i2t, sim_t2i

    loss_i2t = -(F.log_softmax(sim_i2t, dim=1) * semantic).sum(dim=1).mean()
    loss_t2i = -(F.log_softmax(sim_t2i, dim=1) * semantic).sum(dim=1).mean()

    return (loss_i2t + loss_t2i) / 2, loss_i2t, loss_t2i, sim_i2t, sim_t2i
