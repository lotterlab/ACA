import torch
import numpy as np


def compute_centroids(seg_grouped):
    """Compute the voxel-space centroid for each organ group present in the volume.

    Args:
        seg_grouped: (D, H, W) int32 tensor with organ group IDs (0 = background),
                     already mapped through the LUT.

    Returns:
        dict {group_id (int): centroid (torch.Tensor shape (3,), same device as input)}
    """
    centroids = {}
    for organ_id in torch.unique(seg_grouped[seg_grouped > 0]):
        oid = int(organ_id.item())
        coords = torch.nonzero(seg_grouped == organ_id, as_tuple=False).float()  # (N, 3)
        centroids[oid] = coords.mean(dim=0)  # (3,)
    return centroids


def compute_position_embeddings(centroids, num_groups, vol_shape=(224, 224, 224)):
    """Build a position embedding for every organ present in the volume.

    Entry (g-1) of each embedding is the L2 distance from this organ's centroid
    to organ group g's centroid, divided by the volume diagonal so values are
    in [0, 1].  Groups absent from the volume get 0.  The self-distance is 0.

    Args:
        centroids:  dict {group_id (int): centroid tensor (3,)} from compute_centroids.
                    group_id is 1-indexed (matching grouping_index in conversion.csv).
        num_groups: total number of organ groups (44).
        vol_shape:  (D, H, W) of the volume, used to compute the normalising diagonal.

    Returns:
        dict {group_id (int): np.ndarray of shape (num_groups,), dtype float32}
    """
    diagonal = (vol_shape[0] ** 2 + vol_shape[1] ** 2 + vol_shape[2] ** 2) ** 0.5

    position_embeddings = {}
    for oid, centroid_a in centroids.items():
        pos_vec = np.zeros(num_groups, dtype=np.float32)
        for other_id, centroid_b in centroids.items():
            dist = torch.norm(centroid_a - centroid_b).item() / diagonal
            pos_vec[other_id - 1] = dist  # group IDs are 1-indexed → 0-indexed array
        position_embeddings[oid] = pos_vec
    return position_embeddings


def compute_patch_position_embeddings(organ_mask, patch_stride=(16, 16, 16), vol_shape=(224, 224, 224)):
    """Compute pairwise normalized L2 distances between patch centers within an organ.

    Analogous to compute_position_embeddings but for individual patch tokens rather
    than whole-organ centroids.  Entry [i, j] is the L2 distance between the voxel-space
    centers of patch i and patch j, divided by the volume diagonal so values lie in [0, 1].

    Args:
        organ_mask:   (D', H', W') bool tensor, True for patches overlapping the organ.
        patch_stride: (d, h, w) voxel size of each patch (e.g. (16, 16, 16) for 224/14 grid).
        vol_shape:    (D, H, W) of the full volume, used to normalise by the diagonal.

    Returns:
        np.ndarray of shape (N_patches, N_patches), dtype float32, values in [0, 1].
    """
    diagonal = (vol_shape[0] ** 2 + vol_shape[1] ** 2 + vol_shape[2] ** 2) ** 0.5
    stride = torch.tensor(patch_stride, dtype=torch.float32, device=organ_mask.device)
    half   = stride / 2.0
    patch_coords  = organ_mask.nonzero(as_tuple=False).float()   # (N, 3) in grid space
    patch_centers = patch_coords * stride + half                  # voxel-space centers
    dist_matrix   = torch.cdist(patch_centers, patch_centers) / diagonal  # (N, N)
    return dist_matrix.cpu().to(torch.float32).numpy()
