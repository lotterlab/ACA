import numpy as np
from sklearn.metrics import roc_auc_score


def bootstrap_macro_auroc(scores_arr, labels_mat, n_boot=1000, seed=100):
    """
    Joint bootstrap of macro-avg AUROC at the scan level.

    scores_arr : (n_scans, n_findings) float  — raw similarity scores
    labels_mat : (n_scans, n_findings) int    — 0/1/-1 (missing)

    Returns
    -------
    per_finding : list of lists — per-finding AUROC samples across boot iterations
    macro_boots : (n_boot,) array — macro-avg AUROC per iteration
    """
    n_scans, n_findings = scores_arr.shape
    rng = np.random.default_rng(seed)
    per_finding = [[] for _ in range(n_findings)]
    macro_boots = []

    for _ in range(n_boot):
        idx = rng.choice(n_scans, size=n_scans, replace=True)
        aurocs = []
        for k in range(n_findings):
            yt_b = labels_mat[idx, k]
            ys_b = scores_arr[idx, k]
            mask_b = yt_b != -1
            if mask_b.sum() < 2 or len(np.unique(yt_b[mask_b])) < 2:
                continue
            try:
                a = roc_auc_score(yt_b[mask_b], ys_b[mask_b])
                per_finding[k].append(a)
                aurocs.append(a)
            except ValueError:
                pass
        if aurocs:
            macro_boots.append(float(np.mean(aurocs)))

    return per_finding, np.array(macro_boots)


def format_boot_rows(findings, per_finding, macro_boots):
    """
    Build list of dicts for CSV output.
    Columns: finding, boot_mean_auroc, boot_std_auroc, ci_lo_95, ci_hi_95
    """
    rows = []
    for k, f in enumerate(findings):
        vals = np.array(per_finding[k]) if per_finding[k] else np.array([float('nan')])
        ci = np.percentile(vals, [2.5, 97.5]) if len(vals) > 1 else [float('nan'), float('nan')]
        rows.append({
            'finding':         f,
            'boot_mean_auroc': float(np.mean(vals)),
            'boot_std_auroc':  float(np.std(vals)),
            'ci_lo_95':        float(ci[0]),
            'ci_hi_95':        float(ci[1]),
        })
    if len(macro_boots) > 0:
        ci_m = np.percentile(macro_boots, [2.5, 97.5])
        rows.append({
            'finding':         'macro_avg',
            'boot_mean_auroc': float(macro_boots.mean()),
            'boot_std_auroc':  float(macro_boots.std()),
            'ci_lo_95':        float(ci_m[0]),
            'ci_hi_95':        float(ci_m[1]),
        })
    return rows
