import math
import numpy as np
from scipy.stats import pearsonr, spearmanr, kendalltau
from scipy.spatial import procrustes
from sklearn.metrics import v_measure_score, accuracy_score, f1_score
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

# Exact ECM 12-emotion layout from Seed Paper Figure 3 (ACL 2026)
ECM12_ANGLES = {
    "love": 0.0,
    "joy": 30.0,
    "excitement": 60.0,
    "surprise": 90.0,
    "anger": 120.0,
    "fear": 150.0,
    "disgust": 180.0,
    "sadness": 210.0,
    "boredom": 240.0,
    "calmness": 270.0,
    "relief": 300.0,
    "trust": 330.0,
}

# Exact polarity grouping from Seed Paper Figure 3
ECM12_POLARITY = {
    "love": "pos",
    "joy": "pos",
    "excitement": "pos",
    "trust": "pos",
    "relief": "pos",
    "surprise": "neu",
    "calmness": "neu",
    "anger": "neg",
    "fear": "neg",
    "disgust": "neg",
    "sadness": "neg",
    "boredom": "neg",
}

# Empirical human VAD ratings (Valence, Arousal, Dominance in [0, 1]) from NRC-VAD Lexicon (Mohammad, 2018)
# Standard lexical values for the 12 ECM emotion words
NRC_VAD_12 = {
    "love":       (1.000, 0.519, 0.673),
    "joy":        (0.980, 0.824, 0.794),
    "excitement": (0.896, 0.961, 0.727),
    "surprise":   (0.784, 0.855, 0.539),
    "anger":      (0.167, 0.865, 0.657),
    "fear":       (0.073, 0.840, 0.293),
    "disgust":    (0.052, 0.775, 0.317),
    "sadness":    (0.052, 0.288, 0.164),
    "boredom":    (0.146, 0.115, 0.273),
    "calmness":   (0.844, 0.118, 0.642),
    "relief":     (0.896, 0.255, 0.549),
    "trust":      (0.917, 0.451, 0.765),
}

def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.clip(norms, eps, None)

def spherical_kmeans(X: np.ndarray, k: int, n_init: int = 10, max_iter: int = 100, seed: int = 42):
    """Exact Spherical k-means (cosine distance, 10 random inits, min inertia)."""
    X_norm = l2_normalize(np.asarray(X, dtype=np.float64))
    n, d = X_norm.shape
    rng = np.random.default_rng(seed)
    best_inertia = float("inf")
    best_labels = None

    for _ in range(n_init):
        # k-means++ style or random spherical initialization
        idx = rng.choice(n, size=k, replace=False)
        centroids = X_norm[idx].copy()
        prev_labels = None
        for _it in range(max_iter):
            sims = X_norm @ centroids.T  # [n, k]
            labels = np.argmax(sims, axis=1)
            if prev_labels is not None and np.array_equal(labels, prev_labels):
                break
            prev_labels = labels
            new_centroids = np.zeros_like(centroids)
            for c in range(k):
                mask = (labels == c)
                if np.any(mask):
                    v = X_norm[mask].sum(axis=0)
                    nv = np.linalg.norm(v)
                    new_centroids[c] = v / nv if nv > 1e-12 else X_norm[rng.integers(0, n)]
                else:
                    new_centroids[c] = X_norm[rng.integers(0, n)]
            centroids = new_centroids
        sims = X_norm @ centroids.T
        max_sim = sims[np.arange(n), labels]
        inertia = float(np.sum(1.0 - max_sim))
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels.copy()
    return best_labels, best_inertia

def eval_vmeasure(X: np.ndarray, y_labels: list, n_init: int = 10, seed: int = 42) -> float:
    uniq = sorted(set(y_labels))
    k = len(uniq)
    pred, _ = spherical_kmeans(X, k=k, n_init=n_init, seed=seed)
    return float(v_measure_score(y_labels, pred))

def angle_diff_deg(a: float, b: float) -> float:
    d = abs(a - b) % 360.0
    return min(d, 360.0 - d)

def polarity_dist(p1: str, p2: str) -> float:
    if p1 == p2:
        return 0.0
    if "neu" in (p1, p2):
        return 2.0
    return 4.0

def compute_avg_cossim_matrix(X: np.ndarray, y_labels: list, label_order: list) -> np.ndarray:
    """Exact Eq. (11) AvgCosSim(y_i, y_j) = (1/(N_i N_j)) sum_{k in i} sum_{l in j} e_k^T e_l."""
    X_norm = l2_normalize(np.asarray(X, dtype=np.float64))
    y_arr = np.asarray(y_labels)
    E = len(label_order)
    means = np.zeros((E, X_norm.shape[1]), dtype=np.float64)
    for idx, lbl in enumerate(label_order):
        means[idx] = X_norm[y_arr == lbl].mean(axis=0)
    # Note: (1/(N_i N_j)) sum_k sum_l e_k^T e_l == mean(e_i)^T mean(e_j) exactly!
    return means @ means.T

def compute_geometry_metrics(
    X_test: np.ndarray,
    y_test: list,
    X_train: np.ndarray = None,
    y_train: list = None,
    angle_map: dict = None,
    polarity_map: dict = None,
    seed: int = 42,
):
    if angle_map is None:
        angle_map = ECM12_ANGLES
    if polarity_map is None:
        polarity_map = ECM12_POLARITY

    present = [lbl for lbl in sorted(angle_map.keys(), key=lambda l: angle_map[l]) if lbl in set(y_test)]
    E = len(present)
    X_te = l2_normalize(np.asarray(X_test, dtype=np.float64))
    y_te = np.asarray(y_test)

    # 1. V-Measure (Spherical k-means)
    vm = eval_vmeasure(X_te, y_test, n_init=10, seed=seed)

    # 2. Pairwise AvgCosSim matrix & CD-r (both off-diag and with-diag for exact verification)
    sim_mat = compute_avg_cossim_matrix(X_te, y_test, present)
    dist_mat = 1.0 - sim_mat

    cd_mat = np.zeros((E, E))
    ang_mat = np.zeros((E, E))
    pol_mat = np.zeros((E, E))
    vad_mat = np.zeros((E, E))
    same_pol_mask = np.zeros((E, E), dtype=bool)

    for i, li in enumerate(present):
        for j, lj in enumerate(present):
            ad = angle_diff_deg(angle_map[li], angle_map[lj]) / 30.0
            pd = polarity_dist(polarity_map[li], polarity_map[lj])
            ang_mat[i, j] = ad
            pol_mat[i, j] = pd
            cd_mat[i, j] = pd + ad
            if li in NRC_VAD_12 and lj in NRC_VAD_12:
                vad_mat[i, j] = np.linalg.norm(np.array(NRC_VAD_12[li]) - np.array(NRC_VAD_12[lj]))
            if i < j and polarity_map[li] == polarity_map[lj] and polarity_map[li] != "neu":
                same_pol_mask[i, j] = True

    iu_off = np.triu_indices(E, k=1)
    iu_all = np.triu_indices(E, k=0)

    def safe_r(a, b):
        if len(a) < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
            return float("nan")
        return float(pearsonr(a, b)[0])

    def safe_rho(a, b):
        if len(a) < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
            return float("nan")
        return float(spearmanr(a, b)[0])

    cd_r_off = safe_r(cd_mat[iu_off], dist_mat[iu_off])
    cd_r_all = safe_r(cd_mat[iu_all], dist_mat[iu_all])
    cd_rho_off = safe_rho(cd_mat[iu_off], dist_mat[iu_off])
    angle_r_off = safe_r(ang_mat[iu_off], dist_mat[iu_off])
    valence_r_off = safe_r(pol_mat[iu_off], dist_mat[iu_off])
    within_pol_angle_r = safe_r(ang_mat[same_pol_mask], dist_mat[same_pol_mask])
    vad_r_off = safe_r(vad_mat[iu_off], dist_mat[iu_off])

    # Centroid unit vectors (L2 normalized class means)
    centroids = np.stack([X_te[y_te == lbl].mean(axis=0) for lbl in present], axis=0)
    centroids_norm = l2_normalize(centroids)
    centroid_sim = centroids_norm @ centroids_norm.T
    centroid_cd_r = safe_r(cd_mat[iu_off], (1.0 - centroid_sim)[iu_off])

    # Anisotropy & Intra/Inter separation
    intra_cos = float(np.mean(np.diag(sim_mat)))
    inter_cos = float(np.mean(sim_mat[iu_off]))
    adj_mask = (ang_mat == 1.0) & (np.triu(np.ones((E, E), dtype=bool), k=1))
    opp_mask = (ang_mat == 6.0) & (np.triu(np.ones((E, E), dtype=bool), k=1))
    adj_cos = float(np.mean(sim_mat[adj_mask])) if np.any(adj_mask) else float("nan")
    opp_cos = float(np.mean(sim_mat[opp_mask])) if np.any(opp_mask) else float("nan")

    # Spectral / Effective rank (Participation Ratio) of sample embeddings & class centroids
    Xc = X_te - X_te.mean(axis=0, keepdims=True)
    _, s_all, _ = np.linalg.svd(Xc, full_matrices=False)
    ev = s_all ** 2
    ev_sum = float(np.sum(ev))
    ev_ratio = ev / max(ev_sum, 1e-12)
    pr_all = float((ev_sum ** 2) / max(float(np.sum(ev ** 2)), 1e-12)) if ev_sum > 1e-12 else 0.0
    pca2_var = float(np.sum(ev_ratio[:2]))
    pca3_var = float(np.sum(ev_ratio[:3]))

    Cc = centroids - centroids.mean(axis=0, keepdims=True)
    _, s_c, _ = np.linalg.svd(Cc, full_matrices=False)
    ev_c = s_c ** 2
    ev_c_ratio = ev_c / np.clip(np.sum(ev_c), 1e-12, None)
    pr_centroids = float((np.sum(ev_c) ** 2) / np.clip(np.sum(ev_c ** 2), 1e-12, None))
    c_pca2_var = float(np.sum(ev_c_ratio[:2]))

    # Circularity in PC1-PC2 of centroids: Procrustes disparity & best cyclic Kendall tau
    pca2_c = PCA(n_components=min(2, E - 1)).fit_transform(centroids)
    ideal_circle = np.stack([
        np.cos(np.deg2rad([angle_map[l] for l in present])),
        np.sin(np.deg2rad([angle_map[l] for l in present])),
    ], axis=1)
    if pca2_c.shape[1] == 2 and np.std(pca2_c) > 1e-10:
        _, _, proc_disp = procrustes(ideal_circle, pca2_c)
        proc_r2 = float(1.0 - proc_disp)
        # Cyclic angular correlation (max Kendall tau over all circular shifts and both directions)
        emp_angles = np.rad2deg(np.arctan2(pca2_c[:, 1], pca2_c[:, 0])) % 360.0
        order_emp = np.argsort(emp_angles)
        best_tau = -1.0
        for rev in (False, True):
            seq = order_emp[::-1] if rev else order_emp
            for shift in range(E):
                shifted = np.roll(seq, shift)
                tau, _ = kendalltau(np.arange(E), shifted)
                if tau > best_tau:
                    best_tau = float(tau)
        # Circular-circular correlation (Jammalamadaka-Sarma)
        th_true = np.deg2rad([angle_map[l] for l in present])
        th_emp = np.deg2rad(emp_angles)
        # Try both orientations (+th_emp and -th_emp)
        circ_corrs = []
        for sign in (1.0, -1.0):
            te_s = sign * th_emp
            # Fit rotation offset delta maximizing cos(th_true - te_s - delta)
            sin_sum = np.sum(np.sin(th_true - te_s))
            cos_sum = np.sum(np.cos(th_true - te_s))
            delta = np.arctan2(sin_sum, cos_sum)
            circ_corrs.append(float(np.mean(np.cos(th_true - (te_s + delta)))))
        circ_alignment = max(circ_corrs)
    else:
        proc_r2 = float("nan")
        best_tau = float("nan")
        circ_alignment = float("nan")

    res = {
        "v_measure": vm,
        "cd_r_off": cd_r_off,
        "cd_r_all": cd_r_all,
        "cd_rho_off": cd_rho_off,
        "centroid_cd_r": centroid_cd_r,
        "angle_r_off": angle_r_off,
        "valence_r_off": valence_r_off,
        "within_pol_angle_r": within_pol_angle_r,
        "vad_r_off": vad_r_off,
        "intra_cos": intra_cos,
        "inter_cos": inter_cos,
        "adj_cos": adj_cos,
        "opp_cos": opp_cos,
        "pr_all": pr_all,
        "pr_centroids": pr_centroids,
        "pca2_var": pca2_var,
        "pca3_var": pca3_var,
        "centroid_pca2_var": c_pca2_var,
        "procrustes_r2": proc_r2,
        "cyclic_kendall_tau": best_tau,
        "circ_alignment": circ_alignment,
    }

    # Optional supervised / confusion metrics if train set provided
    if X_train is not None and y_train is not None:
        X_tr = l2_normalize(np.asarray(X_train, dtype=np.float64))
        y_tr = np.asarray(y_train)
        # Nearest-centroid classifier (zero extra params)
        tr_centroids = l2_normalize(np.stack([X_tr[y_tr == lbl].mean(axis=0) for lbl in present], axis=0))
        nc_sims = X_te @ tr_centroids.T
        nc_preds = [present[i] for i in np.argmax(nc_sims, axis=1)]
        res["nc_acc"] = float(accuracy_score(y_test, nc_preds))
        res["nc_f1"] = float(f1_score(y_test, nc_preds, average="macro"))

        # Linear probe (L2 regularized logistic regression)
        clf = LogisticRegression(C=10.0, max_iter=300, tol=1e-3, random_state=seed)
        clf.fit(X_tr, y_tr)
        probs = clf.predict_proba(X_te)
        cls_order = list(clf.classes_)
        reorder = [cls_order.index(l) for l in present]
        probs = probs[:, reorder]
        lp_preds = [present[i] for i in np.argmax(probs, axis=1)]
        res["lp_acc"] = float(accuracy_score(y_test, lp_preds))
        res["lp_f1"] = float(f1_score(y_test, lp_preds, average="macro"))

        # Functional / Confusion Geometry (inspired by Word Confusion NAACL 2025)
        # Mean predicted probability P(pred=j | true=i)
        conf_prob = np.zeros((E, E))
        for i, li in enumerate(present):
            conf_prob[i] = probs[y_te == li].mean(axis=0)
        # Symmetrized log-confusion similarity
        conf_sym = 0.5 * (conf_prob + conf_prob.T)
        conf_log = np.log(np.clip(conf_sym, 1e-8, 1.0))
        res["conf_cd_r"] = safe_r(cd_mat[iu_off], -conf_log[iu_off])
        res["conf_angle_r"] = safe_r(ang_mat[iu_off], -conf_log[iu_off])
        res["conf_within_pol_r"] = safe_r(ang_mat[same_pol_mask], -conf_log[same_pol_mask])
        res["conf_cd_rho"] = safe_rho(cd_mat[iu_off], -conf_sym[iu_off])

        # Error angular statistics on misclassified test samples
        err_angles = []
        for yt, yp in zip(y_test, lp_preds):
            if yt != yp:
                err_angles.append(angle_diff_deg(angle_map[yt], angle_map[yp]))
        if err_angles:
            err_arr = np.array(err_angles)
            res["err_mean_angle"] = float(np.mean(err_arr))
            res["err_adj30_rate"] = float(np.mean(err_arr <= 30.0))
            res["err_opp150_rate"] = float(np.mean(err_arr >= 150.0))
        else:
            res["err_mean_angle"] = 0.0
            res["err_adj30_rate"] = 0.0
            res["err_opp150_rate"] = 0.0

    return res, sim_mat, present
