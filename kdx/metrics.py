"""Fidelity, predictive performance, explanation-agreement and perturbation metrics."""
import numpy as np
from scipy.stats import kendalltau, spearmanr
from sklearn.metrics import accuracy_score, cohen_kappa_score, r2_score, roc_auc_score


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=float)))


def fidelity(z_teacher, z_student):
    """How closely the student reproduces the teacher (no ground-truth labels involved)."""
    lt, ls = z_teacher > 0, z_student > 0
    kappa = cohen_kappa_score(lt, ls) if (lt.any() and not lt.all()) else float("nan")
    return {
        "r2_logit": float(r2_score(z_teacher, z_student)),
        "rmse_logit": float(np.sqrt(np.mean((z_teacher - z_student) ** 2))),
        "agreement": float(np.mean(lt == ls)),
        "kappa": float(kappa),
        "mae_prob": float(np.mean(np.abs(sigmoid(z_teacher) - sigmoid(z_student)))),
    }


def performance(y, z):
    """Accuracy and ROC-AUC against the true labels."""
    return {"acc": float(accuracy_score(y, z > 0)), "auc": float(roc_auc_score(y, z))}


def rank_agreement(a, b, ks):
    """Agreement of two importance vectors: rank correlations and top-k Jaccard overlap."""
    out = {"spearman": float(spearmanr(a, b).statistic), "kendall": float(kendalltau(a, b).statistic)}
    ra, rb = np.argsort(-np.asarray(a)), np.argsort(-np.asarray(b))
    for k in ks:
        sa, sb = set(ra[:k].tolist()), set(rb[:k].tolist())
        out[f"jaccard@{k}"] = len(sa & sb) / len(sa | sb)
    return out


def deletion_curve(teacher, X, ranking, ks, seed=0, repeats=3):
    """Perturbation test on the *teacher*: jointly permute the top-k ranked features.

    Returns, for every k, the mean |change| of the teacher's logit and the fraction of
    teacher labels that flip.  A ranking that identifies the features the teacher really
    uses degrades the teacher faster (larger values at small k).
    """
    rng = np.random.default_rng(seed)
    z0 = teacher.logit(X)
    dlogit, flips = [], []
    for k in ks:
        cols = np.asarray(ranking[:k])
        a, b = [], []
        for _ in range(repeats):
            Xp = X.copy()
            Xp[:, cols] = X[rng.permutation(len(X))][:, cols]
            z = teacher.logit(Xp)
            a.append(np.mean(np.abs(z - z0)))
            b.append(np.mean((z > 0) != (z0 > 0)))
        dlogit.append(float(np.mean(a)))
        flips.append(float(np.mean(b)))
    return {"k": list(map(int, ks)), "dlogit": dlogit, "flips": flips}


def sobol_monte_carlo(f, X_pool, n_base, rng):
    """Reference Sobol' indices of a black-box f under the product of the empirical marginals.

    Pick-freeze estimators: first order (Saltelli et al., 2010) and total order (Jansen, 1999).
    Cost: n_base * (d + 2) evaluations of f.
    """
    n, d = X_pool.shape
    def sample():
        return np.column_stack([X_pool[rng.integers(0, n, n_base), j] for j in range(d)])
    A, B = sample(), sample()
    fA, fB = f(A), f(B)
    var = np.var(np.concatenate([fA, fB]))
    first, total = np.empty(d), np.empty(d)
    for j in range(d):
        AB = A.copy()
        AB[:, j] = B[:, j]
        fAB = f(AB)
        first[j] = np.mean(fB * (fAB - fA)) / var
        total[j] = 0.5 * np.mean((fA - fAB) ** 2) / var
    return {"first": first, "total": total, "variance": float(var)}
