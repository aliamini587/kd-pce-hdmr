"""Run every experiment of Part B and write one JSON file per (dataset, seed).

    python run_experiments.py                       # full protocol (both datasets, 5 seeds)
    python run_experiments.py --datasets magic --seeds 0 --no-extra   # quick check

Per seed (E1): teacher, two students (sparse PCE-HDMR, EBM), fidelity / accuracy,
               ablation without transfer-set augmentation, global importances, agreement.
Seed 0 only :  E2 interpretability-fidelity trade-off, E3 explanation tests
               (perturbation test, interactions, bootstrap stability, shape functions),
               E4 input-dependence study of the analytical Sobol' indices.
"""
import argparse
import json
import os
import time
import warnings

import numpy as np

from kdx.data import LOADERS, split_indices
from kdx.ebm import EBMStudent
from kdx.metrics import (deletion_curve, fidelity, performance, rank_agreement,
                         sobol_monte_carlo)
from kdx.pce import SparsePCE, covariance_indices
from kdx.teacher import Teacher
from kdx.transfer import build_transfer, swap_augment

warnings.filterwarnings("ignore")

CONFIG = {
    "magic": dict(
        teacher={}, n_transfer=20000, q=0.2,
        pce=dict(degree=5, order=2, max_terms=400),
        ebm=dict(interactions=20, outer_bags=4),
        topk=[3, 5], del_k=[1, 2, 3, 5, 7, 10],
        ebm_feature_grid=[1, 2, 3, 5, 7], ebm_inter_grid=[0, 5, 10, 20, 45],
        pce_grid=[(1, 5), (2, 3), (2, 5), (3, 5)], mc_base=8192, n_boot=(10, 5),
    ),
    "musk": dict(
        teacher=dict(learning_rate=0.03, colsample_bytree=0.2), n_transfer=20000, q=0.2,
        pce=dict(degree=5, order=2, max_terms=400, max_inter_features=30),
        ebm=dict(interactions=20, outer_bags=4),
        topk=[10, 20], del_k=[1, 2, 5, 10, 20, 40, 80],
        ebm_feature_grid=[5, 10, 20, 40, 80], ebm_inter_grid=[0, 10, 20],
        pce_grid=[(1, 5), (2, 3), (2, 5)], mc_base=4096, n_boot=(10, 5),
    ),
}
_DATA = {}


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


def log(msg, t0):
    print(f"[{time.time() - t0:7.1f}s] {msg}", flush=True)


def prepare(name, seed):
    if name not in _DATA:
        _DATA[name] = LOADERS[name]()
    ds = _DATA[name]
    tr, va, te = split_indices(ds, seed)
    if ds.groups is None:
        return ds, tr, va, {"test": te}, "test"
    # grouped data: additionally hold out conformations of *training* molecules, so that
    # fidelity can be measured both in distribution (test_id) and on unseen groups (test_ood)
    perm = np.random.default_rng(1000 + seed).permutation(tr)
    n_id = len(tr) // 5
    return ds, np.sort(perm[n_id:]), va, {"test_ood": te, "test_id": np.sort(perm[:n_id])}, "test_ood"


def evaluate(predict, ds, tests, zt):
    return {k: {"fidelity": fidelity(zt[k], predict(ds.X[i])),
                "performance": performance(ds.y[i], predict(ds.X[i]))} for k, i in tests.items()}


def fit_pce(XT, zT, Xva, zva, **kw):
    t = time.time()
    m = SparsePCE(**kw).fit(XT, zT)
    k_loo, q2_loo = m.k_, float(1 - m.loo_.min())
    m.select_size(Xva, zva)
    sup = m.supports()
    info = {"n_basis": m.k_, "n_basis_loo": k_loo, "q2_loo": q2_loo, "q2_val": float(max(m.val_curve_[1])),
            "n_components": m.n_components(), "n_candidates": m.n_candidates_,
            "n_1d": len({u for u in sup if len(u) == 1}), "n_2d": len({u for u in sup if len(u) == 2}),
            "n_3d": len({u for u in sup if len(u) == 3}), "fit_seconds": time.time() - t}
    return m, info


def fit_ebm(XT, zT, seed, **kw):
    t = time.time()
    m = EBMStudent(seed=seed, **kw).fit(XT, zT)
    sup = m.supports()
    info = {"n_components": len(sup), "n_1d": sum(len(u) == 1 for u in sup),
            "n_2d": sum(len(u) == 2 for u in sup), "fit_seconds": time.time() - t}
    return m, info


def importances(pce, ebm, shap_abs, X_ref, d):
    s = pce.sobol()
    cp = covariance_indices(*pce.component_functions(X_ref), d)
    ce = covariance_indices(*ebm.component_functions(X_ref), d)
    return {
        "pce_sobol_total": s["total"], "pce_sobol_first": s["first"],
        "pce_cov_total": cp["total_cov"], "pce_struct_total": cp["total_structural"],
        "pce_sum_c2": s["variance"], "pce_var_emp": cp["variance"],
        "pce_correlative_abs": float(np.abs(cp["correlative"]).sum()),
        "ebm_importance": ebm.importance(), "ebm_cov_total": ce["total_cov"],
        "ebm_correlative_abs": float(np.abs(ce["correlative"]).sum()),
        "shap": shap_abs,
    }


# ----------------------------------------------------------------------------- E2
def tradeoff(ds, cfg, XT, zT, va, zva, Xte, zte, ebm_rank, ebm_main, seed, t0):
    out = {"pce": [], "ebm": []}
    for order, degree in cfg["pce_grid"]:
        kw = dict(cfg["pce"], order=order, degree=degree)
        m = SparsePCE(**kw).fit(XT, zT)
        m.select_size(ds.X[va], zva)
        sizes = sorted(set([1, 2, 3, 5, 8] + list(range(10, len(m.path_terms_) + 1, 10))))
        sizes = [k for k in sizes if k <= len(m.path_terms_)]
        P = m.predict_path(Xte, sizes)
        out["pce"].append({
            "order": order, "degree": degree, "n_candidates": m.n_candidates_, "k_val": m.k_,
            "sizes": sizes, "n_components": [m.n_components(k) for k in sizes],
            "r2": [fidelity(zte, P[:, i])["r2_logit"] for i in range(len(sizes))],
            "agreement": [fidelity(zte, P[:, i])["agreement"] for i in range(len(sizes))]})
        log(f"  E2 pce order={order} degree={degree} done", t0)
    runs = [dict(features=ebm_rank[:m].tolist(), interactions=0) for m in cfg["ebm_feature_grid"]]
    runs += [dict(features=None, interactions=k) for k in cfg["ebm_inter_grid"]]
    for r in runs:
        if r["features"] is None and r["interactions"] == cfg["ebm"]["interactions"]:
            m, info = ebm_main, {"n_components": ebm_main.n_components(), "fit_seconds": 0.0}
        else:
            m, info = fit_ebm(XT, zT, seed, outer_bags=cfg["ebm"]["outer_bags"], **r)
        f = fidelity(zte, m.predict(Xte))
        out["ebm"].append({"n_features": ds.X.shape[1] if r["features"] is None else len(r["features"]),
                           "interactions": r["interactions"], "n_components": info["n_components"],
                           "r2": f["r2_logit"], "agreement": f["agreement"], "fit_seconds": info["fit_seconds"]})
        log(f"  E2 ebm features={out['ebm'][-1]['n_features']} inter={r['interactions']} r2={f['r2_logit']:.3f}", t0)
    return out


# ----------------------------------------------------------------------------- E3
def explanation_tests(ds, cfg, teacher, pce, ebm, imp, XT, zT, va, zva, Xte, shap_vals, Xs, seed, t0):
    d, rng = ds.X.shape[1], np.random.default_rng(seed)
    out = {}
    # (i) perturbation test on the teacher
    ranks = {"pce": np.argsort(-imp["pce_sobol_total"]), "ebm": np.argsort(-imp["ebm_importance"]),
             "shap": np.argsort(-imp["shap"])}
    out["deletion"] = {k: deletion_curve(teacher, Xte, r, cfg["del_k"], seed) for k, r in ranks.items()}
    rnd = [deletion_curve(teacher, Xte, rng.permutation(d), cfg["del_k"], seed + i) for i in range(10)]
    out["deletion"]["random"] = {"k": cfg["del_k"],
                                 "dlogit": np.mean([r["dlogit"] for r in rnd], 0),
                                 "flips": np.mean([r["flips"] for r in rnd], 0)}
    log("  E3 perturbation test done", t0)
    # (ii) pairwise interactions (moderate-dimensional data only)
    if d <= 30:
        I = np.abs(teacher.shap_interactions(Xs[:500])).mean(0)
        pairs = [(i, j) for i in range(d) for j in range(i + 1, d)]
        sh = np.array([2 * I[i, j] for i, j in pairs])
        comp = pce.sobol()["components"]
        pc = np.array([comp.get(p, 0.0) for p in pairs])
        ep = ebm.pair_importance()
        eb = np.array([ep.get(p, 0.0) for p in pairs])
        top = lambda v: [pairs[i] for i in np.argsort(-v)[:10]]
        out["interactions"] = {"pairs": pairs, "shap": sh, "pce": pc, "ebm": eb,
                               "pce_vs_shap": rank_agreement(pc, sh, [5, 10]),
                               "ebm_vs_shap": rank_agreement(eb, sh, [5, 10]),
                               "pce_vs_ebm": rank_agreement(pc, eb, [5, 10]),
                               "top10": {"shap": top(sh), "pce": top(pc), "ebm": top(eb)}}
        log("  E3 interactions done", t0)
    # (iii) stability under resampling of the transfer set (random 80% subsamples)
    boots = {"pce": [], "ebm": []}
    for b in range(cfg["n_boot"][0]):
        idx = np.random.default_rng(100 + b).permutation(len(XT))[:int(0.8 * len(XT))]
        m = SparsePCE(**cfg["pce"]).fit(XT[idx], zT[idx])
        m.select_size(ds.X[va], zva)
        boots["pce"].append(m.sobol()["total"])
        if b < cfg["n_boot"][1]:
            boots["ebm"].append(EBMStudent(seed=b, **cfg["ebm"]).fit(XT[idx], zT[idx]).importance())
        log(f"  E3 subsample {b + 1}/{cfg['n_boot'][0]}", t0)
    out["stability"] = {}
    for name, V in boots.items():
        V = np.array(V)
        ag = [rank_agreement(V[i], V[j], cfg["topk"]) for i in range(len(V)) for j in range(i + 1, len(V))]
        Vn = V / V.sum(1, keepdims=True)
        out["stability"][name] = {**{k: float(np.mean([a[k] for a in ag])) for k in ag[0]},
                                  "mean": Vn.mean(0), "std": Vn.std(0)}
    # (iv) one-dimensional shape functions of the three explanations
    curves = {}
    for j in np.argsort(-imp["shap"])[:4]:
        grid = np.quantile(Xte[:, j], np.linspace(0.01, 0.99, 60))
        Xg = np.tile(np.median(Xte, 0), (len(grid), 1))
        Xg[:, j] = grid
        c = {"grid": grid}
        for name, st in (("pce", pce), ("ebm", ebm)):
            sup, F = st.component_functions(Xg)
            c[name] = F[:, sup.index((int(j),))] if (int(j),) in sup else np.zeros(len(grid))
        edges = np.quantile(Xs[:, j], np.linspace(0, 1, 21))
        b = np.clip(np.searchsorted(edges, Xs[:, j], side="right") - 1, 0, 19)
        c["shap_x"] = [float(np.mean(Xs[b == i, j])) for i in range(20) if np.any(b == i)]
        c["shap_y"] = [float(np.mean(shap_vals[b == i, j])) for i in range(20) if np.any(b == i)]
        curves[int(j)] = c
    out["curves"] = curves
    return out


# ----------------------------------------------------------------------------- E4
def dependence_study(ds, cfg, teacher, fit, va, zva, Xte, zte, imp, ebm, seed, t0):
    """How do dependent inputs affect the analytical Sobol' indices of the PCE student?"""
    d, rng = ds.X.shape[1], np.random.default_rng(seed + 7)
    Xfit = ds.X[fit]
    mc = sobol_monte_carlo(teacher.logit, Xfit, cfg["mc_base"], rng)        # teacher, independent inputs
    X_ind = swap_augment(Xfit, 4000, 1.0, rng)          # fresh draws from the product of marginals
    z_ind = teacher.logit(X_ind)
    Xva_ind = swap_augment(Xfit, 4000, 1.0, rng)
    zva_ind = teacher.logit(Xva_ind)
    try:
        sv_int = np.abs(teacher.shap_values_interventional(Xte[:500], Xfit[rng.integers(0, len(Xfit), 100)])).mean(0)
    except Exception as e:                                                   # pragma: no cover
        print("   interventional SHAP unavailable:", repr(e)[:120])
        sv_int = None
    out = {"mc_total": mc["total"], "mc_first": mc["first"], "shap_interventional": sv_int, "rows": []}
    out["reference_vs_mc"] = {
        "shap": rank_agreement(imp["shap"], mc["total"], cfg["topk"]),
        "ebm": rank_agreement(imp["ebm_importance"], mc["total"], cfg["topk"])}
    if sv_int is not None:
        out["reference_vs_mc"]["shap_interventional"] = rank_agreement(sv_int, mc["total"], cfg["topk"])
    for q in [0.0, 0.2, 0.5, 1.0]:
        XT, zT = build_transfer(Xfit, teacher, cfg["n_transfer"], q, rng, include_real=False)
        Xv, zv = (Xva_ind, zva_ind) if q == 1.0 else (ds.X[va], zva)
        m, info = fit_pce(XT, zT, Xv, zv, **cfg["pce"])
        s = m.sobol()
        row = {"q": q, "n_basis": m.k_,
               "real": fidelity(zte, m.predict(Xte)), "independent": fidelity(z_ind, m.predict(X_ind)),
               "sum_c2": s["variance"], "var_real": float(np.var(m.predict(Xte))),
               "var_independent": float(np.var(m.predict(X_ind))),
               "total_vs_mc": rank_agreement(s["total"], mc["total"], cfg["topk"]),
               "total_mae_vs_mc": float(np.mean(np.abs(s["total"] - mc["total"]))),
               "first_mae_vs_mc": float(np.mean(np.abs(s["first"] - mc["first"]))),
               "total_vs_shap": rank_agreement(s["total"], imp["shap"], cfg["topk"]),
               "sobol_total": s["total"]}
        out["rows"].append(row)
        log(f"  E4 q={q}: R2 real={row['real']['r2_logit']:.3f} indep={row['independent']['r2_logit']:.3f} "
            f"sum_c2/var_ind={row['sum_c2'] / row['var_independent']:.2f} rho(MC)={row['total_vs_mc']['spearman']:.3f}", t0)
    return out


# ----------------------------------------------------------------------------- main
def save(res, outdir, t0):
    res["seconds"] = time.time() - t0
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, f"{res['dataset']}_seed{res['seed']}.json")
    with open(path + ".tmp", "w") as f:
        json.dump(jsonable(res), f)
    os.replace(path + ".tmp", path)


def run(name, seed, extra, outdir):
    t0 = time.time()
    cfg = CONFIG[name]
    path = os.path.join(outdir, f"{name}_seed{seed}.json")
    if os.path.exists(path):                                   # resume: skip finished work
        done = json.load(open(path))
        if not extra or "tradeoff" in done:
            print(f"{name} seed {seed}: already done, skipping", flush=True)
            return done
    ds, fit, va, tests, primary = prepare(name, seed)
    d = ds.X.shape[1]
    teacher = Teacher(seed, **cfg["teacher"]).fit(ds.X[fit], ds.y[fit], ds.X[va], ds.y[va])
    zt = {k: teacher.logit(ds.X[i]) for k, i in tests.items()}
    zva = teacher.logit(ds.X[va])
    res = {"dataset": name, "seed": seed, "source": ds.source, "feature_names": ds.feature_names,
           "primary_test": primary, "config": cfg,
           "n": {"fit": len(fit), "val": len(va), **{k: len(i) for k, i in tests.items()}, "d": d},
           "teacher": {"trees": int(teacher.model.best_iteration + 1),
                       **{k: performance(ds.y[i], zt[k]) for k, i in tests.items()},
                       "majority_acc": {k: float(max(ds.y[i].mean(), 1 - ds.y[i].mean())) for k, i in tests.items()}}}
    log(f"{name} seed {seed}: teacher {res['teacher'][primary]}", t0)

    rng = np.random.default_rng(seed)
    XT, zT = build_transfer(ds.X[fit], teacher, cfg["n_transfer"], cfg["q"], rng)
    res["n"]["transfer"] = len(XT)
    students = {}
    pce, info = fit_pce(XT, zT, ds.X[va], zva, **cfg["pce"])
    students["pce"] = {**info, **evaluate(pce.predict, ds, tests, zt)}
    log(f"  pce: k={pce.k_} comps={pce.n_components()} {students['pce'][primary]['fidelity']}", t0)
    ebm, info = fit_ebm(XT, zT, seed, **cfg["ebm"])
    students["ebm"] = {**info, **evaluate(ebm.predict, ds, tests, zt)}
    log(f"  ebm: comps={ebm.n_components()} {students['ebm'][primary]['fidelity']}", t0)
    # ablation: real transfer inputs only (no teacher-labelled synthetic points)
    zfit = teacher.logit(ds.X[fit])
    m, info = fit_pce(ds.X[fit], zfit, ds.X[va], zva, **cfg["pce"])
    students["pce_noaug"] = {**info, **evaluate(m.predict, ds, tests, zt)}
    m, info = fit_ebm(ds.X[fit], zfit, seed, **cfg["ebm"])
    students["ebm_noaug"] = {**info, **evaluate(m.predict, ds, tests, zt)}
    log(f"  no-aug: pce R2={students['pce_noaug'][primary]['fidelity']['r2_logit']:.3f} "
        f"ebm R2={students['ebm_noaug'][primary]['fidelity']['r2_logit']:.3f}", t0)
    res["students"] = students

    Xte = ds.X[tests[primary]]
    Xs = Xte[np.random.default_rng(seed).permutation(len(Xte))[:2000]]
    shap_vals = teacher.shap_values(Xs)
    imp = importances(pce, ebm, np.abs(shap_vals).mean(0), Xte, d)
    res["importance"] = imp
    res["agreement"] = {
        "pce_vs_ebm": rank_agreement(imp["pce_sobol_total"], imp["ebm_importance"], cfg["topk"]),
        "pce_vs_shap": rank_agreement(imp["pce_sobol_total"], imp["shap"], cfg["topk"]),
        "ebm_vs_shap": rank_agreement(imp["ebm_importance"], imp["shap"], cfg["topk"]),
        "pcecov_vs_shap": rank_agreement(imp["pce_cov_total"], imp["shap"], cfg["topk"]),
        "pcecov_vs_ebmcov": rank_agreement(imp["pce_cov_total"], imp["ebm_cov_total"], cfg["topk"])}
    log(f"  agreement (spearman): { {k: round(v['spearman'], 3) for k, v in res['agreement'].items()} }", t0)

    save(res, outdir, t0)
    if extra:
        res["dependence"] = dependence_study(ds, cfg, teacher, fit, va, zva, Xte, zt[primary], imp, ebm, seed, t0)
        res["explanations"] = explanation_tests(ds, cfg, teacher, pce, ebm, imp, XT, zT, va, zva,
                                                Xte, shap_vals, Xs, seed, t0)
        res["tradeoff"] = tradeoff(ds, cfg, XT, zT, va, zva, Xte, zt[primary],
                                   np.argsort(-imp["ebm_importance"]), ebm, seed, t0)
        save(res, outdir, t0)
    log(f"{name} seed {seed}: finished", t0)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["magic", "musk"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--no-extra", action="store_true", help="skip E2-E4 (run on seed 0 by default)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--smoke", action="store_true", help="tiny settings, only to test that the code runs")
    a = ap.parse_args()
    if a.smoke:
        for c in CONFIG.values():
            c.update(n_transfer=3000, ebm=dict(interactions=3, outer_bags=1), n_boot=(2, 2), mc_base=256,
                     ebm_feature_grid=c["ebm_feature_grid"][:2], ebm_inter_grid=[0, 3],
                     pce=dict(c["pce"], max_terms=60))
    for seed in a.seeds:                      # seed-major order: the extra analyses come first
        for name in a.datasets:
            run(name, seed, extra=(seed == a.seeds[0] and not a.no_extra), outdir=a.out)
