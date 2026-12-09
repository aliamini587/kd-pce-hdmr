"""Two supplementary experiments (E5, E6), one JSON file per (dataset, seed).

    python run_extra.py --out results

E5  Teacher-type ablation: the same two students are distilled from a smooth teacher (an MLP)
    instead of the tree ensemble, with the identical transfer set and selection protocol.
E6  Label-trained baselines: the same two student classes trained directly on the true labels of
    the real training set, without any teacher (PCE: LARS-selected basis + logistic refit;
    EBM: ExplainableBoostingClassifier).
"""
import argparse
import json
import os
import time
import warnings

import numpy as np
from interpret.glassbox import ExplainableBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

import run_experiments as R
from kdx.metrics import fidelity, performance
from kdx.pce import SparsePCE
from kdx.teacher import MLPTeacher, Teacher
from kdx.transfer import build_transfer

warnings.filterwarnings("ignore")


def run(name, seed, outdir):
    path = os.path.join(outdir, f"extra-{name}-s{seed}.json")
    if os.path.exists(path):
        print(f"{name} seed {seed}: already done, skipping", flush=True)
        return
    t0 = time.time()
    cfg = R.CONFIG[name]
    ds, fit, va, tests, primary = R.prepare(name, seed)
    Xf, yf, Xv, yv = ds.X[fit], ds.y[fit], ds.X[va], ds.y[va]
    res = {"dataset": name, "seed": seed, "primary_test": primary}

    # ---- E5: MLP teacher (weight decay chosen on validation log-loss)
    cands = [(a, MLPTeacher(seed, alpha=a).fit(Xf, yf)) for a in (1e-3, 1e-1, 1.0)]
    alpha, mlp = min(cands, key=lambda c: log_loss(yv, c[1].proba(Xv)))
    zt = {k: mlp.logit(ds.X[i]) for k, i in tests.items()}
    zva = mlp.logit(Xv)
    XT, zT = build_transfer(Xf, mlp, cfg["n_transfer"], cfg["q"], np.random.default_rng(seed))
    e5 = {"alpha": alpha, "teacher": {k: performance(ds.y[i], zt[k]) for k, i in tests.items()},
          "logit_std": {k: float(z.std()) for k, z in zt.items()}}
    pce, info = R.fit_pce(XT, zT, Xv, zva, **cfg["pce"])
    e5["pce"] = {**info, **R.evaluate(pce.predict, ds, tests, zt)}
    R.log(f"{name} seed {seed} E5 mlp(alpha={alpha}) {e5['teacher'][primary]} | pce {e5['pce'][primary]['fidelity']['r2_logit']:.3f}", t0)
    ebm, info = R.fit_ebm(XT, zT, seed, **cfg["ebm"])
    e5["ebm"] = {**info, **R.evaluate(ebm.predict, ds, tests, zt)}
    R.log(f"   ebm {e5['ebm'][primary]['fidelity']['r2_logit']:.3f}", t0)
    res["mlp_teacher"] = e5

    # ---- E6: students trained on the true labels (no teacher); fidelity is w.r.t. the XGBoost teacher
    xgb = Teacher(seed, **cfg["teacher"]).fit(Xf, yf, Xv, yv)
    zx = {k: xgb.logit(ds.X[i]) for k, i in tests.items()}
    m = SparsePCE(**cfg["pce"]).fit(Xf, yf.astype(float))
    m.select_size(Xv, yv.astype(float))
    design = lambda X: m._design(m.tf_.transform(X), m.terms_)
    lr = LogisticRegression(C=1.0, max_iter=5000).fit(design(Xf), yf)
    pce_score = lambda X: lr.decision_function(design(X))
    ebc = ExplainableBoostingClassifier(interactions=cfg["ebm"]["interactions"], outer_bags=cfg["ebm"]["outer_bags"],
                                        random_state=seed, n_jobs=-1).fit(Xf, yf)
    e6 = {"pce_label": {"n_basis": m.k_, "n_components": m.n_components(), **R.evaluate(pce_score, ds, tests, zx)},
          "ebm_label": R.evaluate(ebc.decision_function, ds, tests, zx)}
    R.log(f"   E6 label-trained: pce {e6['pce_label'][primary]['performance']} ebm {e6['ebm_label'][primary]['performance']}", t0)
    res["label_trained"] = e6
    res["seconds"] = time.time() - t0
    with open(path, "w") as f:
        json.dump(R.jsonable(res), f)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["magic", "musk"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    for seed in a.seeds:
        for name in a.datasets:
            run(name, seed, a.out)
