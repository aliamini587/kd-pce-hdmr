"""Turn results/*.json into the figures (figures/*.pdf) and LaTeX tables (tables/*.tex) of the report.

    python make_report_assets.py [--results results]
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

C = {"pce": "#257de0", "ebm": "#f47230", "shap": "#00b894", "random": "#8a8a8a"}
LAB = {"pce": "PCE-HDMR (Sobol$'$ total)", "ebm": "EBM (mean $|f_u|$)", "shap": "TreeSHAP on teacher", "random": "random order"}
MK = {"pce": "o", "ebm": "s", "shap": "^", "random": None}
NAME = {"magic": "MAGIC", "musk": "Musk v2"}
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
                     "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "lines.linewidth": 1.4, "lines.markersize": 4, "pdf.fonttype": 42,
                     "savefig.bbox": "tight", "savefig.pad_inches": 0.02})


def load(results):
    runs = {}
    for p in sorted(glob.glob(os.path.join(results, "*_seed*.json"))):
        r = json.load(open(p))
        runs.setdefault(r["dataset"], []).append(r)
    return runs


def ms(vals, digits=3):
    v = np.asarray(vals, dtype=float)
    return f"{v.mean():.{digits}f}", f"{v.std():.{digits}f}"


def pm(vals, digits=3):
    m, s = ms(vals, digits)
    return f"${m}_{{\\pm {s[1:] if s.startswith('0') else s}}}$"


def envelope(x, y):
    """Best value reachable with at most x components (upper envelope of a nested path)."""
    x, y = np.asarray(x), np.asarray(y)
    xs = np.unique(x)
    return xs, np.maximum.accumulate([y[x == v].max() for v in xs])


# ------------------------------------------------------------------------------ figures
def fig_tradeoff(runs, out):
    fig, axes = plt.subplots(1, len(runs), figsize=(7.0, 2.35))
    for ax, (name, rs) in zip(np.atleast_1d(axes), runs.items()):
        t = next(r for r in rs if "tradeoff" in r)["tradeoff"]
        styles = {1: ":", 2: "-", 3: "--"}
        for p in t["pce"]:
            if p["degree"] != 5:
                continue
            xs, ys = envelope(p["n_components"], p["r2"])
            ax.plot(xs, ys, styles[p["order"]], color=C["pce"], label=f"PCE-HDMR, order {p['order']}")
        e = sorted(t["ebm"], key=lambda r: (r["n_components"], r["interactions"]))
        mains = [r for r in e if r["interactions"] == 0]
        inter = [r for r in e if r["interactions"] > 0]
        ax.plot([r["n_components"] for r in mains], [r["r2"] for r in mains], "-s", color=C["ebm"],
                label="EBM, main effects only", markerfacecolor="white")
        ax.plot([mains[-1]["n_components"]] + [r["n_components"] for r in inter],
                [mains[-1]["r2"]] + [r["r2"] for r in inter], "-s", color=C["ebm"], label="EBM, + pairwise terms")
        ax.set_xscale("log")
        ax.set_xlabel("number of component functions $f_u$ (plots to read)")
        ax.set_ylabel("fidelity $R^2$ to teacher logit")
        ax.set_title(f"{NAME[name]} ($d={rs[0]['n']['d']}$)")
        lo = min(min(r["r2"] for r in e), 0.3)
        ax.set_ylim(max(lo - 0.03, 0.0), 1.0)
    np.atleast_1d(axes)[0].legend(loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_tradeoff.pdf"))
    plt.close(fig)


def fig_importance(runs, out, top=12):
    fig, axes = plt.subplots(1, len(runs), figsize=(7.0, 2.6))
    for ax, (name, rs) in zip(np.atleast_1d(axes), runs.items()):
        r = rs[0]
        imp, names = r["importance"], r["feature_names"]
        vec = {"pce": np.array(imp["pce_sobol_total"]), "ebm": np.array(imp["ebm_importance"]),
               "shap": np.array(imp["shap"])}
        vec = {k: v / v.sum() for k, v in vec.items()}
        idx = np.argsort(-vec["shap"])[:top][::-1]
        y = np.arange(len(idx))
        for i, k in enumerate(["shap", "ebm", "pce"]):
            ax.barh(y + (i - 1) * 0.27, vec[k][idx], height=0.25, color=C[k], label=LAB[k], edgecolor="white", linewidth=0.3)
        ax.set_yticks(y)
        ax.set_yticklabels([names[j] for j in idx])
        ax.set_xlabel("normalised global importance")
        ax.set_title(f"{NAME[name]}" + ("" if len(names) <= top else f" (top {top} by SHAP)"))
        ax.grid(axis="y", visible=False)
    h, l = np.atleast_1d(axes)[0].get_legend_handles_labels()
    np.atleast_1d(axes)[-1].legend(h[::-1], l[::-1], loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_importance.pdf"))
    plt.close(fig)


def fig_tests(runs, out):
    """Perturbation test on the teacher (both datasets) + shape functions (first dataset)."""
    names = list(runs)
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.1))
    for ax, name in zip(axes[:2], names):
        r = next(r for r in runs[name] if "explanations" in r)
        d = r["explanations"]["deletion"]
        for k in ["shap", "ebm", "pce", "random"]:
            ax.plot(d[k]["k"], d[k]["dlogit"], "--" if k == "random" else "-", marker=MK[k], color=C[k],
                    label={"pce": "PCE-HDMR", "ebm": "EBM", "shap": "TreeSHAP", "random": "random"}[k])
        ax.set_xscale("log")
        ax.set_xlabel("top-$k$ features permuted")
        ax.set_title(f"{NAME[name]}: perturbation test")
    axes[0].set_ylabel("mean $|\\Delta$ teacher logit$|$")
    h1, l1 = axes[0].get_legend_handles_labels()
    r = next(r for r in runs[names[0]] if "explanations" in r)
    curves = r["explanations"]["curves"]
    for ax, j in zip(axes[2:], list(curves)[:2]):
        c = curves[j]
        ax.plot(c["shap_x"], c["shap_y"], "^", color=C["shap"], label="TreeSHAP (bin mean)", markersize=3.5)
        ax.plot(c["grid"], c["ebm"], "-", color=C["ebm"], label="EBM $f_j$", drawstyle="steps-mid")
        ax.plot(c["grid"], c["pce"], "-", color=C["pce"], label="PCE-HDMR $f_j$")
        ax.set_xlabel(r["feature_names"][int(j)])
        ax.set_title(f"{NAME[names[0]]}: main effect")
    axes[2].set_ylabel("contribution to logit")
    h2, l2 = axes[3].get_legend_handles_labels()
    fig.tight_layout(w_pad=0.6, rect=[0, 0.09, 1, 1])
    fig.legend(h1, l1, loc="lower center", bbox_to_anchor=(0.27, -0.01), ncol=4, frameon=False, columnspacing=1.0, handlelength=1.6)
    fig.legend(h2, l2, loc="lower center", bbox_to_anchor=(0.77, -0.01), ncol=3, frameon=False, columnspacing=1.0, handlelength=1.6)
    fig.savefig(os.path.join(out, "fig_tests.pdf"))
    plt.close(fig)


# ------------------------------------------------------------------------------ tables
def table_fidelity(runs):
    rows = []
    for name, rs in runs.items():
        tests = [k for k in ("test", "test_id", "test_ood") if k in rs[0]["teacher"]]
        for t in tests:
            tag = {"test": "", "test_id": " (seen mol.)", "test_ood": " (unseen mol.)"}[t]
            T = [r["teacher"][t] for r in rs]
            rows.append(f"\\multicolumn{{8}}{{l}}{{\\textit{{{NAME[name]}{tag}}} --- teacher: accuracy {pm([x['acc'] for x in T])}, "
                        f"AUC {pm([x['auc'] for x in T])}}} \\\\")
            for key, lab in [("pce", "PCE-HDMR"), ("ebm", "EBM"), ("pce_noaug", "PCE-HDMR, real only"), ("ebm_noaug", "EBM, real only")]:
                S = [r["students"][key] for r in rs]
                F = [s[t]["fidelity"] for s in S]
                P = [s[t]["performance"] for s in S]
                rows.append(" & ".join([
                    lab, f"{np.mean([s['n_1d'] for s in S]):.0f}/{np.mean([s['n_2d'] for s in S]):.0f}",
                    pm([f["r2_logit"] for f in F]), pm([f["agreement"] for f in F]), pm([f["kappa"] for f in F]),
                    pm([f["mae_prob"] for f in F]), pm([p["acc"] for p in P]), pm([p["auc"] for p in P])]) + " \\\\")
        rows.append("\\midrule")
    return "\n".join(rows[:-1])


def table_agreement(runs):
    rows = []
    for name, rs in runs.items():
        ks = rs[0]["config"]["topk"]
        e = next(r for r in rs if "explanations" in r)["explanations"]
        first = True
        for key, lab in [("pce_vs_ebm", "PCE--EBM"), ("pce_vs_shap", "PCE--SHAP"), ("ebm_vs_shap", "EBM--SHAP")]:
            A = [r["agreement"][key] for r in rs]
            rows.append(" & ".join([NAME[name] if first else "", lab, pm([a["spearman"] for a in A], 2), pm([a["kendall"] for a in A], 2)]
                                   + [pm([a[f"jaccard@{k}"] for a in A], 2) for k in ks]) + " \\\\")
            first = False
        for key, lab in [("pce", "PCE, resampled"), ("ebm", "EBM, resampled")]:
            s_ = e["stability"][key]
            rows.append(" & ".join(["", f"\\textit{{{lab}}}", f"${s_['spearman']:.2f}$", f"${s_['kendall']:.2f}$"]
                                   + [f"${s_[f'jaccard@{k}']:.2f}$" for k in ks]) + " \\\\")
        rows.append("\\midrule")
    return "\n".join(rows[:-1])


def table_dependence(runs):
    rows = []
    for name, rs in runs.items():
        r = next(r for r in rs if "dependence" in r)
        D, k = r["dependence"], r["config"]["topk"][-1]
        for i, row in enumerate(D["rows"]):
            rows.append(" & ".join([
                NAME[name] if i == 0 else "", f"{row['q']:.1f}", f"{row['real']['r2_logit']:.2f}",
                f"${row['independent']['r2_logit']:.2f}$", f"{row['sum_c2'] / row['var_real']:.2f}",
                f"{row['total_vs_mc']['spearman']:.2f}", f"{row['total_vs_mc'][f'jaccard@{k}']:.2f}"]) + " \\\\")
        rows.append("\\midrule")
    return "\n".join(rows[:-1])


def load_extra(results):
    ex = {}
    for p in sorted(glob.glob(os.path.join(results, "extra-*-s*.json"))):
        r = json.load(open(p))
        ex.setdefault(r["dataset"], []).append(r)
    return ex


def table_extra(runs, extra):
    """Teacher-type ablation (E5) and label-trained baselines (E6) on the primary test set."""
    rows, lines = [], []
    for name, rs in runs.items():
        if name not in extra:
            continue
        es, t = extra[name], rs[0]["primary_test"]
        tx = [r["teacher"][t] for r in rs]
        tm = [e["mlp_teacher"]["teacher"][t] for e in es]
        tag = " (unseen mol.)" if t == "test_ood" else ""
        rows.append(f"\\multicolumn{{8}}{{l}}{{\\textit{{{NAME[name]}{tag}}} --- teachers: XGBoost {pm([x['acc'] for x in tx])} / {pm([x['auc'] for x in tx])}, "
                    f"MLP {pm([x['acc'] for x in tm])} / {pm([x['auc'] for x in tm])} (accuracy / AUC)}} \\\\")
        lines.append(f"== extra {name}: {len(es)} seeds; MLP teacher acc {ms([x['acc'] for x in tm])} auc {ms([x['auc'] for x in tm])} alpha {[e['mlp_teacher']['alpha'] for e in es]}")
        for key, lab in [("pce", "PCE-HDMR"), ("ebm", "EBM")]:
            fx = [r["students"][key][t]["fidelity"] for r in rs]
            px = [r["students"][key][t]["performance"] for r in rs]
            fm = [e["mlp_teacher"][key][t]["fidelity"] for e in es]
            pmm = [e["mlp_teacher"][key][t]["performance"] for e in es]
            pl = [e["label_trained"][key + "_label"][t]["performance"] for e in es]
            fl = [e["label_trained"][key + "_label"][t]["fidelity"] for e in es]
            both = lambda P: f"{pm([x['acc'] for x in P])} / {pm([x['auc'] for x in P])}"
            rows.append(" & ".join([lab, pm([f["r2_logit"] for f in fx]), pm([f["kappa"] for f in fx]),
                                    pm([f["r2_logit"] for f in fm]), pm([f["kappa"] for f in fm]),
                                    both(px), both(pmm), both(pl)]) + " \\\\")
            lines.append(f"  {key}: XGB R2 {ms([f['r2_logit'] for f in fx])} kappa {ms([f['kappa'] for f in fx])} | MLP R2 {ms([f['r2_logit'] for f in fm])} agree {ms([f['agreement'] for f in fm])} kappa {ms([f['kappa'] for f in fm])}"
                         f" | acc/auc from XGB {ms([x['acc'] for x in px])} {ms([x['auc'] for x in px])} from MLP {ms([x['acc'] for x in pmm])} {ms([x['auc'] for x in pmm])}"
                         f" labels {ms([x['acc'] for x in pl])} {ms([x['auc'] for x in pl])} | label-trained agreement with XGB {ms([f['agreement'] for f in fl])} kappa {ms([f['kappa'] for f in fl])}")
            if key == "pce":
                lines.append(f"     pce-label basis {np.mean([e['label_trained']['pce_label']['n_basis'] for e in es]):.0f} comps {np.mean([e['label_trained']['pce_label']['n_components'] for e in es]):.0f}; mlp-pce comps {np.mean([e['mlp_teacher']['pce']['n_components'] for e in es]):.0f}")
            if "test_id" in es[0]["mlp_teacher"][key]:
                fi = [e["mlp_teacher"][key]["test_id"]["fidelity"] for e in es]
                lines.append(f"     seen molecules, MLP teacher: R2 {ms([f['r2_logit'] for f in fi])} kappa {ms([f['kappa'] for f in fi])}")
        rows.append("\\midrule")
    return "\n".join(rows[:-1]), "\n".join(lines)


def summary(runs):
    out = []
    for name, rs in runs.items():
        p = rs[0]["primary_test"]
        out.append(f"== {name}: {len(rs)} seeds, n={rs[0]['n']}")
        for t in [k for k in ("test", "test_id", "test_ood") if k in rs[0]["teacher"]]:
            out.append(f"  [{t}] teacher acc {ms([r['teacher'][t]['acc'] for r in rs])} auc {ms([r['teacher'][t]['auc'] for r in rs])}"
                       f" majority {np.mean([r['teacher']['majority_acc'][t] for r in rs]):.3f}")
            for key in ["pce", "ebm", "pce_noaug", "ebm_noaug"]:
                F = [r["students"][key][t]["fidelity"] for r in rs]
                P = [r["students"][key][t]["performance"] for r in rs]
                out.append(f"     {key:10s} R2 {ms([f['r2_logit'] for f in F])} agree {ms([f['agreement'] for f in F])} kappa {ms([f['kappa'] for f in F])}"
                           f" maeP {ms([f['mae_prob'] for f in F])} acc {ms([x['acc'] for x in P])} auc {ms([x['auc'] for x in P])}")
        for key in ["pce", "ebm"]:
            S = [r["students"][key] for r in rs]
            out.append(f"  {key}: comps {np.mean([s['n_components'] for s in S]):.1f} (1d {np.mean([s['n_1d'] for s in S]):.1f}, 2d {np.mean([s['n_2d'] for s in S]):.1f})"
                       + (f" basis {np.mean([s['n_basis'] for s in S]):.0f} (loo-choice {np.mean([s['n_basis_loo'] for s in S]):.0f}) q2loo {np.mean([s['q2_loo'] for s in S]):.3f} q2val {np.mean([s['q2_val'] for s in S]):.3f}" if key == "pce" else "")
                       + f" fit {np.mean([s['fit_seconds'] for s in S]):.0f}s")
        for key in rs[0]["agreement"]:
            A = [r["agreement"][key] for r in rs]
            out.append(f"  agreement {key:18s} " + " ".join(f"{k}={ms([a[k] for a in A], 2)}" for k in A[0]))
        I = [r["importance"] for r in rs]
        out.append(f"  PCE sum c^2 / empirical var: {ms([i['pce_sum_c2'] / i['pce_var_emp'] for i in I], 2)}; correlative |S^b| sum: pce {ms([i['pce_correlative_abs'] for i in I], 2)} ebm {ms([i['ebm_correlative_abs'] for i in I], 2)}")
        V = np.array([i["shap"] for i in I]); V = V / V.sum(1, keepdims=True)
        out.append(f"  top-5 SHAP features (seed-avg): {[rs[0]['feature_names'][j] for j in np.argsort(-V.mean(0))[:5]]}")
        ex = next((r for r in rs if "explanations" in r), None)
        if ex:
            e = ex["explanations"]
            out.append(f"  stability: " + "; ".join(f"{k}: " + " ".join(f"{m}={v:.2f}" for m, v in s.items() if not isinstance(v, list)) for k, s in e["stability"].items()))
            for k, d in e["deletion"].items():
                out.append(f"  deletion {k:6s} k={d['k']} dlogit={np.round(d['dlogit'], 3).tolist()} flips={np.round(d['flips'], 3).tolist()}")
            if "interactions" in e:
                it = e["interactions"]
                fn = ex["feature_names"]
                out.append(f"  interactions: pce_vs_shap {it['pce_vs_shap']} ebm_vs_shap {it['ebm_vs_shap']} pce_vs_ebm {it['pce_vs_ebm']}")
                for k in ("shap", "pce", "ebm"):
                    out.append(f"    top5 {k}: {[fn[a] + 'x' + fn[b] for a, b in it['top10'][k][:5]]}")
            D = ex["dependence"]
            out.append(f"  dependence reference_vs_mc: { {k: round(v['spearman'], 3) for k, v in D['reference_vs_mc'].items()} }")
            for row in D["rows"]:
                out.append(f"    q={row['q']}: k={row['n_basis']} R2real={row['real']['r2_logit']:.3f} R2ind={row['independent']['r2_logit']:.3f} "
                           f"c2/var_real={row['sum_c2'] / row['var_real']:.2f} c2/var_ind={row['sum_c2'] / row['var_independent']:.2f} "
                           f"vsMC={ {k: round(v, 2) for k, v in row['total_vs_mc'].items()} } maeT={row['total_mae_vs_mc']:.4f} maeF={row['first_mae_vs_mc']:.4f} vsSHAP={row['total_vs_shap']['spearman']:.2f}")
            t = ex["tradeoff"]
            for p_ in t["pce"]:
                xs, ys = envelope(p_["n_components"], p_["r2"])
                pick = [i for i in range(len(xs)) if i in (0, len(xs) // 4, len(xs) // 2, 3 * len(xs) // 4, len(xs) - 1)]
                out.append(f"  tradeoff pce o{p_['order']} d{p_['degree']} cand={p_['n_candidates']} k_val={p_['k_val']}: " + " ".join(f"{xs[i]}:{ys[i]:.3f}" for i in pick))
            out.append("  tradeoff ebm: " + " ".join(f"({r_['n_features']}f,{r_['interactions']}i,{r_['n_components']}c):{r_['r2']:.3f}" for r_ in t["ebm"]))
    return "\n".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default=".")
    a = ap.parse_args()
    runs = load(a.results)
    figs, tabs = os.path.join(a.out, "figures"), os.path.join(a.out, "tables")
    os.makedirs(figs, exist_ok=True)
    os.makedirs(tabs, exist_ok=True)
    if all(any("tradeoff" in r for r in rs) for rs in runs.values()):
        fig_tradeoff(runs, figs)
        fig_importance(runs, figs)
        fig_tests(runs, figs)
        for fn, f in [("dependence_compact.tex", table_dependence), ("agreement_compact.tex", table_agreement)]:
            open(os.path.join(tabs, fn), "w").write(f(runs))
    open(os.path.join(tabs, "fidelity.tex"), "w").write(table_fidelity(runs))
    s = summary(runs)
    extra = load_extra(a.results)
    if extra:
        tex, txt = table_extra(runs, extra)
        open(os.path.join(tabs, "extra.tex"), "w").write(tex)
        s += "\n" + txt
    open(os.path.join(a.out, "results_summary.txt"), "w").write(s + "\n")
    print(s)
