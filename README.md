# Distilling a black-box classifier into analytically decomposable students

Code for the MSc candidate research assignment *"Knowledge Distillation into Analytically
Decomposable Students: Explainable AI via Polynomial Chaos Expansion and HDMR"*
(TÜBİTAK 1001 project, PI: Assoc. Prof. Dr. Gülşen Taşkın, ITU).

A frozen XGBoost teacher is distilled, on its logit, into two transparent students:

| Student | Form | Global explanation |
|---|---|---|
| **Sparse PCE-HDMR** (`kdx/pce.py`) | orthonormal polynomial chaos expansion truncated at HDMR order 2, selected by hybrid LARS | Sobol' indices computed analytically from the coefficients |
| **EBM / GA²M** (`kdx/ebm.py`) | boosted piecewise-constant main effects + pairwise terms (`interpret`) | mean absolute contribution of each term |

and both are compared with exact TreeSHAP on the teacher.

## Data

Both datasets are downloaded automatically from OpenML on first use (no manual step).

| Dataset | OpenML id | Samples | Features | Split |
|---|---|---|---|---|
| MAGIC Gamma Telescope | 1120 | 19,020 | 10 continuous | stratified 60/20/20 |
| Musk (version 2) | 1116 | 6,598 | 166 integer | 60/20/20 **by molecule**, plus a 20% hold-out of conformations of training molecules |

## Reproduce

```bash
pip install -r requirements.txt

# every number, table and figure of the report (5 seeds x 2 datasets + extra analyses on seed 0)
python run_experiments.py --out results          # E1-E4
python run_extra.py --out results                # E5-E6 (controls)
python make_report_assets.py --results results     # -> figures/*.pdf, tables/*.tex, results_summary.txt

# quick check (a few minutes): main fidelity table for one seed, no extra analyses
python run_experiments.py --seeds 0 --no-extra --out results_quick
```

Both scripts are resumable: a finished `(dataset, seed)` pair is skipped when the command is
run again. The full protocol takes about 1.5 hours (plus 20 minutes for the controls) on a 2-core
workstation and about 4-5 hours on a free Google Colab CPU; `notebooks/reproduce_colab.ipynb` runs the same two commands on Colab.

The report is built with `cd report && sh build.sh` (it reads `../figures` and `../tables`).

### What is computed

| Step | Where | Content |
|---|---|---|
| E1 | every seed | teacher; both students on the augmented transfer set; fidelity (logit R², label agreement, Cohen's κ, probability MAE) and accuracy/AUC; ablation without synthetic transfer points; global importances and their rank agreement |
| E2 | seed 0 | interpretability-fidelity trade-off: PCE path over the number of basis functions for HDMR orders 1-3; EBM over the number of features and of pairwise terms |
| E3 | seed 0 | perturbation test on the teacher, pairwise-interaction agreement (MAGIC), stability over 80% subsamples of the transfer set, main-effect shape functions |
| E5 | every seed (`run_extra.py`) | teacher-type control: both students distilled from an MLP teacher with the same protocol |
| E6 | every seed (`run_extra.py`) | no-teacher control: the same two model classes trained directly on the true labels |
| E4 | seed 0 | dependence study: PCE distilled at swap probability q ∈ {0, 0.2, 0.5, 1}, analytical Sobol' indices compared with a Monte-Carlo (pick-freeze) reference computed on the teacher |

### Reproducibility notes

* Seeds are fixed everywhere. The teacher and the PCE student reproduce to the last printed digit across
  machines (checked between a local run and Google Colab). EBM fitting is multi-threaded and its numbers
  can differ in the fourth decimal between machines.
* Package versions used for the report: Python 3.13, xgboost 3.4.1, shap 0.54.1, interpret 0.7.8,
  scikit-learn 1.9.

## Use of AI tools

This assignment was carried out with substantial assistance from an AI assistant (Anthropic Claude):
it was used to implement and run the code, to search and cross-check the literature, and to draft the
report. The author directed the work, decided on the datasets, methods and experiments, reviewed the
results and the text, and takes full responsibility for the content.

## Layout

```
kdx/data.py        datasets and (group-aware) splits
kdx/teacher.py     XGBoost teacher with TreeSHAP; MLP teacher for the control
kdx/transfer.py    teacher-labelled transfer set with marginal-swap augmentation
kdx/pce.py         sparse PCE-HDMR student, analytical Sobol' indices, covariance decomposition
kdx/ebm.py         EBM student
kdx/metrics.py     fidelity, agreement, perturbation test, Monte-Carlo Sobol' reference
run_experiments.py experiments E1-E4 -> results/*_seed*.json
run_extra.py       control experiments E5-E6 -> results/extra-*.json
make_report_assets.py  figures, LaTeX tables, text summary
report/            LaTeX source of the report
```
