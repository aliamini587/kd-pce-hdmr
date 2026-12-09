"""Assemble report/partB.tex from the methods text, the results template and the prose below.

The prose quotes numbers from results_summary.txt (written by make_report_assets.py); every number
quoted here was checked against that file.
"""
T = {}

T["FID_MAGIC_TEXT"] = r"""$R^2=0.95$--$0.96$ on the logit, 96\% identical decisions, and less than one
point of accuracy and AUC lost with respect to the teacher. EBM is slightly ahead on every fidelity
measure; against the true labels the two students are indistinguishable. The synthetic transfer
points make no practical difference here, because the test set comes from the same distribution as
the transfer set."""

T["FID_MUSK_TEXT"] = r"""Here fidelity depends on \emph{where} it is measured. On seen molecules both students are
close to the teacher ($R^2$ 0.93--0.97). On unseen molecules, students distilled on the real inputs
only drop to $R^2=$ MUSK_NOAUG_R2 with large seed-to-seed variation: with 166 correlated features and 3{,}200 clustered points, many
functions fit the teacher on the transfer set and the student picks one that departs from it
elsewhere. Teacher-labelled synthetic inputs remove most of this gap (MUSK_AUG_R2) at a small
cost on seen molecules for EBM, the model-compression effect of~\cite{bucilua2006} reappearing as
an \emph{extrapolation} effect. Label agreement stays above 97\% in all cases, which shows why $\kappa$ and $R^2$ are needed on
imbalanced data. Two further observations: (i)~the analytical leave-one-out error, the standard
PCE selection criterion, is optimistic under grouped data ($Q^2_{\text{LOO}}=$ MUSK_Q2LOO against
MUSK_Q2VAL on validation molecules), which is why model size is selected on teacher-labelled
validation inputs; (ii)~on unseen molecules the students' AUC against the true labels is
\emph{higher} than the teacher's (MUSK_AUC), so part of the fidelity ``loss'' is the student
smoothing out what the teacher memorised --- fidelity and generalisation are different
objectives~\cite{stanton2021}."""

T["TRADE_TEXT"] = r"""\textbf{MAGIC.} Main effects alone saturate at $R^2=0.81$ (PCE) and $0.83$ (EBM) with
all ten features: about one sixth of the teacher's logit variance is non-additive, and no first-order
student can recover it (numbers in this paragraph: seed 0). Pairwise terms close most of the gap (PCE 0.951 with 45 pairs; EBM 0.960 with
20 and 0.977 with 45). A third HDMR order does not pay: under the same budget of 400 basis functions
it reaches 0.931 with 119 components, \ie{} lower fidelity for twice as many plots. At equal fidelity
EBM is more compact in the number of plots ($R^2\approx0.92$ with 15 components against 38 for PCE),
but its components are lookup tables over histogram bins (92{,}160 cells for the 30-term model),
while a PCE component has at most 5 (1-D) or 10 (2-D) coefficients, is smooth, and the whole student is fewer than 400 numbers from which
every index follows in closed form.
\textbf{Musk.} The gap widens with dimension. An EBM restricted to its 20 most important features
reaches 0.870 and matches the best PCE of that seed (0.868), which needs 284 components (97 curves
and 187 surfaces) and is no longer readable by a person. Pairwise EBM terms add nothing (0.910$\to$0.916), and
using \emph{all} 166 main effects is worse than using 80 (0.926): on shifted inputs more components
do not mean more fidelity. For PCE the second order is worth $+0.07$--$0.09$ over the first (0.797),
and degree 3 is marginally better than degree 5 (0.885), so on integer-valued, weakly informative
features high degrees are wasted. In both datasets the knee of the curve, not its end, is the
defensible operating point: about 15--30 components on MAGIC and 20--40 EBM main effects on Musk."""

T["AGREE_TEXT"] = r"""\textbf{MAGIC: the three explanations agree.} Mean rank correlations are 0.95--0.98 and the top-5 sets
are identical in every seed (the top-3 sets differ by one feature in one or two seeds); rankings are
stable under resampling. The agreement extends beyond
ranks: the first-order components $f_j$ of the two students and the binned SHAP values of the teacher
trace the same curves (Fig.~\ref{fig:tests}, right), the polynomial being a smoothed version of the
step function, and the ranking of the 45 feature pairs by the PCE indices $S_{ij}$ correlates with
the teacher's SHAP interaction values at $\rho=0.92$ (EBM: 0.73, since it only holds 20 pairs).
\textbf{Musk: agreement on the head, disagreement on the tail.} The top-10 sets share 7--8 features on
average (Jaccard MUSK_J10), and in the perturbation test all three rankings degrade the teacher equally
fast up to $k=10$ and about four times faster than a random order (Fig.~\ref{fig:tests}). Over all 166
features, however, the PCE ranking correlates only moderately with the other two ($\rho\approx0.5$,
against 0.78 between EBM and SHAP). The cause is structural, not noise in a few scores: the
teacher's importance has a long tail (in seed 0 the top 10 features carry 45\% of the SHAP mass), the
sparse expansion assigns an index of exactly zero to 66 features, and 126 features have a partner
with $|r|>0.8$, between which a sparse solver chooses arbitrarily.
Consistently, the PCE ranking is also the least stable under resampling."""

T["DEP_TEXT"] = r"""\textbf{Are the analytical indices right?} The indices computed from the coefficients are, by
construction, the exact Sobol' indices of the \emph{student} under independent inputs. They describe
the \emph{teacher} only if the student is faithful under that measure, which the usual test-set
fidelity does not check. Table~\ref{tab:dep} separates the two by distilling at different swap
probabilities $q$ and comparing with pick-freeze Monte-Carlo indices~\cite{saltelli2010,jansen1999}
computed directly on the teacher. On MAGIC a student distilled on real inputs only ($q=0$) is faithful
on the data ($R^2=0.94$) and useless under independent inputs ($R^2=-1.19$): its coefficients are
inflated by collinearity ($\sum c_\alpha^2$ is 2.1 times the output variance on real data) and its
indices correlate with the teacher's at only $\rho=0.58$. A small amount of marginal resampling
($q=0.2$) repairs this at no cost ($\rho=0.99$, mean absolute error of $S^T$ 0.006, and slightly
\emph{higher} on-data fidelity). On Musk no value of $q$ achieves both: $q=0.2$ gives the best on-data
fidelity but indices that rank the teacher's Monte-Carlo indices at $\rho=0.40$, and $q=1$ gives
$\rho=0.82$ at an on-data $R^2$ of 0.54. Moreover, under independent inputs the Musk teacher predicts
the positive class for 0.01\% of the points (4\% on test data) and its logit variance falls from 1.15
to 0.24: the measure under which Sobol' indices are defined probes a region where this teacher does
almost nothing. This is open problem~1 of Part~A in numbers."""

T["FAIL_TEXT"] = r"""\textbf{(1) Dependent inputs (PCE-HDMR).} The analytical indices stop being variance shares of
anything observable: on real data $\sum c_\alpha^2/\mathrm{Var}$ is FAIL_C2VAR, and the covariance
decomposition of~\cite{li2010} attributes a total absolute correlative contribution of about FAIL_CORR
of the variance, so individual indices can be far from the feature's actual contribution. EBM is
not exempt (its correlative part is of comparable size, 0.6--0.9); it simply does not claim variance
shares.
\textbf{(2) Function-class mismatch.} The teacher is a sum of axis-aligned step functions. EBM shares
this inductive bias, PCE does not: a degree-5 polynomial smooths thresholds (Fig.~\ref{fig:tests},
\textit{fSize}) and spends coefficients on them, which explains why EBM wins the trade-off against the tree teacher and why the gap grows on
integer-valued Musk features. The control with an MLP teacher (Table~\ref{tab:extra}) confirms this
on MAGIC, where the ranking of the two students reverses, but not on Musk, where a dense teacher is
harder for both.
\textbf{(3) Truncation.} On MAGIC both students plateau at $R^2\approx0.95$--0.98 even with all 45
pairs; the remainder is higher-order or non-smooth structure of the teacher (its Monte-Carlo total
indices sum to 1.27, the first-order ones to 0.69), about which a second-order explanation is silent
by construction.
\textbf{(4) Dimension.} With 166 features the PCE needs heredity screening (pairs among 30 features
only) and a cap on the basis size; what is screened out receives an index of zero, which is a
statement about the solver, not about the teacher. The resulting ranking is unstable in the tail and
the student is too large to be read.
\textbf{(5) Shift and underspecification (both).} Fidelity is guaranteed only on the transfer
distribution; on unseen molecules it falls, the leave-one-out estimate does not see it, and the
explanation silently changes from ``what the teacher does'' to ``what the student does''.
\textbf{(6) EBM-specific.} The number of pairs is a hard budget (20 pairs miss part of the MAGIC
interactions), shape functions are jagged copies of the teacher's steps, and there is no closed-form
index: importances are empirical means that depend on the evaluation sample.
\textbf{Summary.} On a low-dimensional, continuous problem a PCE-HDMR student is almost as faithful as
the strongest transparent baseline (and slightly more faithful to a smooth teacher), far more compact
in parameters, and its analytical Sobol' indices match the teacher's true indices once the transfer
distribution is mildly decorrelated. In high dimension with dependent inputs, fidelity can still be
bought with synthetic transfer data, but the analytical indices and the feature ranking cannot yet
be trusted without external checks. On neither dataset is the black box needed for accuracy; what
the distilled student provides is an explanation of a \emph{given} model."""

T["EXTRA_TEXT"] = r"""\textbf{A smooth teacher.} To test whether the advantage of EBM belongs to the student or to the tree
teacher, both students were distilled with the identical protocol from an MLP (two hidden layers of
128 units, weight decay chosen on validation log-loss; Table~\ref{tab:extra}). On MAGIC the ranking
reverses, within seed noise: PCE-HDMR reaches $R^2=0.959$ ($\kappa=0.912$) and EBM 0.955 (0.908),
against 0.952 and 0.962 for the tree teacher. On a low-dimensional problem the more faithful student
is thus the one whose function class matches the teacher's. On Musk the same change hurts both
students, and PCE most ($R^2$ 0.76 against 0.84 on unseen molecules, down from 0.88 and 0.92): the MLP
mixes all 166 inputs densely, whereas the tree ensemble is sparse and low-order, and it is this
sparsity, more than smoothness, that a sparse second-order expansion relies on.
\textbf{No teacher.} The same two model classes were also trained directly on the true labels of the
real training set (PCE: same basis and LARS selection, logistic refit; EBM classifier). On MAGIC
they are as accurate as the distilled students and within half a point of the teacher. On unseen
Musk molecules the label-trained EBM (accuracy 0.917, AUC 0.986) is better than \emph{both} black-box
teachers, while the label-trained PCE collapses to about 12 basis functions (AUC 0.82): for PCE
the teacher's soft labels on 20{,}000 points are what makes a rich expansion trainable at all. So the
teacher is not needed for accuracy here, in line with the argument of~\cite{rudin2019}. What
distillation buys is something else: the label-trained models are different functions from the
teacher (on Musk, $\kappa=0.69$--$0.75$ with the XGBoost teacher's decisions, against 0.90--0.96 for
the distilled students), so they explain the data and not the teacher. Distillation into a
transparent student is justified as an audit of a given black box, the use case
of~\cite{tan2018}, not as a route to accuracy."""

if __name__ == "__main__":
    import re, sys
    vals = dict(a.split("=", 1) for a in sys.argv[1:])
    body = open("partB_results.tex").read()
    for k, v in T.items():
        assert k in body, k
        v = v.strip()
        if k == "FAIL_TEXT":   # ITEMBREAK: one paragraph per failure mode
            v = v.replace("\n\\textbf{(", "\n\n\\textbf{(").replace("\n\\textbf{Summary.}", "\n\n\\textbf{Summary.}")
        body = body.replace(k, v)
    for k, v in vals.items():
        assert k in body, k
        body = body.replace(k, v)
    left = re.findall(r"\b(?:MUSK|FAIL|FID|TRADE|AGREE|DEP)_[A-Z0-9_]+\b", body)
    assert not left, left
    open("partB.tex", "w").write(open("partB_methods.tex").read() + "\n" + body)
    print("partB.tex written")
