"""Sparse Polynomial Chaos Expansion student organised as a truncated HDMR.

    f(x) ~ c_0 + sum_j f_j(x_j) + sum_{i<j} f_ij(x_i, x_j) (+ sum f_ijk)
    f_u(x_u) = sum_{alpha : supp(alpha) = u} c_alpha * Psi_alpha(x)

Construction
------------
1. Marginal transform.  Each feature is mapped to u_j in [-1, 1] with its empirical
   mid-distribution function (an isoprobabilistic transform; ties are handled, new
   points can never leave [-1, 1], so the polynomials are never extrapolated).
2. Univariate basis.  Legendre polynomials of u_j, re-orthonormalised against the
   *empirical* marginal (QR of the Vandermonde matrix; a data-driven "arbitrary" PCE),
   so that (1/n) sum_i psi_a(u_ij) psi_b(u_ij) = delta_ab exactly on the training set.
3. Multivariate basis.  Tensor products restricted to HDMR order <= `order` and total
   degree <= `degree`.  In high dimension the interaction terms are restricted to the
   `max_inter_features` features with the largest first-order variance (heredity).
4. Sparse regression.  Least-angle regression orders the candidate terms; nested OLS
   fits are scored by their analytical leave-one-out error (hybrid LARS of Blatman &
   Sudret, 2011) and the best size is kept.
5. Sobol' indices follow analytically from the coefficients (Sudret, 2008):
   S_u = sum_{supp(alpha)=u} c_alpha^2 / sum_{alpha != 0} c_alpha^2.

The analytical indices are exact only if the inputs are independent.  For real data
`covariance_indices` additionally returns the covariance decomposition of Li et al.
(2010), S_u = Cov(f_u, f) / Var(f) = structural + correlative part, which stays valid
under dependence and quantifies how far the independence assumption is violated.
"""
from itertools import combinations

import numpy as np
from numpy.polynomial import legendre
from sklearn.linear_model import lars_path


# --------------------------------------------------------------------------- basis
class MarginalTransform:
    """u_j = 2 F_j(x_j) - 1 with F_j the empirical mid-distribution function."""

    def fit(self, X):
        self.sorted_ = np.sort(np.asarray(X, dtype=float), axis=0)
        self.n_ = self.sorted_.shape[0]
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        U = np.empty_like(X)
        for j in range(X.shape[1]):
            s = self.sorted_[:, j]
            lo = np.searchsorted(s, X[:, j], side="left")
            hi = np.searchsorted(s, X[:, j], side="right")
            U[:, j] = (lo + hi) / (2.0 * self.n_)
        return 2.0 * U - 1.0


def _legendre_vander(u, degree):
    """Orthonormal (w.r.t. U[-1,1]) Legendre polynomials 0..degree, shape (n, degree+1)."""
    return legendre.legvander(u, degree) * np.sqrt(2.0 * np.arange(degree + 1) + 1.0)


def _degree_tuples(order, degree):
    """All (k_1..k_order) with k_i >= 1 and sum k_i <= degree."""
    if order == 1:
        return [(k,) for k in range(1, degree + 1)]
    out = []
    for k in range(1, degree - (order - 1) + 1):
        out += [(k,) + rest for rest in _degree_tuples(order - 1, degree - k)]
    return out


# --------------------------------------------------------------------------- model
class SparsePCE:
    """Sparse PCE-HDMR regressor (used here on the teacher's logit)."""

    def __init__(self, degree=5, order=2, inter_degree=None, max_inter_features=30,
                 max_terms=400, screen_terms=200):
        self.degree = degree                    # max degree of univariate terms
        self.order = order                      # HDMR truncation order (1, 2 or 3)
        self.inter_degree = inter_degree        # total degree of interaction terms
        self.max_inter_features = max_inter_features
        self.max_terms = max_terms              # cap on the number of basis functions
        self.screen_terms = screen_terms        # size of the first-order screening fit

    # ---- basis construction
    def _fit_univariate(self, U):
        n, d = U.shape
        self.Rinv_ = []
        for j in range(d):
            V = _legendre_vander(U[:, j], self.degree)
            R = np.linalg.qr(V / np.sqrt(n), mode="r")
            R = R * np.sign(np.diag(R))[:, None]            # positive diagonal -> psi_0 = +1
            self.Rinv_.append(np.linalg.inv(R))

    def _univariate(self, U, features):
        """dict j -> (n, degree+1) empirically orthonormal basis for the requested features."""
        return {j: _legendre_vander(U[:, j], self.degree) @ self.Rinv_[j] for j in features}

    def _design(self, U, terms):
        feats = sorted({j for t in terms for j, _ in t})
        B = self._univariate(U, feats)
        Psi = np.empty((U.shape[0], len(terms)))
        for c, t in enumerate(terms):
            col = B[t[0][0]][:, t[0][1]]
            for j, k in t[1:]:
                col = col * B[j][:, k]
            Psi[:, c] = col
        return Psi

    def _candidate_terms(self, d, inter_feats):
        terms = [((j, k),) for j in range(d) for k in range(1, self.degree + 1)]
        p_int = self.inter_degree or self.degree
        for r in range(2, self.order + 1):
            degs = _degree_tuples(r, p_int)
            for u in combinations(inter_feats, r):
                terms += [tuple(zip(u, ks)) for ks in degs]
        return terms

    # ---- sparse regression
    @staticmethod
    def _hybrid_lars(Psi, y, max_terms):
        """LARS ordering + nested OLS with analytical leave-one-out error."""
        n = Psi.shape[0]
        mu, yc = Psi.mean(0), y - y.mean()
        Pc = Psi - mu
        scale = np.sqrt((Pc ** 2).mean(0))
        scale[scale < 1e-12] = 1.0
        K = int(min(max_terms, Psi.shape[1], n // 3))
        _, active, _ = lars_path(Pc / scale, yc, method="lar", max_iter=K, return_path=False)
        active = np.asarray(active[:K])
        A = np.column_stack([np.ones(n), Psi[:, active]])
        Q, R = np.linalg.qr(A)
        z = Q.T @ y
        resid, lev = y.astype(float).copy(), np.zeros(n)
        loo = np.empty(len(active) + 1)
        for k in range(len(active) + 1):                     # k = number of non-constant terms
            resid -= Q[:, k] * z[k]
            lev += Q[:, k] ** 2
            loo[k] = np.mean((resid / np.clip(1.0 - lev, 1e-8, None)) ** 2)
        return active, R, z, loo / y.var()

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        n, d = X.shape
        self.d_ = d
        self.tf_ = MarginalTransform().fit(X)
        U = self.tf_.transform(X)
        self._fit_univariate(U)

        inter_feats = list(range(d))
        if self.order >= 2 and d > self.max_inter_features:   # first-order screening
            t1 = [((j, k),) for j in range(d) for k in range(1, self.degree + 1)]
            act, R, z, loo = self._hybrid_lars(self._design(U, t1), y, self.screen_terms)
            k1 = int(np.argmin(loo))
            c1 = np.linalg.solve(R[:k1 + 1, :k1 + 1], z[:k1 + 1])[1:]
            v = np.zeros(d)
            for idx, c in zip(act[:k1], c1):
                v[t1[idx][0][0]] += c ** 2
            inter_feats = sorted(np.argsort(-v)[:self.max_inter_features].tolist())
        self.inter_features_ = inter_feats

        cand = self._candidate_terms(d, inter_feats)
        self.n_candidates_ = len(cand)
        Psi = self._design(U, cand)
        active, self.R_, self.z_, self.loo_ = self._hybrid_lars(Psi, y, self.max_terms)
        self.path_terms_ = [cand[i] for i in active]           # LARS entry order
        self.set_size(int(np.argmin(self.loo_)))
        return self

    def set_size(self, k):
        """Keep the first k basis functions of the LARS path (k = 0 -> constant model)."""
        k = int(min(k, len(self.path_terms_)))
        c = np.linalg.solve(self.R_[:k + 1, :k + 1], self.z_[:k + 1])
        self.k_, self.intercept_, self.coef_ = k, c[0], c[1:]
        self.terms_ = self.path_terms_[:k]
        return self

    def select_size(self, X, y, step=5):
        """Choose the number of basis functions on held-out, teacher-labelled data."""
        sizes = list(range(step, len(self.path_terms_) + 1, step))
        mse = ((self.predict_path(X, sizes) - np.asarray(y)[:, None]) ** 2).mean(0)
        self.val_curve_ = (sizes, (1.0 - mse / np.var(y)).tolist())
        return self.set_size(sizes[int(np.argmin(mse))])

    # ---- prediction
    def predict(self, X):
        U = self.tf_.transform(X)
        if self.k_ == 0:
            return np.full(U.shape[0], self.intercept_)
        return self.intercept_ + self._design(U, self.terms_) @ self.coef_

    def predict_path(self, X, sizes):
        """Predictions of the nested models with `sizes` basis functions, shape (n, len(sizes))."""
        U = self.tf_.transform(X)
        kmax = int(max(sizes))
        A = np.column_stack([np.ones(U.shape[0]), self._design(U, self.path_terms_[:kmax])])
        out = np.empty((U.shape[0], len(sizes)))
        for i, k in enumerate(sizes):
            c = np.linalg.solve(self.R_[:k + 1, :k + 1], self.z_[:k + 1])
            out[:, i] = A[:, :k + 1] @ c
        return out

    # ---- structure and explanations
    def supports(self, k=None):
        """Support (tuple of feature indices) of each retained basis function."""
        terms = self.terms_ if k is None else self.path_terms_[:k]
        return [tuple(j for j, _ in t) for t in terms]

    def n_components(self, k=None):
        """Number of distinct HDMR component functions f_u with a non-zero coefficient."""
        return len(set(self.supports(k)))

    def sobol(self):
        """Analytical Sobol' indices from the coefficients.

        Returns dict with: 'components' {support: S_u}, 'first' (d,), 'total' (d,),
        'variance' (sum of squared coefficients).
        """
        D = float(np.sum(self.coef_ ** 2))
        comp = {}
        for u, c in zip(self.supports(), self.coef_):
            comp[u] = comp.get(u, 0.0) + c ** 2 / D
        first, total = np.zeros(self.d_), np.zeros(self.d_)
        for u, s in comp.items():
            if len(u) == 1:
                first[u[0]] += s
            for j in u:
                total[j] += s
        return {"components": comp, "first": first, "total": total, "variance": D}

    def component_functions(self, X):
        """Values of every HDMR component function on X: (list of supports, (n, m) array)."""
        U = self.tf_.transform(X)
        Psi = self._design(U, self.terms_)
        sup = self.supports()
        uniq = sorted(set(sup), key=lambda u: (len(u), u))
        F = np.zeros((U.shape[0], len(uniq)))
        pos = {u: i for i, u in enumerate(uniq)}
        for c, u in enumerate(sup):
            F[:, pos[u]] += self.coef_[c] * Psi[:, c]
        return uniq, F


def covariance_indices(supports, F, d):
    """Covariance decomposition of an additive model f = sum_u f_u evaluated on data.

    S_u = Cov(f_u, f)/Var(f) = S_u^a (structural, Var(f_u)/Var(f)) + S_u^b (correlative).
    Valid for dependent inputs (Li et al., 2010).  Returns per-component and per-feature
    ("total": summed over every component that contains the feature) values.
    """
    Fc = F - F.mean(0)
    f = Fc.sum(1)
    var = float(f.var())
    cov = (Fc * f[:, None]).mean(0) / var
    struct = Fc.var(0) / var
    tot_cov, tot_struct = np.zeros(d), np.zeros(d)
    for i, u in enumerate(supports):
        for j in u:
            tot_cov[j] += cov[i]
            tot_struct[j] += struct[i]
    return {"cov": cov, "structural": struct, "correlative": cov - struct,
            "total_cov": tot_cov, "total_structural": tot_struct, "variance": var}
