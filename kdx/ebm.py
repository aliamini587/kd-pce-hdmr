"""Second student: Explainable Boosting Machine (GA2M) distilled on the teacher's logit.

f(x) = c_0 + sum_j f_j(x_j) + sum_{(i,j) in P} f_ij(x_i, x_j), with piecewise-constant
shape functions learned by cyclic boosting (Lou et al., 2013; Nori et al., 2019) and
used as a mimic model as in Distill-and-Compare (Tan et al., 2018).
"""
import numpy as np
from interpret.glassbox import ExplainableBoostingRegressor


class EBMStudent:
    def __init__(self, interactions=20, outer_bags=4, seed=0, features=None):
        self.interactions, self.outer_bags, self.seed = interactions, outer_bags, seed
        self.features = None if features is None else list(features)

    def _cols(self, X):
        return X if self.features is None else X[:, self.features]

    def fit(self, X, z):
        self.d_ = X.shape[1]
        self.model = ExplainableBoostingRegressor(
            interactions=self.interactions, outer_bags=self.outer_bags,
            random_state=self.seed, n_jobs=-1)
        self.model.fit(self._cols(X), z)
        return self

    def predict(self, X):
        return self.model.predict(self._cols(X))

    def supports(self):
        f = self.features
        return [tuple(i if f is None else f[i] for i in t) for t in self.model.term_features_]

    def n_components(self):
        return len(self.model.term_features_)

    def component_functions(self, X):
        """(supports, (n, m) array) -- contribution of every additive term on X."""
        return self.supports(), np.asarray(self.model.eval_terms(self._cols(X)))

    def importance(self):
        """Per-feature importance: mean |f_u| of each term, shared equally among its features."""
        imp = np.zeros(self.d_)
        for u, v in zip(self.supports(), self.model.term_importances()):
            for j in u:
                imp[j] += v / len(u)
        return imp

    def pair_importance(self):
        return {u: float(v) for u, v in zip(self.supports(), self.model.term_importances())
                if len(u) == 2}
