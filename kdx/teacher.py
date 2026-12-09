"""Black-box teacher: gradient-boosted trees (XGBoost), trained once and then frozen."""
import numpy as np
import xgboost as xgb


class Teacher:
    """Frozen teacher. `logit(X)` is the raw margin, `proba(X)` = sigmoid(logit)."""

    def __init__(self, seed: int = 0, **overrides):
        params = dict(
            n_estimators=2000, learning_rate=0.05, max_depth=6,
            subsample=0.8, colsample_bytree=0.8, min_child_weight=1.0,
            reg_lambda=1.0, tree_method="hist", eval_metric="logloss",
            early_stopping_rounds=50, random_state=seed, n_jobs=-1,
        )
        params.update(overrides)
        self.model = xgb.XGBClassifier(**params)

    def fit(self, Xtr, ytr, Xva, yva):
        self.model.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
        return self

    def logit(self, X) -> np.ndarray:
        return self.model.predict(X, output_margin=True).astype(float)

    def proba(self, X) -> np.ndarray:
        return self.model.predict_proba(X)[:, 1].astype(float)

    def label(self, X) -> np.ndarray:
        return (self.logit(X) > 0).astype(int)

    def shap_values(self, X) -> np.ndarray:
        """Exact TreeSHAP attributions on the logit scale, shape (n, d)."""
        try:
            import shap
            sv = shap.TreeExplainer(self.model).shap_values(X)
            return np.asarray(sv, dtype=float)
        except Exception:   # fall back to XGBoost's built-in TreeSHAP
            booster = self.model.get_booster()
            it = (0, self.model.best_iteration + 1)
            c = booster.predict(xgb.DMatrix(X), pred_contribs=True, iteration_range=it)
            return np.asarray(c[:, :-1], dtype=float)

    def shap_interactions(self, X) -> np.ndarray:
        """Exact SHAP interaction values on the logit scale, shape (n, d, d)."""
        booster = self.model.get_booster()
        it = (0, self.model.best_iteration + 1)
        c = booster.predict(xgb.DMatrix(X), pred_interactions=True, iteration_range=it)
        return np.asarray(c[:, :-1, :-1], dtype=float)

    def shap_values_interventional(self, X, background) -> np.ndarray:
        """TreeSHAP with an interventional (marginal) value function."""
        import shap
        ex = shap.TreeExplainer(self.model, data=background, feature_perturbation="interventional")
        return np.asarray(ex.shap_values(X), dtype=float)


class MLPTeacher:
    """Smooth black-box teacher: a ReLU multilayer perceptron on standardised inputs.

    Used only in the teacher-type ablation; same interface as `Teacher` (no TreeSHAP).
    """

    def __init__(self, seed: int = 0, hidden=(128, 128), alpha=1e-3):
        from sklearn.neural_network import MLPClassifier
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        self.model = make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=hidden, alpha=alpha, early_stopping=True,
                          validation_fraction=0.15, n_iter_no_change=15, max_iter=300,
                          random_state=seed))

    def fit(self, Xtr, ytr, Xva=None, yva=None):
        self.model.fit(Xtr, ytr)
        return self

    def proba(self, X) -> np.ndarray:
        return self.model.predict_proba(X)[:, 1].astype(float)

    def logit(self, X) -> np.ndarray:
        p = np.clip(self.proba(X), 1e-6, 1 - 1e-6)
        return np.log(p) - np.log1p(-p)

    def label(self, X) -> np.ndarray:
        return (self.logit(X) > 0).astype(int)
