# Normalized (fuzzy) versus unnormalized (RBF) localized terms with the same centres, width, shared basis and penalties.
import numpy as np

def _raw_mu(fz, xq):
    z = fz._features(xq)[:, fz.selected_features_]
    return np.exp(-0.5 * np.sum(((z[:, None, :] - fz.rule_centers_[None, :, :]) / fz.config.width_scale) ** 2, 2))

def fit_local(ytr, atr, xtr, kind, mults=(30., 480., 1920.)):
    """kind: 'omega' (normalized memberships), 'rbf' (unnormalized Gaussian bumps), 'anchor' (shared basis only)."""
    fz = core.AguaFuzzyEffectModel(core.AguaTSCConfig(R0, K0, H0, RIDGE), seed + 1000).fit_residualized(ytr, atr, xtr)
    prep = f23.prepare_subspace(fz, xtr, atr, KQ, LB, False)
    def blocks(xq):
        g, b, w, *_ = prep.transform_components(xq)
        g, b = np.asarray(g, float), np.asarray(b, float)
        loc = np.asarray(w, float) if kind == "omega" else _raw_mu(fz, xq)
        if kind == "anchor":
            return [g], b
        mod = (loc[:, :, None] * b[:, None, :]).reshape(len(xq), -1)
        return [g, loc, mod], b
    B, _ = blocks(xtr)
    cols = [atr[:, None] * Bk for Bk in B]; X = np.column_stack(cols); n = len(ytr)
    pen = []
    for k, Ck in enumerate(cols):
        sc = max(float(np.sum(Ck ** 2) / (n * Ck.shape[1])), 1e-12)
        p = np.full(Ck.shape[1], mults[k] * sc)
        if k == 0: p[0] = 0.0
        pen.append(p)
    P = np.diag(np.concatenate(pen))
    coef = np.linalg.lstsq(X.T @ X + P, X.T @ ytr, rcond=None)[0]
    return lambda xq: np.column_stack(blocks(xq)[0]) @ coef
