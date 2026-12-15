"""Hierarchical linear model with Gaussian group effects, fitted by empirical Bayes.

log y = X b + sum over groups of Z_g u_g + noise, with u_g ~ N(0, tau_g^2) and
b ~ N(0, 100). Variances maximise the marginal likelihood, a type II fit rather than a
full posterior. A group level absent from training keeps its prior, so its variance
enters the prediction, which is how a new GPU or model widens the interval.
"""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

FIXED_PRIOR = 100.0


class Hierarchical:
    def __init__(self, n_fixed: int, groups: list[np.ndarray]):
        """`groups` holds one column-index array per variance component of the design."""
        self.n_fixed, self.groups = n_fixed, groups
        self.q = n_fixed + sum(len(g) for g in groups)

    def _prior(self, log_tau):
        s = np.full(self.q, FIXED_PRIOR)
        for g, t in zip(self.groups, log_tau):
            s[g] = np.exp(2 * t)
        return s

    def fit(self, phi: np.ndarray, y: np.ndarray):
        ptp, pty, yty, n = phi.T @ phi, phi.T @ y, float(y @ y), len(y)

        def nll(t):
            s, s2 = self._prior(t[:-1]), np.exp(2 * t[-1])
            a = np.diag(1 / s) + ptp / s2
            c = cho_factor(a, lower=True)
            m = cho_solve(c, pty / s2)
            logdet = 2 * np.log(np.diag(c[0])).sum() + np.log(s).sum() + n * np.log(s2)
            return 0.5 * (logdet + yty / s2 - pty @ m / s2)

        t0 = np.full(len(self.groups) + 1, np.log(0.3))
        res = minimize(nll, t0, method="L-BFGS-B", bounds=[(-7, 3)] * len(t0))
        self.t = res.x
        s, s2 = self._prior(res.x[:-1]), np.exp(2 * res.x[-1])
        self.noise = s2
        self.chol = cho_factor(np.diag(1 / s) + ptp / s2, lower=True)
        self.mean = cho_solve(self.chol, pty / s2)
        return self

    def predict(self, phi: np.ndarray):
        """Predictive mean and standard deviation of log y."""
        v = cho_solve(self.chol, phi.T).T
        return phi @ self.mean, np.sqrt((phi * v).sum(axis=1) + self.noise)


def group_quantile(residuals: np.ndarray, groups: np.ndarray, level: float) -> float:
    """Quantile of the average of per-group empirical CDFs (Dunn, Wasserman, Ramdas, CDF pooling)."""
    r, w = [], []
    labels = sorted(set(groups.tolist()))
    for g in labels:
        x = residuals[groups == g]
        r.append(x)
        w.append(np.full(len(x), 1 / (len(x) * len(labels))))
    r, w = np.concatenate(r), np.concatenate(w)
    i = np.argsort(r)
    return float(r[i][np.searchsorted(np.cumsum(w[i]), level - 1e-12)])
