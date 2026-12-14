"""
Per-asset features and their normalization.

Every asset of a group is described by 15 features computed from its daily log returns
over the WINDOW sessions before the decision. The features are then standardized with a
fixed historical scale (`FeatureScale`): the mean and standard deviation of each feature
over training groups of the block.
"""
from dataclasses import dataclass

import numpy as np

FEATURE_NAMES = (
    "m_1", "m_5", "m_21", "m_63_21", "m_252_21",
    "sigma_21", "sigma_63", "sigma_252",
    "skew_63", "kurt_63",
    "drawdown", "range_position",
    "rho_avg", "beta_ew", "sigma_idio",
)


def compute_features(windows):
    """
    Raw features of every asset of every group.

    windows: (B, T, N) daily log returns of B groups of N assets over the feature window
    (T = 252 sessions before the decision). Returns (B, N, 15) in float64:

      momentum (5)      m_1, m_5, m_21: sum of the last 1, 5 and 21 log returns;
                        m_63_21, m_252_21: sums over [t-63, t-21) and [t-252, t-21)
                        (3-1 and 12-1 momentum, skipping the last month)
      volatility (3)    sample standard deviation over the last 21, 63 and 252 sessions
      shape (2)         skewness and excess kurtosis over the last 63 sessions
      price range (2)   with p the log price measured from the start of the window:
                        drawdown = p_t − max p (≤ 0) and
                        range_position = (p_t − min p) / (max p − min p) ∈ [0, 1]
      relational (3)    average Pearson correlation with the other N − 1 assets; beta on
                        the equal-weighted return of the group, and the standard deviation
                        of the residuals of that regression (idiosyncratic volatility)

    The relational features summarize the covariance matrix of the group, so the same
    asset gets different values in different groups.
    """
    B, T, N = windows.shape

    # Log price within the window, starting at 0; its last value is the total log return
    log_price = np.cumsum(windows, axis=1)
    total = log_price[:, -1]

    m_1 = windows[:, -1]
    m_5 = windows[:, -5:].sum(axis=1)
    m_21 = windows[:, -21:].sum(axis=1)
    m_63_21 = windows[:, -63:-21].sum(axis=1)
    m_252_21 = total - m_21

    sigma_21 = windows[:, -21:].std(axis=1, ddof=1)

    # Moments over 63 sessions
    w63 = windows[:, -63:]
    c63 = w63 - w63.mean(axis=1, keepdims=True)
    sq63 = c63 * c63
    sigma_63 = np.sqrt(sq63.sum(axis=1) / (w63.shape[1] - 1))
    sd63 = sigma_63 + 1e-8
    skew_63 = (sq63 * c63).mean(axis=1) / sd63 ** 3
    kurt_63 = (sq63 * sq63).mean(axis=1) / sd63 ** 4 - 3.0

    # Position in the price range of the window
    top = np.maximum(log_price.max(axis=1), 0.0)
    bottom = np.minimum(log_price.min(axis=1), 0.0)
    drawdown = total - top
    range_position = (total - bottom) / (top - bottom + 1e-8)

    # Covariance matrix of the group over the whole window
    centered = windows - (total / T)[:, None, :]
    cov = np.matmul(centered.transpose(0, 2, 1), centered) / (T - 1)    # (B, N, N)
    var = np.diagonal(cov, axis1=1, axis2=2)                            # (B, N)
    sigma_252 = np.sqrt(var)

    sd = np.sqrt(var.clip(min=1e-16))
    corr_sum = (cov / (sd[:, :, None] * sd[:, None, :])).sum(axis=2)
    rho_avg = (corr_sum - 1.0) / (N - 1)

    # Regression on the equal-weighted return of the group, r_ew = mean_j r_j:
    # Cov(r_i, r_ew) = mean_j cov_ij and Var(r_ew) = mean_ij cov_ij. The residual
    # r_i − beta_i r_ew has variance var_i − 2 beta_i Cov(r_i, r_ew) + beta_i² Var(r_ew).
    cov_ew = cov.mean(axis=2)                                           # (B, N)
    var_ew = cov_ew.mean(axis=1, keepdims=True)                         # (B, 1)
    pop = (T - 1) / T                                                   # ddof 1 -> population
    beta_ew = pop * cov_ew / (pop * var_ew + 1e-8)
    resid_var = var - 2.0 * beta_ew * cov_ew + beta_ew ** 2 * var_ew
    sigma_idio = np.sqrt(resid_var.clip(min=0.0))

    return np.stack([
        m_1, m_5, m_21, m_63_21, m_252_21,
        sigma_21, sigma_63, sigma_252,
        skew_63, kurt_63,
        drawdown, range_position,
        rho_avg, beta_ew, sigma_idio,
    ], axis=2)


@dataclass
class FeatureScale:
    """
    Historical normalization with a fixed scale: x̃ = (x − μ) / σ for each feature, with
    μ and σ its mean and standard deviation over training groups of the block.

    The groups are drawn exactly like the training samples, from the training period of
    the block and from the training markets (in a multi-market model, from all of them
    with their sampling probabilities), so the scale only uses information available
    before the test year. It is the same for every seed and every λ, and it is kept fixed
    for the whole block: in training, in the evaluation and when the model is applied to
    a market it was not trained on.

    Unlike a standardization within each group, the scale keeps the level of each feature
    with respect to the history of the training markets: the network sees, for instance,
    whether the whole group is more volatile than usual.
    """
    mean: np.ndarray    # (15,)
    std: np.ndarray     # (15,)

    @classmethod
    def fit(cls, batches):
        """Scale of the raw features in `batches`, an iterable of (B, N, 15) arrays."""
        raw = np.concatenate([b.reshape(-1, b.shape[-1]) for b in batches])
        std = raw.std(axis=0)
        if np.any(std <= 0):
            raise RuntimeError("A feature has zero standard deviation in the scale sample.")
        return cls(mean=raw.mean(axis=0), std=std)

    def apply(self, raw):
        """(…, 15) raw features -> standardized float32."""
        return ((raw - self.mean) / self.std).astype(np.float32)

    def to_dict(self):
        return {"features": list(FEATURE_NAMES),
                "mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_dict(cls, d):
        return cls(mean=np.asarray(d["mean"], dtype=np.float64),
                   std=np.asarray(d["std"], dtype=np.float64))
