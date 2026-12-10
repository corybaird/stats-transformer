import numpy as np
import pandas as pd

class RollingOriginEvaluator:
    """
    Evaluates forecast accuracy using metrics such as RMSE and MAE.
    Supports rolling-origin evaluations.

    Distinct from timeseries.utilities.ForecastEvaluator, which is
    instance-based and scores two columns of an existing DataFrame. This one
    is static and re-fits a model across expanding windows.
    """
    @staticmethod
    def calculate_rmse(actual, predicted):
        """
        Calculates Root Mean Squared Error.
        """
        return np.sqrt(np.mean((np.asarray(actual) - np.asarray(predicted)) ** 2, axis=0))

    @staticmethod
    def calculate_mae(actual, predicted):
        """
        Calculates Mean Absolute Error.
        """
        return np.mean(np.abs(np.asarray(actual) - np.asarray(predicted)), axis=0)

    @classmethod
    def evaluate_rolling_origin(cls, model_class, df, initial_train_size, steps, metric="rmse", forecaster=None, **model_kwargs):
        """
        Performs rolling-origin forecast evaluation.
        
        model_class: The model class to instantiate (e.g., VARModel). Must have `fit()` and `model` attribute.
        df: The full dataset (pandas DataFrame).
        initial_train_size: Number of observations to use for the first training window.
        steps: Forecast horizon for each roll.
        metric: 'rmse' or 'mae'.
        forecaster: Optional callable receiving (model, train_df, steps).
        model_kwargs: Additional arguments to pass to the model constructor.
        
        Returns:
            A numpy array of shape (neqs,) containing the average metric across all rolls.
        """
        total_obs = len(df)
        if initial_train_size + steps > total_obs:
            raise ValueError("Dataset too small for the specified initial_train_size and steps.")

        errors = []
        for i in range(initial_train_size, total_obs - steps + 1):
            train_df = df.iloc[:i].copy()
            test_df = df.iloc[i : i + steps].copy()
            
            # Instantiate and fit
            model = model_class(**model_kwargs)
            model.fit(train_df)
            
            # Forecast
            y_hist = train_df[model.target_variables].values
            if forecaster is not None:
                forecast_result = forecaster(model, train_df, steps)
            elif callable(getattr(model, "forecast", None)):
                forecast_result = model.forecast(y_hist, steps=steps)
            else:
                from stats_transformer.models.timeseries.reduced_form.forecasting import VARForecaster
                forecast_result = VARForecaster(model.model).forecast(y_hist, steps=steps)

            point_fc = forecast_result[0] if isinstance(forecast_result, tuple) else forecast_result
            point_fc = np.asarray(point_fc, dtype=float)
            actual = test_df[model.target_variables].values
            if point_fc.ndim == 1 and actual.shape[1] == 1:
                point_fc = point_fc[:, None]
            if point_fc.shape != actual.shape:
                raise ValueError(f"Forecast shape {point_fc.shape} does not match actual shape {actual.shape}")
            
            if metric == "rmse":
                err = cls.calculate_rmse(actual, point_fc)
            elif metric == "mae":
                err = cls.calculate_mae(actual, point_fc)
            else:
                raise ValueError(f"Unknown metric {metric}")
                
            errors.append(err)
            
        # Average the errors across all rolls
        return np.mean(errors, axis=0)


# ---------------------------------------------------------------------------
# Scoring pre-computed forecast panels
#
# The functions below take arrays (or a ForecastPanel) rather than a fitted
# model, so forecasts produced by any method can be scored on the same footing.
# Quantile forecasts are (n, q) arrays aligned with a (q,) vector of probability
# levels; point forecasts are (n,) arrays. CRPS is two times the mean pinball
# loss over the evaluated levels (the integral identity CRPS = 2 * integral of
# the pinball loss over tau, evaluated on the quantile grid).
# ---------------------------------------------------------------------------

from dataclasses import dataclass
from math import erf, sqrt

from scipy.stats import chi2


@dataclass
class ForecastPanel:
    """Observations, forecasts, an optional observation id and quantile levels."""

    obs: np.ndarray
    pred: np.ndarray
    id: np.ndarray = None
    prob: np.ndarray = None

    def __post_init__(self):
        self.obs = np.asarray(self.obs, dtype=float)
        self.pred = np.asarray(self.pred, dtype=float)
        if self.pred.ndim not in (1, 2):
            raise ValueError("pred must be (n,) for point forecasts or (n, q) for quantile forecasts")
        if self.pred.shape[0] != self.obs.shape[0]:
            raise ValueError("obs and pred must have the same number of rows")
        if self.id is not None:
            self.id = np.asarray(self.id)
            if self.id.shape != self.obs.shape:
                raise ValueError("id must have the same length as obs")
        if self.prob is not None:
            self.prob = np.asarray(self.prob, dtype=float)
            if self.pred.ndim != 2 or self.prob.shape != (self.pred.shape[1],):
                raise ValueError("prob must have one entry per column of pred")

    @property
    def is_quantile(self):
        return self.prob is not None

    def slice_dates(self, start, stop):
        """Keep rows with id in [start, stop] (inclusive)."""
        if self.id is None:
            raise ValueError("slice_dates requires an id array")
        mask = (self.id >= start) & (self.id <= stop)
        return ForecastPanel(self.obs[mask], self.pred[mask], None if self.id is None else self.id[mask], self.prob)

    @classmethod
    def from_dataframe(cls, df, obs_col, pred_cols, id_col=None, prob=None):
        """Build a panel from wide columns; one pred column per quantile level or a single point column."""
        pred_cols = [pred_cols] if isinstance(pred_cols, str) else list(pred_cols)
        return cls(df[obs_col].to_numpy(), df[pred_cols].to_numpy(), None if id_col is None else df[id_col].to_numpy(), prob)


def pinball(obs, pred, prob):
    """Mean pinball loss per quantile level; obs (n,), pred (n, q), prob (q,)."""
    diff = obs[:, None] - np.asarray(pred, dtype=float)
    prob = np.asarray(prob, dtype=float)[None, :]
    loss = np.where(diff < 0.0, (prob - 1.0) * diff, prob * diff)
    return np.mean(loss, axis=0)


def crps(obs, pred, prob):
    """Continuous ranked probability score as twice the mean pinball loss over the levels."""
    return float(2.0 * np.mean(pinball(obs, pred, prob)))


def mae(obs, pred):
    """Mean absolute error of a point forecast."""
    return float(np.mean(np.abs(np.asarray(obs) - np.asarray(pred))))


def rmse(obs, pred):
    """Root mean squared error of a point forecast."""
    return float(np.sqrt(np.mean((np.asarray(obs) - np.asarray(pred)) ** 2)))


def coverage(obs, pred, lower_idx, upper_idx):
    """Empirical coverage of a central interval given zero-based column indices in pred."""
    pred = np.asarray(pred, dtype=float)
    return float(np.mean((pred[:, lower_idx] < obs) & (obs < pred[:, upper_idx])))


def ace(obs, pred, prob, bounds=((1, 99), (5, 95), (10, 90))):
    """Average coverage error: nominal minus empirical coverage, in percentage points, per nominal (low, high) pair."""
    pred = np.asarray(pred, dtype=float)
    n_levels = pred.shape[1]
    values = []
    for low, high in bounds:
        l_idx = int(np.argmin(np.abs(prob - low / 100.0)))
        u_idx = int(np.argmin(np.abs(prob - high / 100.0)))
        values.append((high - low) - 100.0 * coverage(obs, pred, l_idx, u_idx))
    return values


def pips(obs, pred, prob, bounds=((1, 99), (5, 95), (10, 90))):
    """Pinball loss-based interval score per nominal (low, high) pair (mean of the two boundary pinball losses)."""
    pred = np.asarray(pred, dtype=float)
    pb = pinball(obs, pred, prob)
    values = []
    for low, high in bounds:
        l_idx = int(np.argmin(np.abs(prob - low / 100.0)))
        u_idx = int(np.argmin(np.abs(prob - high / 100.0)))
        values.append(float(np.mean([pb[l_idx], pb[u_idx]])))
    return values


def _hac_variance(x, lags):
    """Newey-West variance of the mean of x with `lags` lags."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    centered = x - x.mean()
    gamma = sum(np.dot(centered[t:], centered[: n - t]) / n for t in range(1, lags + 1))
    return (np.dot(centered, centered) + 2.0 * gamma) / n


def diebold_mariano(loss_a, loss_b, h=1):
    """Diebold-Mariano test of equal predictive accuracy on two loss series; returns (dm, pvalue) with HAC lag h-1."""
    d = np.asarray(loss_a, dtype=float) - np.asarray(loss_b, dtype=float)
    n = len(d)
    if n < 3:
        raise ValueError("Need at least three observations")
    var = _hac_variance(d, max(h - 1, 0))
    if var <= 0.0:
        return float("inf") if d.mean() > 0 else float("-inf"), 0.0
    dm = d.mean() / np.sqrt(var / n)
    pvalue = 2.0 * (1.0 - 0.5 * (1.0 + erf(abs(dm) / sqrt(2.0))))
    return float(dm), float(pvalue)


def clark_west(loss_a, loss_b, forecast_a, forecast_b, h=1):
    """Clark-West adjusted test of forecast_b against nested forecast_a; returns (cw, pvalue) with HAC lag h-1."""
    diff = np.asarray(forecast_a, dtype=float) - np.asarray(forecast_b, dtype=float)
    adjusted = np.asarray(loss_a, dtype=float) - np.asarray(loss_b, dtype=float) + diff ** 2
    n = len(adjusted)
    var = _hac_variance(adjusted, max(h - 1, 0))
    if var <= 0.0:
        return float("inf"), 0.0
    cw = adjusted.mean() / np.sqrt(var / n)
    return float(cw), float(2.0 * (1.0 - 0.5 * (1.0 + erf(abs(cw) / sqrt(2.0)))))


def giacomini_white(loss_benchmark, loss_forecast, lag=1):
    """Giacomini-White (2006) conditional predictive ability test via regression on the lagged loss differential; returns pvalue."""
    diff = np.asarray(loss_benchmark, dtype=float) - np.asarray(loss_forecast, dtype=float)
    n = len(diff)
    regressors = np.empty((n - lag, 2), dtype=float)
    regressors[:, 0] = diff[lag:]
    regressors[:, 1] = diff[:-lag] * regressors[:, 0]
    response = np.ones(n - lag, dtype=float)
    betas, _, _, _ = np.linalg.lstsq(regressors, response, rcond=None)
    sse = float(np.sum((response - regressors @ betas) ** 2))
    stat = (n - lag - sse) * float(np.sign(np.sum(diff[lag - 1 :])))
    return float(1.0 - chi2.cdf(stat, 1))


def _bootstrap_indices(n, n_boot, blocksize, rng):
    if blocksize == 1:
        return rng.integers(0, n, size=(n, n_boot))
    n_blocks = (n + blocksize - 1) // blocksize
    inds = np.empty((n, n_boot), dtype=np.int64)
    for b in range(n_boot):
        starts = rng.integers(0, n - blocksize + 1, size=n_blocks)
        for j, start in enumerate(starts):
            pos = j * blocksize
            inds[pos : pos + min(blocksize, n - pos), b] = np.arange(start, start + min(blocksize, n - pos))
    return inds


def model_confidence_set(losses, alpha=0.01, n_boot=10000, blocksize=1, seed=42):
    """Hansen-Lunde-Nason Model Confidence Set on a (n, m) matrix of loss series; returns (included indices, elimination p-values)."""
    losses = np.asarray(losses, dtype=float)
    n, m = losses.shape
    rng = np.random.default_rng(seed)
    boot_inds = _bootstrap_indices(n, n_boot, blocksize, rng)
    sample_loss = losses.mean(axis=0)
    boot_loss = np.empty((n_boot, m), dtype=float)
    for j in range(m):
        boot_loss[:, j] = losses[boot_inds, j].mean(axis=0) - sample_loss[j]
    mask = np.ones(m, dtype=bool)
    pvalues = []
    while mask.sum() > 1:
        obs_t = sample_loss - sample_loss[mask].mean()
        boot_t = boot_loss - boot_loss[:, mask].mean(axis=1, keepdims=True)
        se = np.sqrt(np.mean(boot_t ** 2, axis=0))
        zero = se == 0.0
        if zero.any():
            obs_t[zero] = np.where(obs_t[zero] == 0.0, 0.0, np.copysign(np.inf, obs_t[zero]))
            se[zero] = 1.0
        obs_t = np.where(mask, obs_t / se, -np.inf)
        boot_t = np.where(mask[None, :], boot_t / se[None, :], -np.inf)
        worst = int(np.argmax(obs_t))
        pval = float(np.mean(np.max(boot_t, axis=1) >= obs_t[worst]))
        pvalues.append(pval)
        if pval < alpha:
            mask[worst] = False
        else:
            break
    return [int(i) for i in np.flatnonzero(mask)], pvalues


def score_panels(panels, metrics=None, quantile_metrics=None, names=None):
    """Score a dict {name: ForecastPanel} into a tidy DataFrame with columns method, metric, value (and level for per-level metrics)."""
    metrics = metrics or {"mae": lambda p: mae(p.obs, p.pred), "rmse": lambda p: rmse(p.obs, p.pred)}
    quantile_metrics = quantile_metrics or {"pinball": lambda p: pinball(p.obs, p.pred, p.prob), "crps": lambda p: np.array([crps(p.obs, p.pred, p.prob)])}
    rows = []
    for name, panel in panels.items():
        if panel.is_quantile:
            for metric_name, fn in quantile_metrics.items():
                values = np.atleast_1d(fn(panel))
                for level, value in zip(panel.prob if len(values) > 1 else [None] * len(values), values):
                    rows.append({"method": name, "metric": metric_name, "level": level, "value": float(value)})
        else:
            for metric_name, fn in metrics.items():
                rows.append({"method": name, "metric": metric_name, "level": None, "value": float(fn(panel))})
    return pd.DataFrame(rows, columns=["method", "metric", "level", "value"])
