import itertools

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln
from scipy.stats import invwishart
from stats_transformer.models.base import ModelBase


def minnesota_prior_moments(n_vars, p, sigma_hat, lambda1, lambda2, lambda3, lambda4):
    """Minnesota prior moments shared by the conjugate BVAR models.

    Natural-conjugate (Kadiyala & Karlsson 1997) form: each equation's
    coefficient prior covariance is sigma_i^2 * V, so the Minnesota scaling
    sigma_i^2/sigma_j^2 lives entirely in V -- the entry for variable j's lag
    must be tightness/sigma_j^2 (Banbura, Giannone & Reichlin 2010;
    Koop & Korobilis 2010). V is shared across all equations (X is identical
    for every one), and column j is an own-lag regressor only in variable j's
    equation, so its tightness blends own and cross tightness across the
    system.
    """
    k = 1 + n_vars * p
    Lambda_prior = np.zeros((k, n_vars))
    for i in range(n_vars):
        Lambda_prior[1 + i, i] = 1.0

    V_diag = np.zeros(k)
    V_diag[0] = (sigma_hat.mean() * lambda4) ** 2
    for lag in range(1, p + 1):
        for j in range(n_vars):
            row = 1 + (lag - 1) * n_vars + j
            own_tightness = (lambda1 / (lag ** lambda3)) ** 2
            cross_tightness = own_tightness * (lambda2 ** 2)
            weighted_tightness = (own_tightness + (n_vars - 1) * cross_tightness) / n_vars if n_vars > 1 else own_tightness
            V_diag[row] = weighted_tightness / (sigma_hat[j] ** 2)

    return Lambda_prior, np.diag(V_diag)


def _log_multivariate_gamma(x, k):
    """Log multivariate gamma Gamma_k(x) for a k x k positive-definite matrix."""
    return k * (k - 1) / 4.0 * np.log(np.pi) + gammaln(x - 0.5 * np.arange(k)).sum()


def _build_soc_dummies(y, n_vars, p, mu):
    """Sum-of-coefficients dummy rows in the GLP (2015) divide convention."""
    y_bar = np.asarray(y, dtype=float).mean(axis=0)
    X_soc = np.zeros((n_vars, 1 + n_vars * p))
    Y_soc = np.zeros((n_vars, n_vars))
    for i in range(n_vars):
        for lag in range(1, p + 1):
            X_soc[i, 1 + (lag - 1) * n_vars + i] = y_bar[i] / mu
        Y_soc[i, i] = y_bar[i] / mu
    return X_soc, Y_soc


def _completed_square_posterior(X, y, Lambda_prior, V_prior, S_prior, nu_prior, X_soc=None, Y_soc=None):
    """Natural-conjugate NIW prior conditioned on SoC dummies, then data."""
    V_prior_inv = np.linalg.inv(V_prior)
    log_V_prior_inv = np.linalg.slogdet(V_prior_inv)[1]
    if X_soc is None:
        B_0, V_0_inv, S_0, nu_0 = Lambda_prior, V_prior_inv, S_prior, nu_prior
        log_V_0_inv = log_V_prior_inv
    else:
        V_0_inv = V_prior_inv + X_soc.T @ X_soc
        chol_precision = np.linalg.cholesky(V_prior_inv).T
        augmented_X = np.vstack([chol_precision, X_soc])
        augmented_y = np.vstack([chol_precision @ Lambda_prior, Y_soc])
        B_0 = np.linalg.lstsq(augmented_X, augmented_y, rcond=None)[0]
        E_soc = Y_soc - X_soc @ B_0
        D_soc = B_0 - Lambda_prior
        S_0 = S_prior + E_soc.T @ E_soc + D_soc.T @ V_prior_inv @ D_soc
        S_0 = 0.5 * (S_0 + S_0.T)
        nu_0 = nu_prior + X_soc.shape[0]
        # det(V_prior_inv + X_soc'X_soc) = det(V_prior_inv) det(I + X_soc V_prior X_soc')
        middle = np.eye(X_soc.shape[0]) + X_soc @ V_prior @ X_soc.T
        middle_sign, log_middle = np.linalg.slogdet(middle)
        log_V_0_inv = log_V_prior_inv + log_middle if middle_sign > 0 else -np.inf

    V_post_inv = V_0_inv + X.T @ X
    if X_soc is None:
        V_post = np.linalg.inv(V_post_inv)
        log_V_post_inv = np.linalg.slogdet(V_post_inv)[1]
        B_post = np.linalg.solve(V_post_inv, V_0_inv @ B_0 + X.T @ y)
    else:
        # The augmented design avoids a singular normal-equation solve at tiny mu.
        augmented_X_full = np.vstack([augmented_X, X])
        augmented_y_full = np.vstack([augmented_y, y])
        _, singular_values, Vt = np.linalg.svd(augmented_X_full, full_matrices=False)
        V_post = (Vt.T * (1.0 / singular_values ** 2)) @ Vt
        log_V_post_inv = 2.0 * np.log(singular_values).sum()
        B_post = np.linalg.lstsq(augmented_X_full, augmented_y_full, rcond=None)[0]
    E = y - X @ B_post
    D = B_post - B_0
    if X_soc is None:
        S_post = S_0 + E.T @ E + D.T @ V_0_inv @ D
    else:
        S_post = S_0 + E.T @ E + D.T @ V_prior_inv @ D + (X_soc @ D).T @ (X_soc @ D)
    S_post = 0.5 * (S_post + S_post.T)
    nu_post = nu_0 + X.shape[0]
    return {
        "B_0": B_0,
        "V_0_inv": V_0_inv,
        "log_V_0_inv": log_V_0_inv,
        "S_0": S_0,
        "nu_0": nu_0,
        "B_post": B_post,
        "V_post": V_post,
        "V_post_inv": V_post_inv,
        "log_V_post_inv": log_V_post_inv,
        "S_post": S_post,
        "nu_post": nu_post,
    }


def _log_marginal_likelihood_from_moments(V_0_inv, S_0, nu_0, V_post_inv, S_post, nu_post, n_vars, T, log_V_0_inv=None, log_V_post_inv=None):
    """GLP (2015) natural-conjugate NIW log marginal likelihood."""
    try:
        if log_V_0_inv is None:
            sign, log_V_0_inv = np.linalg.slogdet(V_0_inv)
            if sign <= 0:
                return -np.inf
        if log_V_post_inv is None:
            sign, log_V_post_inv = np.linalg.slogdet(V_post_inv)
            if sign <= 0:
                return -np.inf
        log_dets = []
        for matrix in (S_0, S_post):
            sign, log_det = np.linalg.slogdet(matrix)
            if sign <= 0 or not np.isfinite(log_det):
                return -np.inf
            log_dets.append(log_det)
        log_S_0, log_S_post = log_dets
        if not np.isfinite(log_V_0_inv) or not np.isfinite(log_V_post_inv):
            return -np.inf
        log_ml = (
            -0.5 * n_vars * T * np.log(np.pi)
            + 0.5 * n_vars * (log_V_0_inv - log_V_post_inv)
            + 0.5 * nu_0 * log_S_0
            - 0.5 * nu_post * log_S_post
            + _log_multivariate_gamma(0.5 * nu_post, n_vars)
            - _log_multivariate_gamma(0.5 * nu_0, n_vars)
        )
    except (np.linalg.LinAlgError, ValueError, FloatingPointError):
        return -np.inf
    return float(log_ml) if np.isfinite(log_ml) else -np.inf


class BVARModel(ModelBase):
    """Bayesian VAR with Minnesota-style priors."""

    _is_multivariate = True

    def __init__(self, target_variables=None, date_column=None, lags=1, lambda1=0.2, lambda2=0.5, lambda3=1.0, lambda4=100.0, n_draws=1000, seed=42, mu=None, optimize_hyperparameters=False, hyperparameter_bounds=None, hyperparameter_grid=None, include_soc=False, **kwargs):
        super().__init__(**kwargs)
        model_params = self.params.get("model", {})
        self.target_variables = target_variables or getattr(self, "target_variables", []) or model_params.get("target_variables") or model_params.get("independent_variables", [])
        self.date_column = date_column or model_params.get("date_column")
        self.time_column = self.date_column
        self.lags = model_params.get("lags", lags)
        self.lambda1 = model_params.get("lambda1", lambda1)
        self.lambda2 = model_params.get("lambda2", lambda2)
        self.lambda3 = model_params.get("lambda3", lambda3)
        self.lambda4 = model_params.get("lambda4", lambda4)
        self.n_draws = model_params.get("n_draws", n_draws)
        self.seed = model_params.get("seed", seed)
        self.mu = self._validate_mu(model_params.get("mu", mu))
        self.optimize_hyperparameters = model_params.get("optimize_hyperparameters", optimize_hyperparameters)
        self.hyperparameter_bounds = model_params.get("hyperparameter_bounds", hyperparameter_bounds)
        self.hyperparameter_grid = model_params.get("hyperparameter_grid", hyperparameter_grid)
        self.include_soc = model_params.get("include_soc", include_soc)
        self.hyperparameter_selection = None
        self.X_soc = None
        self.Y_soc = None
        self.B_0 = None
        self.V_0_inv = None
        self.log_V_0_inv = None
        self.S_0 = None
        self.nu_0 = None
        self.B_post = None
        self.V_post_inv = None
        self.log_V_post_inv = None
        self.S_post = None
        self.nu_post = None
        self.posterior_B_mean = None
        self.posterior_V = None
        self.posterior_S = None
        self.posterior_nu = None
        self.B_draws = None
        self.Sigma_draws = None

    @staticmethod
    def _validate_mu(mu):
        if mu is None:
            return None
        if isinstance(mu, (bool, np.bool_)) or not isinstance(mu, (int, float, np.integer, np.floating)) or not np.isfinite(mu) or mu <= 0:
            raise ValueError("mu must be a finite positive number or None")
        return float(mu)

    def _get_required_columns(self):
        cols = list(self.target_variables)
        if self.date_column and self.date_column not in cols:
            cols.append(self.date_column)
        return cols

    def build_model(self):
        """Build the underlying model object from the loaded data."""
        if self.df_clean is None:
            raise ValueError("No cleaned data available")
        if self.date_column and self.date_column in self.df_clean.columns:
            self.df_clean = self.df_clean.sort_values(self.date_column)

        Y = self.df_clean[self.target_variables].to_numpy(dtype=float)
        n_obs_total, n_vars = Y.shape
        p = self.lags

        if self.optimize_hyperparameters:
            include_soc = self.mu is not None or self.include_soc
            self.hyperparameter_selection = self.select_hyperparameters(
                self.df_clean,
                self.target_variables,
                date_column=self.date_column,
                lags=p,
                lambda2=self.lambda2,
                lambda3=self.lambda3,
                lambda4=self.lambda4,
                include_soc=include_soc,
                grid=self.hyperparameter_grid,
                bounds_log10=self.hyperparameter_bounds,
            )
            self.lambda1 = self.hyperparameter_selection["lambda1"]
            if include_soc:
                self.mu = self.hyperparameter_selection["mu"]

        y, X = self._build_design_matrices(Y, p)
        T, k = X.shape
        sigma_hat = self._ar1_residual_std(Y)
        Lambda_prior, V_prior = minnesota_prior_moments(n_vars, p, sigma_hat, self.lambda1, self.lambda2, self.lambda3, self.lambda4)
        S_prior = np.diag(sigma_hat ** 2)
        nu_prior = n_vars + 2

        self.X_soc, self.Y_soc = (None, None) if self.mu is None else _build_soc_dummies(y, n_vars, p, self.mu)
        moments = _completed_square_posterior(X, y, Lambda_prior, V_prior, S_prior, nu_prior, self.X_soc, self.Y_soc)
        self.B_0 = moments["B_0"]
        self.V_0_inv = moments["V_0_inv"]
        self.log_V_0_inv = moments["log_V_0_inv"]
        self.S_0 = moments["S_0"]
        self.nu_0 = moments["nu_0"]
        self.B_post = moments["B_post"]
        self.V_post_inv = moments["V_post_inv"]
        self.log_V_post_inv = moments["log_V_post_inv"]
        self.S_post = moments["S_post"]
        self.nu_post = moments["nu_post"]

        self.posterior_B_mean = moments["B_post"]
        self.posterior_V = moments["V_post"]
        self.posterior_S = moments["S_post"]
        self.posterior_nu = moments["nu_post"]
        self.n_vars = n_vars
        self.n_obs = T

        self._draw_posterior()

        self.model = {"B_mean": self.posterior_B_mean, "V": self.posterior_V, "S": self.posterior_S, "nu": self.posterior_nu}
        return self.model

    @staticmethod
    def _build_design_matrices(Y, p):
        T_total = Y.shape[0]
        n_vars = Y.shape[1]
        T = T_total - p
        y = Y[p:]
        X_lags = np.column_stack([Y[p - lag: T_total - lag] for lag in range(1, p + 1)])
        X = np.column_stack([np.ones(T), X_lags])
        return y, X

    @staticmethod
    def _ar1_residual_std(Y):
        sigmas = np.zeros(Y.shape[1])
        for i in range(Y.shape[1]):
            series = Y[:, i]
            y_t, y_lag = series[1:], series[:-1]
            X = np.column_stack([np.ones(len(y_lag)), y_lag])
            coef, *_ = np.linalg.lstsq(X, y_t, rcond=None)
            resid = y_t - X @ coef
            sigmas[i] = np.std(resid, ddof=X.shape[1]) if len(resid) > X.shape[1] else np.std(resid) + 1e-6
        return np.maximum(sigmas, 1e-6)

    def _draw_posterior(self):
        rng = np.random.default_rng(self.seed)
        n_vars, k = self.n_vars, self.posterior_B_mean.shape[0]
        self.Sigma_draws = invwishart.rvs(df=self.posterior_nu, scale=self.posterior_S, size=self.n_draws, random_state=rng)
        if self.n_draws == 1:
            self.Sigma_draws = self.Sigma_draws[None, ...]
        self.B_draws = np.zeros((self.n_draws, k, n_vars))
        chol_V = np.linalg.cholesky(self.posterior_V)
        for d in range(self.n_draws):
            Sigma_d = self.Sigma_draws[d]
            Z = rng.standard_normal((k, n_vars))
            chol_Sigma = np.linalg.cholesky(Sigma_d)
            self.B_draws[d] = self.posterior_B_mean + chol_V @ Z @ chol_Sigma.T

    def log_marginal_likelihood(self):
        """Closed-form GLP (2015) log marginal likelihood of the fitted prior."""
        if self.model is None or self.B_0 is None:
            raise ValueError("Model not trained")
        return _log_marginal_likelihood_from_moments(
            self.V_0_inv,
            self.S_0,
            self.nu_0,
            self.V_post_inv,
            self.S_post,
            self.nu_post,
            self.n_vars,
            self.n_obs,
            log_V_0_inv=self.log_V_0_inv,
            log_V_post_inv=self.log_V_post_inv,
        )

    @classmethod
    def _posterior_moments_and_log_ml(cls, Y, lags, lambda1, lambda2, lambda3, lambda4, mu):
        """Posterior moments and log ML without posterior draws."""
        y, X = cls._build_design_matrices(Y, lags)
        n_vars = Y.shape[1]
        sigma_hat = cls._ar1_residual_std(Y)
        Lambda_prior, V_prior = minnesota_prior_moments(n_vars, lags, sigma_hat, lambda1, lambda2, lambda3, lambda4)
        S_prior = np.diag(sigma_hat ** 2)
        nu_prior = n_vars + 2
        X_soc, Y_soc = (None, None) if mu is None else _build_soc_dummies(y, n_vars, lags, mu)
        moments = _completed_square_posterior(X, y, Lambda_prior, V_prior, S_prior, nu_prior, X_soc, Y_soc)
        log_ml = _log_marginal_likelihood_from_moments(
            moments["V_0_inv"],
            moments["S_0"],
            moments["nu_0"],
            moments["V_post_inv"],
            moments["S_post"],
            moments["nu_post"],
            n_vars,
            X.shape[0],
            log_V_0_inv=moments["log_V_0_inv"],
            log_V_post_inv=moments["log_V_post_inv"],
        )
        return moments, log_ml

    @staticmethod
    def _selection_data(data, target_variables, date_column):
        if isinstance(data, pd.DataFrame):
            frame = data
            columns = [column for column in frame.columns if column != date_column] if target_variables is None else list(target_variables)
            missing = [column for column in columns if column not in frame.columns]
            if missing:
                raise ValueError(f"Required columns missing: {missing}")
            required_columns = list(columns)
            if date_column and date_column in frame.columns:
                required_columns.append(date_column)
            frame = frame.dropna(subset=required_columns)
            if date_column and date_column in frame.columns:
                frame = frame.sort_values(date_column)
            return frame[columns].to_numpy(dtype=float)
        Y = np.asarray(data, dtype=float)
        if Y.ndim != 2:
            raise ValueError("data must be a 2-dimensional array or a DataFrame")
        if target_variables is not None and len(target_variables) not in (0, Y.shape[1]):
            raise ValueError("target_variables must match the columns of data")
        return Y

    @staticmethod
    def _normalize_hyperparameter_grid(grid, include_soc):
        defaults = {
            "lambda1": np.unique(np.concatenate([np.logspace(-3, 1, 9), [0.2]])),
            "mu": np.unique(np.concatenate([np.logspace(-3, 1, 9), [0.8]])),
        }
        keys = ("lambda1", "mu") if include_soc else ("lambda1",)
        if grid is None:
            return {key: defaults[key] for key in keys}
        if not isinstance(grid, dict):
            raise ValueError("hyperparameter_grid must be a mapping of hyperparameter names to grids")
        normalized = {}
        for key in keys:
            values = grid.get(key, grid.get("lambda") if key == "lambda1" else None)
            if values is None:
                values = defaults[key]
            raw_values = np.asarray(values, dtype=object)
            if raw_values.size == 0 or any(isinstance(value, (bool, np.bool_)) for value in raw_values.flat):
                raise ValueError(f"hyperparameter_grid[{key!r}] must contain only finite positive numbers")
            values = np.asarray(values, dtype=float)
            if not np.isfinite(values).all() or (values <= 0).any():
                raise ValueError(f"hyperparameter_grid[{key!r}] must contain only finite positive numbers")
            normalized[key] = np.unique(values)
        return normalized

    @staticmethod
    def _normalize_bounds_log10(bounds_log10, include_soc):
        defaults = {"lambda1": (-4.0, 2.0), "mu": (-4.0, 2.0)}
        keys = ("lambda1", "mu") if include_soc else ("lambda1",)
        if bounds_log10 is None:
            return {key: defaults[key] for key in keys}
        if isinstance(bounds_log10, dict):
            raw = {key: bounds_log10.get(key, bounds_log10.get("lambda") if key == "lambda1" else defaults[key]) for key in keys}
        else:
            values = list(bounds_log10)
            if len(values) == 2 and np.isscalar(values[0]) and np.isscalar(values[1]):
                raw = {"lambda1": tuple(values)}
                if include_soc:
                    raw["mu"] = defaults["mu"]
            else:
                if len(values) != len(keys):
                    raise ValueError("bounds_log10 must provide one (low, high) pair per selected hyperparameter")
                raw = dict(zip(keys, values))
        normalized = {}
        for key in keys:
            low, high = raw[key]
            if isinstance(low, (bool, np.bool_)) or isinstance(high, (bool, np.bool_)):
                raise ValueError("bounds_log10 must be finite with low < high")
            low, high = float(low), float(high)
            if not np.isfinite(low) or not np.isfinite(high) or low >= high:
                raise ValueError("bounds_log10 must be finite with low < high")
            normalized[key] = (low, high)
        return normalized

    @staticmethod
    def _grid_within_bounds(values, bounds):
        low, high = bounds
        log_values = np.clip(np.log10(values), low, high)
        return np.unique(10.0 ** log_values)

    @staticmethod
    def _clip_log10(value, bounds):
        low, high = bounds
        return float(np.clip(value, low, high))

    @classmethod
    def select_hyperparameters(cls, data, target_variables, date_column=None, lags=1, lambda2=0.5, lambda3=1.0, lambda4=100.0, include_soc=False, grid=None, bounds_log10=None):
        """Deterministically select lambda1 (and mu) by GLP marginal likelihood."""
        Y = cls._selection_data(data, target_variables, date_column)
        grids = cls._normalize_hyperparameter_grid(grid, include_soc)
        bounds = cls._normalize_bounds_log10(bounds_log10, include_soc)
        keys = ("lambda1", "mu") if include_soc else ("lambda1",)
        search_grids = {key: cls._grid_within_bounds(grids[key], bounds[key]) for key in keys}

        def evaluate(values):
            lambda1 = float(values[0])
            mu = float(values[1]) if include_soc else None
            try:
                _, log_ml = cls._posterior_moments_and_log_ml(Y, lags, lambda1, lambda2, lambda3, lambda4, mu)
            except (np.linalg.LinAlgError, ValueError, FloatingPointError):
                return -np.inf
            return log_ml

        best_values = None
        best_log_ml = -np.inf
        for values in itertools.product(*(search_grids[key] for key in keys)):
            log_ml = evaluate(values)
            if log_ml > best_log_ml:
                best_values, best_log_ml = values, log_ml
        if best_values is None:
            best_values = tuple(search_grids[key][0] for key in keys)

        def objective(log_values):
            return -evaluate(10.0 ** np.asarray(log_values))

        result = minimize(
            objective,
            np.log10(np.asarray(best_values, dtype=float)),
            method="L-BFGS-B",
            bounds=[bounds[key] for key in keys],
        )
        candidate_log10 = tuple(cls._clip_log10(value, bounds[key]) for value, key in zip(result.x, keys))
        candidate = tuple(10.0 ** value for value in candidate_log10)
        candidate_log_ml = evaluate(candidate)
        if result.success and np.isfinite(candidate_log_ml) and candidate_log_ml >= best_log_ml:
            selected, selected_log_ml = candidate, candidate_log_ml
        else:
            selected_log10 = tuple(cls._clip_log10(value, bounds[key]) for value, key in zip(np.log10(best_values), keys))
            selected = tuple(10.0 ** value for value in selected_log10)
            selected_log_ml = evaluate(selected)

        return {
            "lambda1": float(selected[0]),
            "mu": float(selected[1]) if include_soc else None,
            "log_ml": float(selected_log_ml),
            "grid_best_log_ml": float(best_log_ml),
            "optimizer_message": str(result.message),
        }

    def forecast_draws(self, y=None, steps=10, seed=None):
        """Simulate posterior-predictive forecasts from the fitted BVAR."""
        if self.B_draws is None or self.Sigma_draws is None:
            raise ValueError("Model not trained")
        if isinstance(steps, (bool, np.bool_)) or not isinstance(steps, (int, np.integer)) or steps < 1:
            raise ValueError("steps must be a positive integer")

        if y is None:
            y = self.df_clean[self.target_variables]
        y = np.asarray(y, dtype=float)
        if y.ndim != 2 or y.shape[0] < self.lags or y.shape[1] != self.n_vars:
            raise ValueError(f"y must have at least {self.lags} rows and {self.n_vars} columns")
        if not np.isfinite(y[-self.lags:]).all():
            raise ValueError("y must contain only finite values")

        if seed is not None:
            rng = np.random.default_rng(seed)
        elif self.seed is None:
            rng = np.random.default_rng()
        else:
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, 1]))
        p = self.lags
        draws = np.empty((self.n_draws, steps, self.n_vars))
        for d in range(self.n_draws):
            B = self.B_draws[d]
            chol_Sigma = np.linalg.cholesky(self.Sigma_draws[d])
            history = np.empty((p + steps, self.n_vars))
            history[:p] = y[-p:]
            for h in range(steps):
                lagged = history[h : h + p][::-1].reshape(-1)
                history[p + h] = B[0] + lagged @ B[1:] + chol_Sigma @ rng.standard_normal(self.n_vars)
            draws[d] = history[p:]
        return draws

    def forecast(self, y=None, steps=10, alpha=0.05, seed=None):
        """Return posterior-predictive mean forecasts and credible intervals."""
        if not 0 < alpha < 1:
            raise ValueError("alpha must be between 0 and 1")
        draws = self.forecast_draws(y=y, steps=steps, seed=seed)
        point = np.mean(draws, axis=0)
        lower = np.quantile(draws, alpha / 2.0, axis=0)
        upper = np.quantile(draws, 1.0 - alpha / 2.0, axis=0)
        return point, lower, upper

    def get_summary(self):
        """Return a text summary of the fitted model."""
        if self.model is None:
            raise ValueError("Model not trained")
        return f"Conjugate BVAR (Minnesota prior): n_vars={self.n_vars}, lags={self.lags}, n_obs={self.n_obs}, n_draws={self.n_draws}, lambda1={self.lambda1}"

    def get_model_metrics(self):
        """Return key fit metrics as a dictionary."""
        if self.model is None:
            raise ValueError("Model not trained")
        return {
            "n_vars": self.n_vars,
            "lags": self.lags,
            "n_obs": self.n_obs,
            "n_draws": self.n_draws,
            "lambda1": self.lambda1,
            "lambda2": self.lambda2,
            "lambda3": self.lambda3,
            "lambda4": self.lambda4,
            "mu": self.mu,
            "log_marginal_likelihood": self.log_marginal_likelihood(),
            "posterior_nu": float(self.posterior_nu),
        }

    def compute_irf(self, horizon=10, response=None, shock=None):
        """Compute impulse responses from the BVAR estimate."""
        if self.B_draws is None:
            raise ValueError("Model not trained")
        n_vars, p = self.n_vars, self.lags
        response_idx = self.target_variables.index(response) if response else 0
        shock_idx = self.target_variables.index(shock) if shock else 0

        rows = []
        for h in range(horizon + 1):
            draws_h = np.zeros(self.n_draws)
            for d in range(self.n_draws):
                B = self.B_draws[d]
                Sigma = self.Sigma_draws[d]
                companion, shock_vec = self._companion_form(B, Sigma, n_vars, p, shock_idx)
                irf_matrix = np.linalg.matrix_power(companion, h)
                draws_h[d] = (irf_matrix @ shock_vec)[response_idx]
            estimate = float(np.mean(draws_h))
            lower, upper = float(np.percentile(draws_h, 16)), float(np.percentile(draws_h, 84))
            rows.append({"horizon": h, "response": response, "shock": shock, "estimate": estimate, "std_error": float(np.std(draws_h)), "lower": lower, "upper": upper})
        return pd.DataFrame(rows)

    def _companion_form(self, B, Sigma, n_vars, p, shock_idx):
        A_coefs = B[1:].T.reshape(n_vars, p, n_vars)
        top = np.column_stack([A_coefs[:, lag, :] for lag in range(p)])
        companion = np.zeros((n_vars * p, n_vars * p))
        companion[:n_vars, :] = top
        if p > 1:
            companion[n_vars:, : n_vars * (p - 1)] = np.eye(n_vars * (p - 1))
        chol_Sigma = np.linalg.cholesky(Sigma)
        shock_vec = np.zeros(n_vars * p)
        shock_vec[:n_vars] = chol_Sigma[:, shock_idx]
        return companion, shock_vec

    def run(self, data):
        """Run the full workflow end to end."""
        self.fit(data)
        return self.get_model_metadata()
