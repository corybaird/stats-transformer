import numpy as np
import pandas as pd
import pytest
from scipy.stats import invwishart
from statsmodels.tsa.api import VAR
from stats_transformer.models.timeseries.reduced_form.bvar import BVARModel, _log_multivariate_gamma, minnesota_prior_moments
from examples.academic.jarocinski_karadi_2020 import JarocinskiKaradi2020Replication

def _simulate_var(seed=42, n=300, n_vars=3, p=2):
    np.random.seed(seed)
    A1 = np.array([[0.5, 0.1, 0.0], [0.0, 0.4, 0.1], [0.05, 0.0, 0.3]])
    A2 = np.array([[0.1, 0.0, 0.0], [0.0, 0.05, 0.0], [0.0, 0.0, 0.05]])
    Y = np.zeros((n, n_vars))
    for t in range(2, n):
        Y[t] = A1 @ Y[t - 1] + A2 @ Y[t - 2] + np.random.multivariate_normal(mean=[0] * n_vars, cov=np.eye(n_vars) * 0.3)
    df = pd.DataFrame(Y, columns=["y1", "y2", "y3"])
    df["date"] = pd.date_range("2000-01-01", periods=n, freq="D")
    return df, Y

def test_bvar_posterior_mean_converges_to_ols_under_loose_prior():
    df, Y = _simulate_var()
    model = BVARModel(target_variables=["y1", "y2", "y3"], date_column="date", lags=2, lambda1=1e6, lambda2=1.0, lambda3=1.0, lambda4=1e6, n_draws=200)
    model.fit(df)

    ols = VAR(Y).fit(2)
    np.testing.assert_allclose(model.posterior_B_mean, ols.params, atol=1e-6)

def test_bvar_irf_credible_bands_bracket_ols_point_estimate():
    df, Y = _simulate_var()
    model = BVARModel(target_variables=["y1", "y2", "y3"], date_column="date", lags=2, lambda1=1e6, lambda2=1.0, lambda3=1.0, lambda4=1e6, n_draws=1000)
    model.fit(df)
    irf = model.compute_irf(horizon=8, response="y1", shock="y1")

    ols = VAR(Y).fit(2)
    ols_irf = ols.irf(8).orth_irfs[:, 0, 0]

    brackets = (irf["lower"].to_numpy() <= ols_irf) & (ols_irf <= irf["upper"].to_numpy())
    assert brackets.all()

def test_bvar_tighter_prior_shrinks_toward_prior_mean():
    # The Minnesota prior mean is a random walk (own-lag-1 coefficient = 1,
    # everything else = 0), so a tighter prior pulls the posterior toward
    # that prior mean, not toward zero -- own-lag-1 coefficients should move
    # closer to 1 and all other coefficients closer to 0 as lambda1 shrinks.
    df, _ = _simulate_var()
    loose = BVARModel(target_variables=["y1", "y2", "y3"], date_column="date", lags=2, lambda1=10.0, lambda2=1.0, lambda3=1.0, lambda4=100.0, n_draws=50)
    loose.fit(df)
    tight = BVARModel(target_variables=["y1", "y2", "y3"], date_column="date", lags=2, lambda1=0.01, lambda2=0.1, lambda3=1.0, lambda4=100.0, n_draws=50)
    tight.fit(df)

    prior_mean = loose.posterior_B_mean * 0
    for i in range(3):
        prior_mean[1 + i, i] = 1.0

    loose_dist = np.linalg.norm(loose.posterior_B_mean - prior_mean)
    tight_dist = np.linalg.norm(tight.posterior_B_mean - prior_mean)
    assert tight_dist < loose_dist

def test_bvar_posterior_draws_have_expected_shape():
    df, _ = _simulate_var()
    n_draws = 50
    model = BVARModel(target_variables=["y1", "y2", "y3"], date_column="date", lags=2, n_draws=n_draws)
    model.fit(df)
    k = 1 + 3 * 2
    assert model.B_draws.shape == (n_draws, k, 3)
    assert model.Sigma_draws.shape == (n_draws, 3, 3)
    for sigma in model.Sigma_draws:
        eigvals = np.linalg.eigvalsh(sigma)
        assert (eigvals > 0).all()


@pytest.mark.parametrize("lags", [1, 2])
def test_bvar_forecasts_are_reproducible_and_preserve_posterior_draws(lags):
    df, Y = _simulate_var(n=120)
    targets = ["y1", "y2", "y3"]
    model = BVARModel(target_variables=targets, date_column="date", lags=lags, n_draws=40)
    model.fit(df)
    B_draws = model.B_draws.copy()
    Sigma_draws = model.Sigma_draws.copy()

    draws = model.forecast_draws(steps=4, seed=123)
    same_draws = model.forecast_draws(y=df[targets], steps=4, seed=123)
    different_draws = model.forecast_draws(y=Y, steps=4, seed=124)
    point, lower, upper = model.forecast(y=Y, steps=4, seed=123)

    assert draws.shape == (40, 4, 3)
    assert point.shape == lower.shape == upper.shape == (4, 3)
    assert np.isfinite(draws).all()
    assert np.isfinite(point).all()
    assert np.isfinite(lower).all()
    assert np.isfinite(upper).all()
    assert (lower <= upper).all()
    np.testing.assert_array_equal(draws, same_draws)
    assert not np.array_equal(draws, different_draws)
    np.testing.assert_allclose(point, draws.mean(axis=0))
    np.testing.assert_array_equal(model.B_draws, B_draws)
    np.testing.assert_array_equal(model.Sigma_draws, Sigma_draws)
    for sigma in model.Sigma_draws:
        np.testing.assert_allclose(sigma, sigma.T)
        assert (np.linalg.eigvalsh(sigma) > 0).all()


def test_bvar_forecast_allows_unseeded_model():
    df, _ = _simulate_var(n=80)
    model = BVARModel(target_variables=["y1", "y2", "y3"], date_column="date", lags=2, n_draws=10, seed=None)
    model.fit(df)

    draws = model.forecast_draws(steps=2)
    point, lower, upper = model.forecast(steps=2)

    assert draws.shape == (10, 2, 3)
    assert point.shape == lower.shape == upper.shape == (2, 3)
    assert np.isfinite(draws).all()
    assert np.isfinite(point).all()
    assert np.isfinite(lower).all()
    assert np.isfinite(upper).all()


def test_bvar_forecast_input_validation():
    targets = ["y1", "y2", "y3"]
    unfitted = BVARModel(target_variables=targets, lags=2, n_draws=5)
    with pytest.raises(ValueError, match="Model not trained"):
        unfitted.forecast_draws()

    df, _ = _simulate_var(n=80)
    model = BVARModel(target_variables=targets, date_column="date", lags=2, n_draws=5)
    model.fit(df)
    for steps in (0, -1, 1.5, "2", True):
        with pytest.raises(ValueError, match="steps"):
            model.forecast_draws(steps=steps)
    with pytest.raises(ValueError, match="y must"):
        model.forecast_draws(y=np.ones((1, 3)))
    with pytest.raises(ValueError, match="y must"):
        model.forecast_draws(y=np.ones((2, 2)))
    with pytest.raises(ValueError, match="y must"):
        model.forecast_draws(y=np.ones(2))
    for non_finite in (np.nan, np.inf):
        y = np.ones((2, 3))
        y[-1, 0] = non_finite
        with pytest.raises(ValueError, match="finite"):
            model.forecast_draws(y=y)
    for alpha in (0, 1, -0.1, 1.1):
        with pytest.raises(ValueError, match="alpha"):
            model.forecast(alpha=alpha)


def test_bvar_posterior_predictive_mean_matches_var_under_loose_prior():
    df, Y = _simulate_var()
    model = BVARModel(target_variables=["y1", "y2", "y3"], date_column="date", lags=2, lambda1=1e6, lambda2=1.0, lambda3=1.0, lambda4=1e6, n_draws=2000)
    model.fit(df)

    point, _, _ = model.forecast(y=Y, steps=3, seed=123)
    expected = VAR(Y).fit(2).forecast(Y[-2:], steps=3)

    # With 2,000 draws, 0.15 is a loose Monte Carlo tolerance that also
    # accommodates the small posterior-versus-OLS parameter difference.
    np.testing.assert_allclose(point, expected, atol=0.15, rtol=0)


def test_bvar_minnesota_prior_variance_matches_hand_computation():
    # Kadiyala & Karlsson (1997) natural-conjugate form: each equation's
    # coefficient prior covariance is sigma_i^2 * V, so the Minnesota
    # scaling sigma_i^2/sigma_j^2 requires V entries tightness/sigma_j^2,
    # not tightness*sigma_j^2. Expected V computed by hand for
    # sigma_hat = [2, 0.5].
    sigma_hat = np.array([2.0, 0.5])
    Lambda_prior, V_prior = minnesota_prior_moments(2, 1, sigma_hat, lambda1=0.2, lambda2=0.5, lambda3=1.0, lambda4=100.0)

    expected = np.zeros(3)
    expected[0] = (sigma_hat.mean() * 100.0) ** 2
    for j in range(2):
        own = 0.2 ** 2
        cross = own * 0.5 ** 2
        weighted = (own + cross) / 2.0
        expected[1 + j] = weighted / sigma_hat[j] ** 2
    np.testing.assert_allclose(np.diag(V_prior), expected, rtol=1e-12)
    assert Lambda_prior[1, 0] == 1.0 and Lambda_prior[2, 1] == 1.0
    np.testing.assert_allclose(Lambda_prior, np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]))

def test_bvar_posterior_mean_is_scale_equivariant():
    # Rescaling variable y1 by c must scale the coefficients on y1 by 1/c
    # and the equation for y1 by c: the posterior is equivariant to units.
    # With sigma_j^2 multiplied in, the prior itself changes under rescaling
    # and the equivariance breaks.
    df, _ = _simulate_var()
    c = 10.0
    df_c = df.copy()
    df_c["y1"] = df_c["y1"] * c

    model = BVARModel(target_variables=["y1", "y2", "y3"], date_column="date", lags=2, lambda4=1e6, n_draws=10)
    model.fit(df)
    model_c = BVARModel(target_variables=["y1", "y2", "y3"], date_column="date", lags=2, lambda4=1e6, n_draws=10)
    model_c.fit(df_c)

    base, scaled = model.posterior_B_mean, model_c.posterior_B_mean
    rows_y1 = [1, 4]  # lag-1 and lag-2 rows of y1's own lags
    mask = np.ones(base.shape[0], dtype=bool)
    mask[rows_y1] = False
    np.testing.assert_allclose(scaled[rows_y1][:, 1:], base[rows_y1][:, 1:] / c, rtol=1e-8)
    np.testing.assert_allclose(scaled[rows_y1][:, 0], base[rows_y1][:, 0], rtol=1e-8)
    np.testing.assert_allclose(scaled[mask][:, 0], base[mask][:, 0] * c, rtol=1e-8)

def test_bvar_run_returns_metadata():
    df, _ = _simulate_var(n=150)
    model = BVARModel(target_variables=["y1", "y2", "y3"], date_column="date", lags=1, n_draws=50)
    metadata = model.run(df)
    assert "metrics" in metadata
    assert metadata["metrics"]["lags"] == 1

def test_jarocinski_karadi_2020_replication():
    result = JarocinskiKaradi2020Replication().run()
    assert "metrics" in result
    assert result["classification"] in ("information shock (mp1 and sp500 co-move)", "monetary policy shock (mp1 and sp500 move oppositely)")
    assert not result["irf_sp500_to_mp1"].empty


def _random_walk_data(seed=3, n=80):
    rng = np.random.default_rng(seed)
    Y = 1000.0 + np.cumsum(rng.normal(0.0, 1.0, (n, 2)), axis=0)
    df = pd.DataFrame(Y, columns=["y1", "y2"])
    df["date"] = pd.date_range("2000-01-01", periods=n, freq="D")
    return df


def _mniw_log_density(B, Sigma, B_mean, V, S, nu):
    n_vars, k = B.shape[1], B.shape[0]
    D = B - B_mean
    V_inv, Sigma_inv = np.linalg.inv(V), np.linalg.inv(Sigma)
    log_p_sigma = (
        0.5 * nu * np.log(np.linalg.det(S))
        - 0.5 * nu * n_vars * np.log(2.0)
        - _log_multivariate_gamma(0.5 * nu, n_vars)
        - 0.5 * (nu + n_vars + 1) * np.log(np.linalg.det(Sigma))
        - 0.5 * np.trace(S @ Sigma_inv)
    )
    log_p_B = (
        -0.5 * k * n_vars * np.log(2.0 * np.pi)
        - 0.5 * n_vars * np.log(np.linalg.det(V))
        - 0.5 * k * np.log(np.linalg.det(Sigma))
        - 0.5 * np.trace(Sigma_inv @ D.T @ V_inv @ D)
    )
    return log_p_sigma + log_p_B


def _var_log_likelihood(X, y, B, Sigma):
    E = y - X @ B
    T, n_vars = y.shape
    return (
        -0.5 * n_vars * T * np.log(2.0 * np.pi)
        - 0.5 * T * np.log(np.linalg.det(Sigma))
        - 0.5 * np.trace(np.linalg.inv(Sigma) @ E.T @ E)
    )


@pytest.mark.parametrize("mu", [None, 0.8])
def test_bvar_glp_log_ml_matches_brute_force_bayes_identity(mu):
    df, _ = _simulate_var(seed=11, n=100)
    targets = ["y1", "y2", "y3"]
    model = BVARModel(target_variables=targets, date_column="date", lags=2, mu=mu, n_draws=2)
    model.fit(df)
    Y = df[targets].to_numpy(dtype=float)
    y, X = model._build_design_matrices(Y, model.lags)
    V_0 = np.linalg.inv(model.V_0_inv)
    V_post = np.linalg.inv(model.V_post_inv)
    E = y - X @ model.posterior_B_mean

    identities = []
    for seed in (1, 2):
        rng = np.random.default_rng(seed)
        B = model.posterior_B_mean + 0.2 * rng.standard_normal(model.posterior_B_mean.shape)
        W = rng.standard_normal((model.n_vars, model.n_vars))
        Sigma = 0.25 * E.T @ E + W @ W.T
        log_prior = _mniw_log_density(B, Sigma, model.B_0, V_0, model.S_0, model.nu_0)
        log_post = _mniw_log_density(B, Sigma, model.posterior_B_mean, V_post, model.S_post, model.nu_post)
        identities.append(log_prior + _var_log_likelihood(X, y, B, Sigma) - log_post)

    assert identities[0] == pytest.approx(identities[1], abs=1e-8)
    assert identities[0] == pytest.approx(model.log_marginal_likelihood(), abs=1e-8)
    assert identities[1] == pytest.approx(model.log_marginal_likelihood(), abs=1e-8)
    assert model.get_model_metrics()["mu"] == mu
    assert model.get_model_metrics()["log_marginal_likelihood"] == model.log_marginal_likelihood()


def test_bvar_log_ml_prefers_tight_random_walk_prior():
    rng = np.random.default_rng(3)
    Y = np.zeros((60, 2))
    for t in range(1, 60):
        Y[t] = Y[t - 1] + 0.05 + 0.3 * rng.standard_normal(2)
    df = pd.DataFrame(Y, columns=["y1", "y2"])
    targets = ["y1", "y2"]
    for rows in (60, 10):
        tight = BVARModel(target_variables=targets, lambda1=0.01, mu=1.0, n_draws=2)
        diffuse = BVARModel(target_variables=targets, lambda1=10.0, mu=10.0, n_draws=2)
        tight.fit(df.iloc[:rows])
        diffuse.fit(df.iloc[:rows])
        assert np.isfinite(tight.log_marginal_likelihood())
        assert np.isfinite(diffuse.log_marginal_likelihood())
        assert tight.log_marginal_likelihood() > diffuse.log_marginal_likelihood()


def test_bvar_soc_dummy_structure_and_tight_limit():
    df = _random_walk_data()
    targets = ["y1", "y2"]
    model = BVARModel(target_variables=targets, date_column="date", lags=2, lambda1=1e4, mu=1e-4, n_draws=2)
    model.fit(df)
    y, X = model._build_design_matrices(df[targets].to_numpy(dtype=float), 2)
    y_bar = y.mean(axis=0)
    expected_X = np.zeros((2, 5))
    expected_X[:, 1:] = np.concatenate([np.diag(y_bar / 1e-4)] * 2, axis=1)

    np.testing.assert_allclose(model.X_soc, expected_X)
    np.testing.assert_allclose(model.Y_soc, np.diag(y_bar / 1e-4))
    assert model.X_soc.shape == (2, 5)
    assert model.Y_soc.shape == (2, 2)
    assert np.all(model.X_soc[:, 0] == 0.0)
    lag_sum = model.posterior_B_mean[1:].reshape(2, 2, 2).sum(axis=0)
    np.testing.assert_allclose(lag_sum, np.eye(2), atol=1e-3, rtol=0)
    assert np.std(y - X @ model.posterior_B_mean) < 10.0
    assert np.isfinite(model.posterior_B_mean[0]).all()

    disabled = BVARModel(target_variables=targets, date_column="date", n_draws=2)
    disabled.fit(df)
    assert disabled.X_soc is None and disabled.Y_soc is None


def test_bvar_disabled_glp_options_reproduce_legacy_posterior_and_draws():
    df, _ = _simulate_var(seed=42, n=100)
    targets = ["y1", "y2", "y3"]
    model = BVARModel(target_variables=targets, date_column="date", lags=2, n_draws=20)
    model.fit(df)
    Y = df[targets].to_numpy(dtype=float)
    y, X = model._build_design_matrices(Y, 2)
    sigma_hat = model._ar1_residual_std(Y)
    Lambda_prior, V_prior = minnesota_prior_moments(3, 2, sigma_hat, 0.2, 0.5, 1.0, 100.0)
    V_prior_inv = np.linalg.inv(V_prior)
    V_post_inv = V_prior_inv + X.T @ X
    V_post = np.linalg.inv(V_post_inv)
    B_post = V_post @ (V_prior_inv @ Lambda_prior + X.T @ y)
    S_post = np.diag(sigma_hat ** 2) + y.T @ y + Lambda_prior.T @ V_prior_inv @ Lambda_prior - B_post.T @ V_post_inv @ B_post
    S_post = 0.5 * (S_post + S_post.T)

    np.testing.assert_allclose(model.posterior_B_mean, B_post, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(model.posterior_V, V_post, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(model.posterior_S, S_post, atol=1e-12, rtol=1e-12)
    assert model.posterior_nu == 3 + 2 + y.shape[0]

    rng = np.random.default_rng(42)
    Sigma_draws = invwishart.rvs(df=3 + 2 + y.shape[0], scale=S_post, size=20, random_state=rng)
    B_draws = np.zeros((20, X.shape[1], 3))
    chol_V = np.linalg.cholesky(V_post)
    for d in range(20):
        Z = rng.standard_normal((X.shape[1], 3))
        B_draws[d] = B_post + chol_V @ Z @ np.linalg.cholesky(Sigma_draws[d]).T
    np.testing.assert_allclose(model.Sigma_draws, Sigma_draws, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(model.B_draws, B_draws, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("include_soc", [False, True])
def test_bvar_hyperparameter_selection_is_deterministic_and_reproducible(include_soc):
    df = _random_walk_data(n=60)
    targets = ["y1", "y2"]
    grid = {"lambda1": [0.01, 0.2, 1.0], "mu": [0.1, 0.8, 5.0]}
    bounds = {"lambda1": (-2.0, 1.0), "mu": (-2.0, 1.0)}
    kwargs = {"grid": grid, "bounds_log10": bounds, "include_soc": include_soc}
    first = BVARModel.select_hyperparameters(df, targets, date_column="date", **kwargs)
    second = BVARModel.select_hyperparameters(df, targets, date_column="date", **kwargs)

    assert first == second
    assert first["log_ml"] >= first["grid_best_log_ml"] - 1e-9
    selected = {"lambda1": first["lambda1"]} if not include_soc else {"lambda1": first["lambda1"], "mu": first["mu"]}
    for key, value in selected.items():
        low, high = bounds[key]
        assert 10.0 ** low <= value <= 10.0 ** high
    if include_soc:
        assert np.isfinite(first["mu"])
    else:
        assert first["mu"] is None

    default = BVARModel(target_variables=targets, date_column="date", lambda1=0.2, mu=0.8 if include_soc else None, n_draws=2)
    default.fit(df)
    assert first["log_ml"] >= default.log_marginal_likelihood() - 1e-8
    refit = BVARModel(target_variables=targets, date_column="date", n_draws=2, **selected)
    refit.fit(df)
    assert refit.log_marginal_likelihood() == pytest.approx(first["log_ml"], abs=1e-8)


@pytest.mark.parametrize("mu", [None, 0.8])
def test_bvar_fit_can_optimize_hyperparameters(mu):
    df = _random_walk_data(n=50)
    model = BVARModel(
        target_variables=["y1", "y2"],
        date_column="date",
        mu=mu,
        optimize_hyperparameters=True,
        hyperparameter_grid={"lambda1": [0.05, 0.2], "mu": [0.2, 0.8]},
        hyperparameter_bounds={"lambda1": (-2.0, 0.0), "mu": (-2.0, 0.0)},
        n_draws=2,
    )
    model.fit(df)
    selection = model.hyperparameter_selection
    assert model.lambda1 == selection["lambda1"]
    assert model.mu == selection["mu"]
    assert model.log_marginal_likelihood() == pytest.approx(selection["log_ml"], abs=1e-8)


@pytest.mark.parametrize("mu", [0, -1, np.nan, np.inf, -np.inf, True, False, "0.2"])
def test_bvar_rejects_invalid_mu(mu):
    with pytest.raises(ValueError, match="mu"):
        BVARModel(target_variables=["y1", "y2"], mu=mu)


@pytest.mark.parametrize("bounds", [(0, 0), (1, -1), (np.nan, 1), (-np.inf, 1), (0, np.inf), (True, 1)])
def test_bvar_rejects_invalid_hyperparameter_bounds(bounds):
    df = _random_walk_data(n=30)
    with pytest.raises(ValueError, match="bounds_log10"):
        BVARModel.select_hyperparameters(df, ["y1", "y2"], grid={"lambda1": [0.2]}, bounds_log10=bounds)


def test_bvar_log_ml_requires_fit_and_positive_determinants():
    model = BVARModel(target_variables=["y1", "y2"], n_draws=2)
    with pytest.raises(ValueError, match="Model not trained"):
        model.log_marginal_likelihood()
    model.fit(_random_walk_data(n=30))
    model.S_post = np.zeros((2, 2))
    assert model.log_marginal_likelihood() == -np.inf


def test_bvar_selection_drops_nan_targets_and_nat_dates_like_fit():
    df = _random_walk_data(n=50)
    df.loc[4, "y1"] = np.nan
    df.loc[6, "date"] = pd.NaT
    selected = BVARModel.select_hyperparameters(
        df,
        ["y1", "y2"],
        date_column="date",
        grid={"lambda1": [0.05, 0.2]},
        bounds_log10=(-2.0, 0.0),
    )
    refit = BVARModel(target_variables=["y1", "y2"], date_column="date", lambda1=selected["lambda1"], n_draws=2)
    refit.fit(df)
    assert selected["log_ml"] == pytest.approx(refit.log_marginal_likelihood(), rel=1e-9)


@pytest.mark.parametrize("lambda_grid", [[0.0, 0.2], [np.nan, 0.2], [np.inf, 0.2], [-0.1, 0.2], [True, 0.2], []])
def test_bvar_rejects_invalid_active_hyperparameter_grids(lambda_grid):
    df = _random_walk_data(n=30)
    with pytest.raises(ValueError, match="hyperparameter_grid"):
        BVARModel.select_hyperparameters(df, ["y1", "y2"], grid={"lambda1": lambda_grid})


def test_bvar_ignores_unused_mu_grid_without_soc():
    df = _random_walk_data(n=30)
    selected = BVARModel.select_hyperparameters(
        df,
        ["y1", "y2"],
        grid={"lambda1": [0.2], "mu": [0.0, np.nan, True]},
        bounds_log10=(-1.0, 0.0),
    )
    assert np.isfinite(selected["log_ml"])
    assert selected["mu"] is None


def test_bvar_log10_zero_bound_preserves_refit_log_ml():
    df = _random_walk_data(n=40)
    selected = BVARModel.select_hyperparameters(
        df,
        ["y1", "y2"],
        grid={"lambda1": [1.0]},
        bounds_log10=(0.0, 1.0),
    )
    assert 10.0 ** 0.0 <= selected["lambda1"] <= 10.0 ** 1.0
    refit = BVARModel(target_variables=["y1", "y2"], date_column="date", lambda1=selected["lambda1"], n_draws=2)
    refit.fit(df)
    assert refit.log_marginal_likelihood() == pytest.approx(selected["log_ml"], rel=1e-9)
