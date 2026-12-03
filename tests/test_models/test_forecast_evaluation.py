import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from stats_transformer.models.timeseries.analysis.forecast_evaluation import (
    ForecastPanel,
    ace,
    clark_west,
    coverage,
    crps,
    diebold_mariano,
    giacomini_white,
    mae,
    model_confidence_set,
    pinball,
    pips,
    rmse,
    score_panels,
)


def _panel(n=400, seed=0, scale=1.0):
    rng = np.random.default_rng(seed)
    obs = rng.normal(size=n)
    prob = np.array([0.1, 0.5, 0.9])
    pred = np.tile([norm.ppf(q) * scale for q in prob], (n, 1))
    return ForecastPanel(obs, pred, id=np.arange(20000101, 20000101 + n), prob=prob)


def test_perfect_and_flat_forecasts_have_closed_form_losses():
    prob = np.array([0.25, 0.5, 0.75])
    obs = np.array([1.0, -1.0, 0.0])
    perfect = ForecastPanel(obs, np.column_stack([obs, obs, obs]), prob=prob)
    assert crps(obs, perfect.pred, prob) == 0.0
    flat = ForecastPanel(obs, np.array([[-2.0, 0.0, 2.0]] * 3), prob=prob)
    # constant quantiles: pinball of the 0.25 level at -2 is 0.25*(y+2), of the 0.75 level at 2 is 0.75*|y-2|
    pb = pinball(obs, flat.pred, prob)
    # pinball(tau, q) = tau*(y-q) if y >= q else (1-tau)*(q-y): here 0.25*(y+2), 0.5*|y|, 0.25*(2-y)
    assert np.allclose(pb, [0.5, 1.0 / 3.0, 0.5])
    assert np.isclose(crps(obs, flat.pred, prob), 2.0 * pb.mean())
    assert coverage(obs, flat.pred, 0, 2) == 1.0
    assert ace(obs, flat.pred, prob, bounds=((10, 90),))[0] == pytest.approx(-20.0)
    assert pips(obs, flat.pred, prob, bounds=((10, 90),))[0] == pytest.approx(0.5)


def test_panel_validation_and_slicing():
    panel = _panel()
    assert panel.slice_dates(20000101 + 10, 20000101 + 19).obs.shape == (10,)
    assert panel.slice_dates(20000101 + 10, 20000101 + 19).prob is panel.prob
    with pytest.raises(ValueError):
        ForecastPanel(np.zeros(3), np.zeros((3, 2)), prob=np.array([0.5]))
    df = pd.DataFrame({"y": [1.0, 2.0], "q10": [0.0, 1.0], "q90": [2.0, 3.0]})
    assert ForecastPanel.from_dataframe(df, "y", ["q10", "q90"], prob=[0.1, 0.9]).pred.shape == (2, 2)


def test_point_metrics_and_dm_direction():
    rng = np.random.default_rng(1)
    obs = rng.normal(size=500)
    good = obs + 0.1 * rng.normal(size=500)
    bad = obs + 1.0 * rng.normal(size=500)
    assert mae(obs, good) < mae(obs, bad) and rmse(obs, bad) > rmse(obs, good)
    dm, p = diebold_mariano((bad - obs) ** 2, (good - obs) ** 2, h=1)
    assert dm > 5 and p < 1e-6
    dm_same, p_same = diebold_mariano((good - obs) ** 2, (good - obs) ** 2)
    assert np.isinf(dm_same) and p_same == 0.0


def test_clark_west_rejects_noisy_nest_and_gw_is_bounded():
    rng = np.random.default_rng(2)
    n = 600
    y = np.cumsum(rng.normal(size=n)) * 0.1
    small = y[:-1]
    big = small + 0.5 * rng.normal(size=n - 1)
    cw, p = clark_west((y[1:] - small) ** 2, (y[1:] - big) ** 2, small, big)
    assert p > 0.05  # extra regressor is pure noise: no significant improvement
    assert 0.0 <= giacomini_white((y[1:] - small) ** 2, (y[1:] - big) ** 2) <= 1.0


def test_mcs_drops_a_clearly_worse_model_and_keeps_identical_ones():
    rng = np.random.default_rng(3)
    losses = np.column_stack([rng.normal(size=300), rng.normal(size=300), rng.normal(size=300) + 5.0])
    included, pvalues = model_confidence_set(losses, alpha=0.1, n_boot=2000)
    assert 2 not in included and 0 in included and 1 in included
    identical = losses[:, [0, 0, 0]]
    inc, _ = model_confidence_set(identical, n_boot=500)
    assert inc == [0, 1, 2]


def test_score_panels_tidy_output():
    point = ForecastPanel(np.array([1.0, 2.0]), np.array([1.0, 3.0]))
    out = score_panels({"point": point, "quant": _panel(20)})
    assert set(out.columns) == {"method", "metric", "level", "value"}
    assert set(out[out.method == "quant"].metric) == {"pinball", "crps"}
    assert len(out[(out.method == "quant") & (out.metric == "pinball")]) == 3
