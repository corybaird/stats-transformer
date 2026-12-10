import numpy as np
import pandas as pd
import pytest
from statsmodels.tsa.vector_ar.var_model import VAR
from stats_transformer.models.timeseries.reduced_form.forecasting import VARForecaster

def test_var_forecaster_matches_statsmodels():
    np.random.seed(42)
    data = np.random.randn(100, 2)
    
    # Train statsmodels VAR
    sm_model = VAR(data).fit(2)
    
    # Use our forecaster
    forecaster = VARForecaster(sm_model)
    y_hist = data[-2:]
    
    point_fc, lower_fc, upper_fc = forecaster.forecast(y_hist, steps=5, alpha=0.05)
    
    # Get statsmodels forecast
    sm_point, sm_lower, sm_upper = sm_model.forecast_interval(y_hist, steps=5, alpha=0.05)
    
    np.testing.assert_allclose(point_fc, sm_point, rtol=1e-5)
    np.testing.assert_allclose(lower_fc, sm_lower, rtol=1e-5)
    np.testing.assert_allclose(upper_fc, sm_upper, rtol=1e-5)

def test_forecast_evaluator_metrics():
    from stats_transformer.models.timeseries.analysis.forecast_evaluation import RollingOriginEvaluator
    
    # Hand calculated data
    actual = np.array([[1.0, 2.0], [3.0, 4.0]])
    predicted = np.array([[1.5, 1.5], [2.5, 4.5]])
    
    # errors:
    # row 0: [-0.5, 0.5]
    # row 1: [0.5, -0.5]
    # MAE:
    # col 0: (| -0.5 | + | 0.5 |) / 2 = 0.5
    # col 1: (| 0.5 | + | -0.5 |) / 2 = 0.5
    mae = RollingOriginEvaluator.calculate_mae(actual, predicted)
    np.testing.assert_allclose(mae, [0.5, 0.5])
    
    # RMSE:
    # col 0: sqrt(((-0.5)^2 + 0.5^2)/2) = sqrt((0.25+0.25)/2) = sqrt(0.25) = 0.5
    # col 1: sqrt(((0.5)^2 + (-0.5)^2)/2) = 0.5
    rmse = RollingOriginEvaluator.calculate_rmse(actual, predicted)
    np.testing.assert_allclose(rmse, [0.5, 0.5])

def test_forecast_evaluator_rolling_origin():
    from stats_transformer.models.timeseries.analysis.forecast_evaluation import RollingOriginEvaluator
    from stats_transformer.models.timeseries.reduced_form.var import VARModel
    
    np.random.seed(42)
    data = pd.DataFrame(np.random.randn(30, 2), columns=["y1", "y2"])
    
    rmse = RollingOriginEvaluator.evaluate_rolling_origin(
        model_class=VARModel,
        df=data,
        initial_train_size=25,
        steps=2,
        metric="rmse",
        target_variables=["y1", "y2"],
        maxlags=1
    )
    
    assert len(rmse) == 2
    assert np.all(rmse >= 0)


def _bvar_rolling_data():
    rng = np.random.default_rng(42)
    return pd.DataFrame(rng.normal(size=(30, 2)), columns=["y1", "y2"])


def test_forecast_evaluator_rolling_origin_bvar():
    from stats_transformer.models.timeseries.analysis.forecast_evaluation import RollingOriginEvaluator
    from stats_transformer.models.timeseries.reduced_form.bvar import BVARModel

    rmse = RollingOriginEvaluator.evaluate_rolling_origin(
        model_class=BVARModel,
        df=_bvar_rolling_data(),
        initial_train_size=25,
        steps=2,
        target_variables=["y1", "y2"],
        lags=1,
        n_draws=25,
    )

    assert rmse.shape == (2,)
    assert np.isfinite(rmse).all()
    assert (rmse >= 0).all()


def test_forecast_evaluator_rolling_origin_bvar_callable():
    from stats_transformer.models.timeseries.analysis.forecast_evaluation import RollingOriginEvaluator
    from stats_transformer.models.timeseries.reduced_form.bvar import BVARModel

    for return_tuple in (True, False):
        def forecaster(model, train_df, steps):
            result = model.forecast(train_df[model.target_variables], steps=steps, seed=123)
            return result if return_tuple else result[0]

        rmse = RollingOriginEvaluator.evaluate_rolling_origin(
            model_class=BVARModel,
            df=_bvar_rolling_data(),
            initial_train_size=25,
            steps=2,
            forecaster=forecaster,
            target_variables=["y1", "y2"],
            lags=1,
            n_draws=25,
        )

        assert rmse.shape == (2,)
        assert np.isfinite(rmse).all()
        assert (rmse >= 0).all()


def test_forecast_evaluator_validates_single_target_forecast_shape():
    from stats_transformer.models.timeseries.analysis.forecast_evaluation import RollingOriginEvaluator

    class SingleTargetModel:
        def __init__(self):
            self.target_variables = ["y1"]

        def fit(self, train_df):
            pass

    def one_dimensional_forecaster(model, train_df, steps):
        return np.zeros(steps)

    def two_dimensional_forecaster(model, train_df, steps):
        return np.zeros((steps, 1))

    def mismatched_list_forecaster(model, train_df, steps):
        return [np.zeros((steps, 1))] * 3

    kwargs = {
        "model_class": SingleTargetModel,
        "df": _bvar_rolling_data()[["y1"]],
        "initial_train_size": 25,
        "steps": 2,
    }
    rmse_1d = RollingOriginEvaluator.evaluate_rolling_origin(forecaster=one_dimensional_forecaster, **kwargs)
    rmse_2d = RollingOriginEvaluator.evaluate_rolling_origin(forecaster=two_dimensional_forecaster, **kwargs)

    assert rmse_1d.shape == rmse_2d.shape == (1,)
    np.testing.assert_allclose(rmse_1d, rmse_2d)
    with pytest.raises(ValueError, match="Forecast shape"):
        RollingOriginEvaluator.evaluate_rolling_origin(forecaster=mismatched_list_forecaster, **kwargs)

