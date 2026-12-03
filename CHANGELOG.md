# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.12.0] - Unreleased

### Added

- **Forecast evaluation of pre-computed panels** (`analysis/forecast_evaluation.py`): `ForecastPanel` container (`obs`, `pred`, optional `id`, optional `prob`, `slice_dates`, `from_dataframe`); metrics `pinball`, `crps` (twice the mean pinball loss), `mae`, `rmse`, `coverage`, `ace`, `pips`; tests `diebold_mariano` (HAC lag `h-1`), `clark_west`, `giacomini_white`, `model_confidence_set` (seeded block bootstrap); `score_panels` for a tidy `(method, metric, level, value)` frame. Functions take arrays, not a fitted model, so any method's forecasts are scored on the same footing.

### Added

- **Local projection extensions** (#164): three `LocalProjectionsModel` subclasses in `src/stats_transformer/models/timeseries/reduced_form/lp_extensions.py`; new `model_type` values `lp_state`, `smooth_lp`, `quantile_lp`.
  - `StateDependentLPModel` (`lp_state`): every regressor (constants, shock, controls, lag blocks) interacted with regime weights from a transition variable, either a `"threshold"` step (`threshold`, default) or a smooth `"logistic"` transition (`gamma`, `center`); regime-1 and regime-2 IRFs are estimated jointly and returned as `irf_regime1_df`, `irf_regime2_df` and a stacked `irf_df`; a transition variable leaving a regime empty raises `ValueError`. Tested against a threshold DGP with known regime coefficients (`tests/test_models/test_lp_extensions.py`, simulated data).
  - `SmoothLPModel` (`smooth_lp`): all horizons estimated simultaneously from a polynomial basis with a second-difference penalty on the IRF across horizons; `penalty_lambda=None` (default) selects the penalty by generalized cross-validation over `np.logspace(-3, 5, 33)` (`selected_lambda`), and horizon-specific intercepts stay unpenalized.
  - `QuantileLPModel` (`quantile_lp`): statsmodels `QuantReg` at each horizon for each quantile (default `quantiles=(0.1, 0.5, 0.9)`), results in `irf_by_quantile` and a stacked `irf_df`; quantiles outside (0, 1) raise `ValueError`.
  - All three subclass `_LPExtensionBase`, which itself subclasses `LocalProjectionsModel` and exposes the horizon table via `compute_irf()`. `StateDependentLPModel` reuses the per-horizon OLS fitting with HAC bandwidth $h+1$; `SmoothLPModel` is a penalized least-squares system with homoskedastic standard errors, and `QuantileLPModel` uses statsmodels `QuantReg` with its default standard errors. With `lags`, `StateDependentLPModel` and `SmoothLPModel` add lags of the shock and controls only (not the target), while `QuantileLPModel` uses the inherited base design that also includes target lags.
- **MIDAS and U-MIDAS mixed-frequency regressions** (#165): `UMIDASModel` (`umidas`) and `MIDASModel` (`midas`) in `src/stats_transformer/models/timeseries/reduced_form/midas.py`.
  - `UMIDASModel`: unconstrained OLS on an automatically aligned high-frequency lag matrix built from `hf_lags` and `freq_ratio` (or directly on pre-aligned columns); optional autoregressive `y_lags` and ridge regularization via `alpha`. `predict(new_data)` on new high-frequency input.
  - `MIDASModel`: constrained weight functions over the high-frequency lags — `"almon"` (Almon polynomial, OLS on the polynomial basis, `poly_degree`), `"exp_almon"` and `"beta"` (two-parameter exponential-Almon and two-parameter Beta weights, normalized to sum to one and fitted by nonlinear least squares via `scipy.optimize.least_squares`); estimated weights in `model.weights` (normalized, with the free slope exposed separately as `model.slope`); low-frequency autoregressive lags are not supported (`y_lags` is U-MIDAS only and raises `ValueError` on `MIDASModel`). The lag coefficients in `model.params` are `slope * normalized weights`, so the total effect of the regressor is estimated, not fixed at one; standard errors come from the delta method on the full (const, slope, theta) parameter vector, so `weight_se` includes slope uncertainty. Evidence for the slope fix is simulated data only; no external validation.
  - Both `model_type` values are registered as `single_equation`; tests recover simulated weighting schemes and predict out of sample (`tests/test_models/test_midas.py`, simulated data).
- **Growth-at-Risk model** (#166): `GaRModel` (`gar`, alias `growth_at_risk`) in `src/stats_transformer/models/timeseries/reduced_form/gar.py`: quantile regressions of $y_{t+h}$ on the predictors (`horizon`, default 1; `quantiles` default `(0.05, 0.25, 0.50, 0.75, 0.95)`), monotone rearrangement of crossed quantile predictions, a per-period skewed-$t$ fit over the quantile predictions, `compute_gar(alpha=0.05)` tail quantiles and `compute_expected_shortfall(alpha=0.05)`; `predict_quantiles(new_data)` accepts new data.
- **Factor-Augmented VAR** (#167): `FAVARModel` (`favar`) in `src/stats_transformer/models/timeseries/reduced_form/favar.py` following Bernanke, Boivin & Eliasz (2005): principal-component factors extracted from the panel (`panel_variables`, `n_factors`); when `slow_variables` is given, the BBE two-step rotation regresses the panel common component on slow-variable factors and the observed variables and removes the $Y_t$ component, so the rotated factors are purged of the observables' direct influence (without `slow_variables` the principal components are used unpurged); a reduced-form VAR on the state vector $Z_t = [F_t', Y_t']'$ with the observed variables ordered last (recursive: on impact the factors do not respond to the observable shocks); `irf(steps=12)` and `fevd(steps=12)` map those IRFs back to panel-variable responses through the factor-loading matrix. Fitting requires the slow variables to be part of the panel and fewer factors than panel variables.
- **Max-share SVAR** (#168): `MaxShareSVARModel` (`max_share_svar`, alias `max_share`) in `src/stats_transformer/models/timeseries/identification/max_share.py`: the impact rotation column $q$ maximizing the target variable's forecast-error variance share over horizons `min_horizon`–`max_horizon` (eigendecomposition of $V = \sum_h v_h v_h'$ over the horizon window, with $v_h = P' \Phi_h' e_i$ the Cholesky-shock response of the target variable at horizon $h$), exposed as `max_share`, `impact_matrix` and `Q`; `zero_impact=True` maximizes on the orthogonal complement of the contemporaneous response (Barsky–Sims news-shock style); the sign convention is that the shock raises the target variable at `max_horizon`; `irf(steps=20)` and `fevd(steps=20)`; the tests assert $Q Q' = I$ and $B B' = \hat\Sigma_u$ (`tests/test_models/test_max_share.py`, simulated VAR).
- **VARX model and conditional forecasting** (#169): `VARXModel` (`varx`) in `src/stats_transformer/models/timeseries/reduced_form/varx.py`: a VAR in `target_variables` with exogenous variables (`exog_variables`, lags 0–`exog_lags`), `dynamic_multipliers(steps=12)` and `forecast(steps, exog_future=None)` (default holds exogenous variables at their last value); `ConditionalForecaster` in the same module produces conditional forecasts for a fitted `VARModel`, `VARXModel` or a raw `(A_matrices, intercept, sigma_u, history)` tuple given constraints (`dict {variable: {step: value}}` or a DataFrame), inverting to minimum-norm structural shocks in the whitened (unit-variance) metric, optionally restricted to `active_shocks`; empty constraints and negative steps raise `ValueError`.
- **Registry keys and aliases** (#170): `lp_state`, `smooth_lp`, `quantile_lp`, `umidas`, `midas`, `gar`, `favar`, `max_share_svar`, `varx` in `MODEL_REGISTRY`; aliases `growth_at_risk` → `gar` and `max_share` → `max_share_svar`; the internal `ModelBase` subclasses intentionally unreachable through the pipeline are declared as `_LPExtensionBase` in the registry's `NOT_PIPELINE_EXPOSED` set, which the registry-completeness test checks.
- **Validation tests** (#172):
  - Acosta et al. (2024) published-data comparison — `tests/test_replications/test_acosta_matches_published.py`: the library `sofr_surprises` dataset (`data/examples/academic/acosta_brennan_jacobson_2024/sofr_surprises.parquet.gzip`, GSS target/path and NS series, 234 dates) matches the published dataverse CSV (`tests/external_benchmarks/dataverse/acosta2024_sofr_surprises.csv`) to rtol $10^{-10}$; the pipeline's featurization matches pandas reference lags/z-scores and the pipeline `var` coefficients match a direct statsmodels VAR(2) within $10^{-10}$.
  - Brennan et al. (2024) shock-series pipeline test — `tests/test_replications/test_brennan2024_shocks_pipeline.py` (no published-output comparison): the shock-series CSV (`tests/external_benchmarks/dataverse/brennan2024_shocks.csv`, MP1/FF4/NS/BRW series) is checked through the pipeline — featurization matches pandas reference lags/z-scores and the pipeline `var` matches a direct statsmodels VAR(2).
- **Roadmap** (#173): MaRCo@BIS coverage mapping for the new models and updated open-work tables.

### Changed

- **uv lock** (#174): `uv.lock` is pinned to the 1.12.0 package version.

## [1.11.1] - 2026-11-10

### Added

- **Config cheat-sheet in the agent skill** (#161): the skill now documents the `model_type` values and aliases, the required model keys by kind (`target_variable` + `independent_variables` vs the VAR family's `target_variables` + `maxlags`), model-specific sub-keys (`robust_ols.cov_type`, `iv.endogenous`/`instruments`), and the transformation/resample column-suffix conventions (`changepct` → `{col}_changepct`; monthly→quarterly `last` → `{col}_Mlast`).
- **Reproducibility tests** (#162): `tests/test_pipeline/test_reproducibility.py` asserts that rerunning a config yields identical coefficients and that a stale merged artifact does not change a single-source config's result.

### Changed

- **Agent skill condensed to a usage quickstart** (#157): `SKILL.md` drops the development reference (repository layout, stage contract, model interface) in favour of a short run-a-model guide; that detail stays in `architecture.md`, `models.md`, `pipeline-stages.md`, and `transformations.md`.

### Removed

- **`stats_transformer.validation`**: the undocumented, unused subpackage of R benchmark reference dataclasses (`VarsCanadaBenchmark`, `SvarsUsaBenchmark`) is removed; recorded parity references live in `tests/external_benchmarks/` and are checked by `tests/test_external_parity/`.

### Fixed

- **YAML `on`/`off`/`yes`/`no` keys** (#158, #160): the config loader no longer coerces these words to booleans, so `merge.on: [date]` is preserved as a string instead of becoming `{True: [date]}`; the bool resolver is scoped to the config loader so ordinary `yaml.safe_load` elsewhere still parses `true`/`false` as booleans.
- **Stale merged artifact** (#159): a single-source config (`raw_data_file`, no `datasets`) no longer reads a leftover `data/pipeline/resampled_merged.parquet` from an unrelated multi-source run.

## [1.11.0] - 2026-10-16

### Added

- **Run artefacts in the run folder** (#120, #121): the data stage copies every source to `01_data/raw/<name>.parquet` and `merged.parquet` into the run folder; the model stage writes the exact model input to `03_model/model_data.parquet` and the fitted model to `03_model/model.joblib` via new `ModelBase.save()` / `ModelBase.load()` (joblib); the manifest lists the new files and gains a `shapes` section.
- **LaTeX tables in `04_reporting/tables/`** (#121, #122): `DescriptiveStatsTable.from_dataframe` and a new `RegressionTable` (coefficients with stars, SEs in parentheses, Constant last, N / R2 / adj. R2), optional `reporting.tables: [descriptive_stats, regression_table]` (both generated by default), and `TableGenerator.export_latex` writes booktabs rules without jinja2.
- **`CoefficientForestPlot`** (#119, #122): dot-and-whisker coefficient plot with 95% CI whiskers, now the default for `coefficient_plot`; the old bar chart stays available with `reporting.regression.coefficient_plot.kind: bar`.
- **Blanchard-Quah (1989) pipeline config and data** (#118): `references/configs/timeseries/identification/blanchard_quah_1989.yaml`, packaged `bq_1989` data, `BlanchardQuahModel.get_model_metadata` gains `impact_matrix`, and a pipeline test matches the MATLAB VAR-Toolbox impact matrix at rtol 1e-8.
- **`ProxySVARModel.irf(horizons)`** (#114): impulse responses of the target variables to the proxy-identified shock (VAR MA coefficients times the impact column), verified against MATLAB VAR-Toolbox `gk2015_iv` (`IR[:, :, 0]`, rtol 1e-6).
- **ARIMAModel exogenous regressors** (#136): regression with ARMA errors; the target is never used as its own regressor; EViews AR(1)-least-squares columns differ in estimation method (exact ML) but reproduce the structure.
- **Coibion & Gorodnichenko (2012) replication** (#136): `src/examples/academic/coibion_gorodnichenko_2012.py` reproduces the Table 1 Taylor-rule regressions and the two motivating regressions from `regressions_for_tables.prg` (regression columns via `RegressionModel`, AR(1)-error columns via `ARIMAModel`).
- **EViews workfile converter and datasets** (#136): `scripts/convert_eviews_wf1.py` converts the CG 2012 replication package into `greenbook_quarterly.parquet` (1960Q1-2010Q4, 62 series) and `greenbook_meetings.parquet` (351 FOMC meetings, 27 series), validated against header ranges, spot values and program-generated series.
- **Transformation checks** (#126, #127): `tests/test_transformation_checks.py` covers every row of the paper's feature-transformation table (Bauer & Swanson payrolls and unemployment, Bauer-Bernanke-Milstein SVENY01/SVENY10) and `test_nakamura_steinsson_transform_check` compares 4,786 dates of master.dta yields (max 4.7e-7, float32 storage).
- **CITATION.cff** (#131): CFF 1.2.0 metadata with a preferred-citation placeholder for the paper, validated with cffconvert; arXiv id to follow after submission.
- **CI wheel smoke test** (#131): a job builds the wheel, installs it into a clean venv and imports it from outside the repository.
- Example scripts gain `__main__` blocks with rounded `format_metrics` output so replication runs print their estimates (#133).
- **`LocalProjectionsIVModel` cumulative responses, integral multipliers, lag blocks and robust inference** (#105): `cumulative=True` ($y_{t+h} - y_{t-1}$), `multiplier=True` (Ramey & Zubairy 2018 integral multiplier, $\sum_{j=0}^h x_{t+j}$ instrumented by $z_t$), `lags=P`, and `cov_type` `"HC1"` / `"HAC"` (Newey-West, bandwidth $h+1$). Estimation now uses `linearmodels` IV2SLS; the default stays `"nonrobust"` to keep Stata parity, and `"HC3"` raises `ValueError`.
- **Gürkaynak, Sack & Swanson (2005) Target & Path rotation** (#108): `PCAModel.rotate_target_path()` and a standalone `rotate_target_path(factors, loadings, target_index, path_index)`.
- **Academic datasets** (#109): FRBSF FOMC surprises (update 2023 and monthly) under `bauer_swanson_2023`, plus `jarocinski_2024`, `karadi_schoenle_wursten_2024`, `fukui_nakamura_steinsson_2025`, and a `gertler_karadi_2015` alias of the GK2015 workbook.
- **Bauer & Swanson (2023) benchmark** (#109): `src/examples/academic/bauer_swanson_2023.py` regresses raw `mps` on pre-FOMC news with `RobustOLSModel(cov_type="HC3")` and checks the `mps_orth` placebo.

### Changed

- **Paper applications and figures** (#118, #122, #123, #124, #125): `generate_paper_applications.py` trims to three YAML applications plus Blanchard-Quah, emits one `app_<name>_config.tex` per application, flow strips become `yaml -> data -> stats-transformer pipeline -> outputs` with one `Outputs` box, the table drops the Outputs column and uses short `R:/Stata:` benchmark-style checking cells, and the figures gain `bq_irf.pdf`, `mincer` forest plot, `grunfeld_coefficients.pdf` and `macro_var_irf.pdf`; `IRFPlot.plot` gains an optional `ncols`.
- **Docs refresh** (#113, #128, #129): README overview matches the paper abstract and a Reproducing-the-paper section was added; models.md, benchmarks.md, architecture.md, testing_suite.md, data.md, overview.md, citations.md and roadmap were corrected and refreshed against the code, including a Nakamura & Steinsson (2018b) Jorda row in the benchmarks catalog.
- **Dependencies** (#130, #131): `numpy>=2.4.4` declared in the core dependencies; unused `pyreadstat` removed; `requests` added to the dev group only.
- **Notebooks** (#130): notebook 08 uses the shipped `SignZeroSVARModel` and notebook 0 runs the `mincer_wage` paper config; all nine re-executed from the repository root with zero errors and no absolute paths in outputs.
- **Pipeline refactor, no behaviour change** (#134): run-folder plumbing split into `utils/run_context.py` (`RunContext`), `models/builder.py` (`ModelSpec` / `ModelBuilder`) and `reporting/tables/pipeline_tables.py` (`PipelineTables`); public API, CLI and outputs unchanged.
- **Docstrings and type checking** (#132): one-line docstrings for 442 of 442 public definitions and full type hints with mypy coverage for feature_engineering, data_merger, models/registry, data loading, table_generator and unsupervised; two wrong signatures fixed at the source (`Pipeline(transformations=)` is a list of names, `DataMerger` accepts `params_path=None`).
- Duplicate macrodb parquet copies removed; the packaged copy is the only one (#131).

### Deprecated

- **Top-level exports trimmed to `Pipeline`, `FeatureEngineer`, `EventStudyBuilder`, `load_example` and `__version__`** (#133): the other 37 names resolve for one release through a lazy `__getattr__` emitting a `DeprecationWarning`; import them from their subpackages, e.g. `stats_transformer.VARModel` becomes `stats_transformer.models.VARModel`, `stats_transformer.TableGenerator` becomes `stats_transformer.reporting.tables`.

### Fixed

- **Feature upsampling with an entity column under pandas 3** (#130): `FeatureEngineer.resample_dataset` raised `KeyError` because pandas 3 no longer passes the grouping column to `groupby().apply`; replaced with an explicit per-entity loop working on pandas 2.2 and 3.x.
- **KPSW (1991) SVEC specification and fit acceptance** (#131): the example's restriction pattern forced `det B = 0`, so no estimate existed; replaced with the standard KPSW identification (transitory shocks have no long-run effect, one impact zero separates them, just-identified per Bruggemann 2006); `svec.py` now accepts a start meeting the restrictions with a finite objective, rescales starts to the likelihood scale, and names the failed check.
- **Example paths and raw parquet index** (#131): example scripts resolve config and data paths from the script location, so they run from any folder in a clone (this fixes the sign-zero SVAR example); the pipeline restores date/entity columns stored as parquet index levels, so `local_projections.yaml` runs (strict xfail removed).
- **`FeatureEngineer.save_features` never wrote the file it was given** (#132): it only logged quality metrics; it now writes `.csv` or parquet.
- **Nakamura-Steinsson transformation check event-date convention** (#126): master.dta books the 15 Oct 1998 intermeeting cut on the next day's yield change; applying the authors' convention all 4,786 dates match with a documented maximum difference of 4.7e-7.
- **`DiDModel` with `control_variables`** (#115): conditional DiD is not implemented, so fitting with controls now raises `ValueError` instead of silently ignoring them.
- **`FeatureEngineer` featurization on unsorted input** (#116): rows are stably sorted by the date column within each entity before lag/lead/diff/pct-change/rolling transformations, and per-column transformation failures raise `ValueError` naming the column and entity instead of logging and leaving the column missing.
- **`ModelBase.fit` silently dropping rows and refitting** (#117): removed the catch-and-refit; NaN/±inf inputs now raise `ValueError` naming the columns and row count, chained from the original error.
- **Lane (2025) DiD design** (#135): treatment is the paper's design (products in HCI-targeted industries against never-targeted ones, before vs after the 1973 drive) instead of a derived cohort; the policy-loans regression is unchanged; `DiDModel` has no clustering option, so the SEs differ in method.
- **Acosta et al. (2024) checks** (#135): removed the regression of `ns` on the two factors it is built from ($R^2 = 1$ by construction); it now checks the GSS rotation property of the authors' series and reports variance shares.
- **`ProxySVARModel` shock scaling** (#111): impact column now uses the Gertler-Karadi / Mertens-Ravn closed form, and the reduced-form VAR uses the full endogenous sample (missing-instrument rows only drop out of the proxy moments). The MATLAB `gk2015_iv` parity test passes (previously strict xfail).
- **`RobustOLSModel` YAML `cov_type`** (#107): precedence is now explicit kwarg > YAML > `"HC3"`.
- **SVAR-family YAML params** (#107, #112): identification models read `target_variables` and their other model params (`maxlags`, `n_starts`, `regime_column`, `instrument_variable`, `A`/`B`, ...) from YAML via `ModelBase._param`. `volatility_svar.yaml` uses a new `regime` column in `macrodata.csv` (1984 Great Moderation break).
- **Pipeline multivariate configs** (#110): the model stage fits VAR / VECM / SVAR / DynamicFactor / ARIMA configs declared with `target_variables` and writes `03_model/model_summary.json`; ARIMA via pipeline no longer raises `KeyError: None`. `dynamic_factor.yaml` now lists series present in `var_panel`.
- **Example scripts no longer overwrite tracked data** (#106): eight scripts load packaged files via `load_example()` instead of downloading into `data/`.
- **Docs:** roadmap open-work tables drop the items completed above.

### Removed

- The `greenbook_forecast_errors` example dataset used different series definitions (its 1979 values do not match the authors') and ran past the workfile range (#136).

## [1.10.1] - 2026-10-15

### Fixed

- **API fixes (`stats_transformer` top level and applied-macro models):**
  - Restored the top-level `TableGenerator` export (listed in `__all__` but not importable); a new test asserts every `__all__` name is importable from the package.
  - `LocalProjectionsModel(cumulative="baseline")` now produces cumulative responses ($y_{t+h} - y_{t-1}$) as documented instead of falling back to levels; unknown `cumulative` strings raise `ValueError` (`"change"` remains a documented alias of `"diff"`).
  - `LocalProjectionsModel(cov_type="standard")` now maps to statsmodels `"nonrobust"` instead of erroring.
  - `LocalProjectionsModel(cov_type="HAC")` now merges its default bandwidth ($h+1$ per horizon) with user-supplied `cov_kwds`; a user-supplied `maxlags` applies to every horizon.
  - `RegressionModel.predict()` now accepts a `pd.Series` (single row); with entity fixed effects it raises `ValueError` when the entity column is missing or contains an entity not seen in training, instead of silently predicting zero effects.
  - `PCAModel(with_mean=False)` now performs a true non-centered SVD (sklearn `PCA` always centers), with PCA-consistent explained-variance ratios.
- **Packaging:** added `academic/vanderwel_2026` and `academic/nakamura_steinsson_2018_b` to both hatch force-include tables so `load_example()` works from built sdist/wheel distributions.
- **Docs:** `scripts/generate_paper_applications.py` generates the paper's empirical-application table, per-example TikZ flow strips and YAML config appendix; `grunfeld_panel.yaml` adds time effects (two-way FE).
- **Docs:** benchmarks.md local-projections cross-check rows and `docs/applied_macro_enhancements.md` updated to reflect current capabilities and accurate replication tolerances.
- **Docs:** roadmap gains a verified "Open Work at 1.10.0" section; vendoring, DVC and benchmark-severity policies moved into tracked docs.

## [1.10.0] - 2026-10-14

### Added

- **Local Projections cumulative IRFs, lag augmentation, and HAC standard errors (`LocalProjectionsModel`).**
  - Added `cumulative=True` (or `"baseline"`, `"diff"`) to estimate cumulative impulse response functions ($y_{t+h} - y_{t-1}$ or $y_{t+h} - y_t$), enabling replication of cumulative macroeconomic responses to structural shocks (e.g., Nakamura & Steinsson 2018b).
  - Added `lags=P` parameter to automatically construct and append lag blocks ($t-1, \dots, t-P$) for the dependent variable, shock variable, and control covariates.
  - Added `cov_type="HAC"` with automatic Newey-West bandwidth $h+1$, alongside `"HC0"`, `"HC1"`, `"HC2"`, `"HC3"`, and `"standard"`.
- **Demean-only / covariance PCA (`PCAModel`).**
  - Added `standardize: bool = True` and `with_mean: bool = True` (with YAML configuration support). Setting `standardize=False` skips unit-variance normalization, essential for yield curve decompositions (Diebold & Li 2006, Vanderwel et al. 2026) and macroeconomic factor models where variance scale reflects economic signal.
- **Out-of-sample prediction and high-speed estimation (`RegressionModel`).**
  - Implemented `.predict(new_data)` accepting DataFrames, Series, and 2D arrays, with automatic constant term handling.
  - Added `fit(..., compute_metrics=True)` flag allowing callers to pass `compute_metrics=False` to bypass heavy diagnostics (F-stat, AIC/BIC, condition numbers) during high-frequency rolling regressions.
  - `Pipeline.predict()` now delegates directly to `self.model.predict()` when supported.
- **Direct multi-step forecasting (`VARForecaster.forecast_direct`).**
  - Added `forecast_direct(data, target_variables, lags, steps, trend)` to estimate direct multi-step horizon autoregressions robust to lag order misspecification.
- **Academic replication datasets and benchmarks.**
  - Added `vanderwel_2026` dataset and replication example (`src/examples/academic/vanderwel_2026.py`), reproducing Table 2 Diebold-Li out-of-sample $R^2$ benchmarks from Vanderwel et al. (2026, IJF).
  - Added `nakamura_steinsson_2018_b` dataset and replication example (`src/examples/academic/nakamura_steinsson_2018b_jorda.py`), reproducing Jordà local projection monetary policy multipliers from Nakamura & Steinsson (2018b, QJE).
  - Added test suite in `tests/test_academic_replications.py`.
- **Top-level model exports in `stats_transformer`.**
  - Directly exported `VARModel`, `SVARModel`, `ProxySVARModel`, `SignZeroSVARModel`, `PCAModel`, `VARForecaster`, `BVARModel`, `DynamicFactorModel`, `TVARModel`, `VARLagSelector`, `LocalProjectionsModel`, and `LocalProjectionsIVModel` from the top-level package namespace.

## [1.9.1] - 2026-10-14

### Fixed

- **Full pipeline run on configs without `data.datasets`.** A full run (`stage=None`, or the CLI without `--stage`) always ran the data stage, which crashed with `IndexError` for any config that uses `data.raw_data_file`, including every config in `references/configs` and the paper's Mincer example. A full run now skips the data stage when no datasets are configured and feeds `raw_data_file` straight into features. The manifest lists only the stages that ran. `run(stage="data")` without datasets raises a clear `ValueError` and creates no run folder.
- README quickstart used a non-existent data file and a `frequency` key the schema does not have. It now uses the bundled Grunfeld data and current keys, checked by a test.
- `docs/validation/benchmarks.md` no longer points to `src/examples/software_benchmarks/matlab_comparator.py`, whose source was removed. It points to the recorded `bq1989_long` benchmark and its test.

### Changed

- Model validation status has one source, `docs/validation/model_status.yaml`. `scripts/generate_model_status.py` renders the benchmarks.md §2.1 table and, with `--tex-out`, the paper's Table 1 rows; a test fails if the docs drift from the YAML. The YAML adds a `PandemicBVARModel` row and uses the paper's labels (`Known issue` for ProxySVAR and DiD, `Unresolved` for TVAR).

## [1.9.0] - 2026-10-14

### Added

- **Per-run pipeline output folders with a provenance manifest.** New YAML key `output.root` (default `data/pipeline`). Each full or single-stage run writes to `<root>/<config_stem>/<YYYYMMDD_HHMMSS>/`: `01_data/merged.parquet` (copy, when `data.merge.output_path` is unset), `02_features/features.parquet` (keeps dtypes), `03_model/model_summary.json`, and `manifest.json` (config copy and sha256, input file sha256s, git SHA when available, package version, stages run, UTC timestamps, written files). Explicit output paths are still written exactly as configured, and single-stage runs chain through them as before.
- `VECMModel(coint_rank=...)` and YAML `model.coint_rank` (default 1).
- `SVEC.max_restriction_violation`: the largest violation of the identifying restrictions in the fitted model.

### Changed

- The pipeline no longer writes `reports/model_summary.json` or `reports/transformed_data_<timestamp>.csv`. Use `model.summary_output_path` or the run folder's `03_model/model_summary.json`. `Pipeline.save_results()` is unchanged for direct callers.
- Results change for the models fixed below (BVAR family, TVECM, SVEC, sign-zero SVARs with zero restrictions); re-run analyses that use them.

### Fixed

- **Minnesota prior scaling.** `BVARModel`, `PandemicBVARModel` and `BayesianSignZeroSVARModel` multiplied the prior variance by sigma_j^2 instead of dividing by it. In the natural-conjugate form the prior for equation i, variable j is now sigma_i^2/sigma_j^2 times the tightness (Kadiyala & Karlsson 1997), so the posterior is equivariant to rescaling a variable. One shared `minnesota_prior_moments` helper replaces three identical copies.
- **VECM cointegration rank.** The rank was always 1 because `coint_rank` was never passed to statsmodels. The UK term structure rank-3 case now matches R `urca::ca.jo` (beta and alpha, 1e-8).
- **SVEC estimation.** The unconstrained Nelder-Mead fallback, which ignored the identifying restrictions, is gone, and the constrained solver no longer stops at a local optimum. A just-identified restriction set is solved directly from the ML system (restrictions and BB' = Sigma_u); an over-identified set maximises the concentrated likelihood in the free directions from several deterministic starts. If no start satisfies the restrictions to 1e-6, the fit raises `RuntimeError`. The Canada example now matches R `vars::SVEC` on raw SR and LR (1e-6).
- **Cross-sectional data and single series without an entity column.** `FeatureEngineer` no longer requires unconfigured entity or date columns; transformations run on the whole frame and resampling works without an entity. `country_list` without an entity and `start_date` without a date column raise clear errors. The paper's Mincer wage example (`references/configs/regression/mincer_wage.yaml`) now runs end to end.
- **Sign-zero SVAR zero restrictions.** `SignZeroSVARModel` and `BayesianSignZeroSVARModel` impose zero restrictions by construction (Arias, Rubio-Ramírez & Waggoner 2018, Algorithm 2) instead of accepting random rotations within 1e-10 of zero, which almost never happened. Without zero restrictions, draws are unchanged for a fixed seed. Bayesian draws with zero restrictions are from the ARW proposal; importance weights are not yet applied.
- **TVECM error-correction term.** The regressor is now ECT_{t-1} and the threshold variable ECT_{t-d} (Hansen & Seo 2002). The previous code used ECT_{t-1-d} for both, so results change for every delay, including d = 1.
- **TVAR / TVECM empty regimes.** A threshold that leaves a regime empty or below the minimum size raises `ValueError` instead of silently estimating both regimes on the full sample.
- Tests no longer write into the repository's `reports/` folder.

## [1.8.0] - 2026-10-14

### Changed

- **Four research stages: `data`, `features`, `model`, `reporting`.** README, docs, notebook, and code now use one vocabulary: data (ingest, resample, merge) → features (transform) → model (estimate, diagnostics, JSON summary) → reporting (charts, tables). The canonical names are exported as `stats_transformer.pipeline.STAGES`.
- `Pipeline.run()` is split into one method per stage: `run_data()`, `run_features()`, `run_model()`, `run_reporting()`, plus `run_eda()`. The methods can be called directly without going through `run()`. A full run (`stage=None`) calls them in order instead of duplicating the resample and merge block; return values and output files are unchanged.
- CLI `--stage` validates its value and lists the canonical stages in `--help`.
- `docs/library/architecture.md`, the agent skill, and `notebooks/0-overall-pipeline.ipynb` use the new stage names.

### Deprecated

These keep working in 1.8.0 but emit a `DeprecationWarning` and will be removed in a future release:

- `pipeline.run(stage="resample")`; use `"data"`.
- `pipeline.run(stage="regression")`; use `"model"`.

## [1.7.0] - 2026-10-13

### Changed

- **Package rename: `visualization` → `reporting`.** `src/stats_transformer/visualization/` is merged with the former `reporting/` submodule (`exporters.py`, `timeseries/` reporter and adapters) into a single `src/stats_transformer/reporting/` package covering charts, tables, exports, formatters, and defaults. Import from `stats_transformer.reporting.*`.
- Pipeline stage `reporting` replaces `visualization` (`pipeline.run(stage="reporting")`), and the YAML config key `reporting:` replaces `visualization:`. `Config.get_reporting_config()` replaces `get_visualization_config()`.
- `ReportExporter` is now importable from the top-level `stats_transformer` package.
- `tests/test_visualization/` is merged into `tests/test_reporting/`; configs, README, notebooks, agent skill, and `docs/library/architecture.md` use the new name.

### Deprecated

These keep working in 1.7.0 but emit a `DeprecationWarning` and will be removed in a future release:

- Imports from `stats_transformer.visualization` and its submodules (e.g. `stats_transformer.visualization.charts.bar`). They resolve to the same module objects under `stats_transformer.reporting`.
- `pipeline.run(stage="visualization")`.
- The `visualization:` YAML config key (used only when `reporting:` is absent or empty).
- `Config.get_visualization_config()`.

### Fixed

- **The reporting stage crashed when no model summary was available.** `Pipeline.create_visualizations` tested a DataFrame for truthiness (`not self.transformed_data`), which raised `ValueError: The truth value of a DataFrame is ambiguous` whenever `model_results` was empty, e.g. running the stage on transformed data before any model had been fit.

## [1.6.0] - 2026-08-16

### ⚠️ Breaking

- **`jupyter` is no longer a hard runtime dependency.** Install `stats-transformer[notebooks]` to run the notebooks under `notebooks/`. If you relied on `jupyter` or `IPython` being pulled in transitively by this package, add it explicitly or use the new extra. `rpy2` similarly lives under `stats-transformer[benchmarks]` (moved in 1.5.1), and a new `stats-transformer[all]` extra installs both. The core install is now substantially smaller and no longer requires a working R toolchain.

### Fixed

Several of these produced wrong numbers silently rather than raising, so results generated with earlier versions may be affected.

- **`VolatilitySVARModel.fit()` was unusable.** It did not declare `regime_column` as a required column, so `ModelBase.load_data` stripped it and `build_model` then raised "A regime column must be specified" on data that did contain one.
- **Narrative restrictions were broken under the most natural column name.** `ModelBase.load_data` hardcoded the string `'date'`, consuming that column into the index; `SignZeroSVARModel._check_narrative` then raised `KeyError: 'date'`. The same bug made the date-sorting step in `BlanchardQuahModel`, `ProxySVARModel` and `SignZeroSVARModel` dead code, so those models silently depended on input row order.
- **The literal string `"dummy"` was written into saved model metadata.** Multivariate models (VAR/VECM/SVAR family) invented a fake `target`/`independent_variables` split to satisfy a single-equation contract in `ModelBase`, and it flowed into `get_model_metadata()` and onto disk. They now report a symmetric `variables` list instead.
- **`coefficients` was silently empty for every VAR.** `get_model_metadata` assumed a single-equation `params` Series; for a system model it is a DataFrame, the extraction raised, and a bare `except Exception` swallowed it. System models now emit a nested `{equation: {term: ...}}` structure.
- **`TimeSeriesDecompositions` did not work with restricted VARs.** `RestrictedVARResults` had no `ma_rep`, which `decompositions.py` and the reporting adapters both call.
- **`RestrictedVARResults.k_trend` was always 0**, even with an intercept, because it tested against fabricated placeholder `exog_names`. Any lag-coefficient slice keyed on `k_trend` would have treated the intercept row as a lag coefficient.
- **Blanchard-Quah produced a wrong long-run impact matrix under `trend="ct"`.** The deterministic-row offset was derived by checking for `'const'`, which undercounts when a trend term is also present; all four elements of `B_0` were wrong in a 2-variable test case.
- **`DataMerger.standardize_entity` never converted country codes.** `ISO2_TO_ISO3` was an empty dict, so `"GB"` stayed `"GB"` rather than becoming `"GBR"` — the bundled country converter was never wired in.
- **Component-plus-residual plots raised on the first regressor and skipped the last.** `create_component_plus_residual_plots` passed positional indices to `sm.graphics.plot_ccpr`, but a fitted model with an intercept carries `const` at index 0. Affected every model with an intercept.
- `SpecificationRunner` reported `n_obs` as `None` for plain regression models, reading a metrics key that only panel models emit.
- `BaseFeatureEngineer` raised `AttributeError` instead of the real error when a config file was missing, because `_load_params` logged before the logger existed.

### Added

- **`ProbitModel`** for binary probit MLE, dispatchable as `model_type: probit`, with an example config at `references/configs/spector_probit.yaml`. Verified against the canonical Spector dataset.
- **Model dispatch registry** (`stats_transformer.models.registry.MODEL_REGISTRY`) replacing two duplicated if/elif chains, with an alias map so config typos such as `iv_2sls` resolve rather than silently falling back to OLS. Six previously-unreachable models became dispatchable: `logit`, `var`, `vecm`, `svar`, `volatility_svar`, `independence_svar`.
- **Config validation.** `Pipeline` now validates a `params_path` config — `model_type` is a known registry key, required fields are present — before building a model, via a revived `Config.validate()`.
- **New public exports**: `ProbitModel`, `LogitModel`, `UnsupervisedModel`, `SVARBootstrap`, `RestrictedVAR`, `RestrictedVARResults`, `VARLagSelector`, `VARForecaster`, `SVEC`. Several were implemented and tested but importable only by full module path.
- `RestrictedVARResults.ma_rep`, sharing one MA-recursion implementation with `VARForecaster`.
- **CI gates**: `ruff` (blocking), a coverage floor, and `mypy` on a growing include list. A nightly R-parity workflow runs the golden-value integration suite against R's `vars`/`svars`/`plm`/`AER`.
- **Doc-vs-code consistency tests** asserting that every model documented as **Verified**/**Implemented** is importable, and that nothing marked *Planned* already exists.
- Type annotations on `ModelBase`, `Pipeline`, `RegressionModel` and `UnsupervisedModel`.
- `tests/conftest.py` with shared fixtures. Test coverage rose from 64% to **80.35%** (78 tests to 274).

### Changed

- `Pipeline.predict()` now raises `NotImplementedError` with a clear message instead of `AttributeError`; no model in the library implements `predict()`.
- The rolling-origin `ForecastEvaluator` in `models/timeseries/analysis/` is renamed `RollingOriginEvaluator`, resolving a name collision with the instance-based `ForecastEvaluator` in `models/timeseries/utilities.py`. Only the latter was ever exported.
- `docs/extensions/models.md` corrects five class names that referred to classes which do not exist (`RestrictedVARModel`, `LagSelection`, `BootstrapInference`, `HeteroskedasticSVARModel`, `AlignmentEngine`) and now marks every model **Implemented** or *Planned*.

### Removed

- `models/timeseries/base_irf.py` (`BaseIRFEstimator`) — imported by nothing, never exported, 0% coverage.
- Stale empty test directories and dead `tests/verification/` stubs that shadowed the real benchmark harness.

## [1.5.1] - 2026-08-14

### Fixed
- `sign_restrictions` model_type dispatched to an undefined class name, raising `NameError`; now dispatches to `SignZeroSVARModel`.
- `from stats_transformer.models import *` raised `AttributeError` due to a stale entry in `__all__`.
- The `mroz_iv.yaml` example config silently ran OLS instead of the declared 2SLS replication; `IV2SLSModel` now reads `endogenous`/`instruments` from `params_path` configs.
- Unknown `model_type` and unknown pipeline `stage` values now raise `ValueError` instead of silently falling back to OLS or a full pipeline run.
- `SVEC` and `StabilityDiagnostics.ols_cusum` previously returned fabricated placeholder results; both now raise `NotImplementedError` until estimation is implemented.
- Fixed a broken import in `visualization/charts/timeseries/structural.py` that made `RestrictionHeatmap` and `SwathePlot` unusable.
- `IndependenceSVARModel` and `SignZeroSVARModel` no longer mutate global numpy RNG state; seed is now configurable per instance.
- `docker-compose.yml`'s `r-benchmarks` service no longer mutates the host's `pyproject.toml`/`uv.lock`.

## [1.5.0] - 2026-07-27

### Added
- **Structural Vector Error Correction Models (SVEC)**: Added `VECMModel` wrapper with Long-Run and Short-Run restrictions support.
- **Data-Driven SVAR Identification**: Exploiting heteroskedasticity and non-Gaussianity for shock identification.
- `ARIMAModel` for univariate ARIMA estimation, scalar fit metrics, tidy forecasts, and reporting-friendly metadata.
- ARIMA tests covering simulated AR(1)-style data, forecast output shape, and fitted parameter metadata.
- Nonlinear model features and tests.

## [1.4.0] - 2026-07-27

### Added
- **Frequentist VAR Engine**: Massive update adding Vector Autoregression capabilities.
- Advanced forecasting, residual diagnostics, and stability checks for VAR models.
- Support for restricted VARs and lag selection criteria.

## [1.3.1] - 2026-07-27

### Added
- Documented the optional `stats-transformer-architecture` agent skill.
- Minor cleanups and R integration testing wrappers.

## [1.3.0] - 2026-07-24

### Added
- Comprehensive macro time series and SVAR replication suite.
- Five new time-series models: `BlanchardQuahModel`, `ProxySVARModel`, `SignRestrictionsSVARModel`, `LocalProjectionsIVModel`, and `TimeSeriesDecompositions`.
- Four empirical paper replications: Stock and Watson (2001), Blanchard and Quah (1989), Gertler and Karadi (2015), and Jorda and Taylor (2025).
- Integrated MATLAB Engine cross-verification comparator (`tests/verification/matlab_comparator.py`) against the canonical VAR-Toolbox.
- Added optional `matlabengine` dependency for testing.
- `ReportExporter` for markdown model cards, JSON run manifests, and markdown figure indexes.

### Changed
- Reorganized `src/examples` structure: moved replications to `src/examples/academic/var`, and configuration YAML files to `references/configs`.
- Updated `svar.py` to auto-construct missing $A$ and $B$ constraint masks.

### Fixed
- Fixed Pandas object dtype initialization crash inside `BlanchardQuahModel`.

## [1.2.0] - 2026-06-16

### Added
- `PanelBuilder` for panel data construction and validation workflows.
- `PanelDiagnostics` helpers for regression diagnostics on panel model outputs.
- `SpecRunner` for running reusable regression specifications.
- `BaseIRF` foundation for impulse-response style time-series models.
- `TableGenerator` and descriptive-statistics table helpers under `stats_transformer.visualization.tables`.
- Updated heatmap behavior and bundled matplotlib styles for bar-chart and time-series visualizations.
- Packaged example dataset registry with `list_examples()`, `describe_example()`, and `load_example()`.
- `GrangerCausalityTester` for single-series and panel Granger causality tests under `stats_transformer.models.timeseries`.
- `TimeSeriesFeatureBuilder` for panel-safe lag, lead, and horizon feature construction.
- `ForecastEvaluator` for MAE, MSE, RMSE, mean error, MAPE, and observation-count metrics.
- `StationarityDiagnostics` for ADF and KPSS stationarity checks.

### Changed
- Updated README quickstart guidance to use installed-package imports and document packaged example loading.

## [1.0.1] - 2026-05-26

### Fixed
- Fixed `Pipeline` constructor-driven model selection by reading `model_type` from stored keyword arguments.

## [1.0.0] - 2026-05-12

### Added
- **Modular Visualization Framework**: Introduced a three-level architecture for highly reusable chart components.
- **Standalone Chart Components**: 9 new atomic classes for standard econometric plots (`CoefficientBarChart`, `IRFPlot`, `BinnedScatterPlot`, etc.).
- **Library-Bundled Aesthetics**: Built-in color palettes, significance stars, and matplotlib styles (`.mplstyle`) available within the package.
- **Walkthrough Documentation**: New `07_visualization.ipynb` tutorial demonstrating the abstract component API.
- **Enhanced Test Suite**: Comprehensive unit tests for all new visualization components.
- Initial release of stats-transformer.
- Core `FeatureEngineer` for robust data transformation.
- Core `RegressionModel` for standard and robust OLS.
- Core `Pipeline` for YAML-driven execution.
- Modular visualization tools (`DataVisualizer`, `ModelVisualizer`, `RegressionVisualizer`).

### Changed
- **Refactored Visualizers**: `DataVisualizer` and `RegressionVisualizer` now delegate to the underlying `charts/` module while maintaining backward compatibility.
- Updated `.gitignore` rules for more efficient tracking of academic datasets.
