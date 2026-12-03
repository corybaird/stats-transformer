# Future Model Extension Roadmap

This roadmap catalogs future model extensions, advanced structural identification schemes, and econometric methods planned for upcoming releases of `stats-transformer`. 

For the complete catalog of models already implemented and available in the library, refer to the [Implemented Models Catalog](library/models.md).

For correctness fixes to existing models and the plan for external verification against R, Stata and MATLAB, refer to the [Software Parity Benchmarks](validation/benchmarks.md#2-software-parity-benchmarks-stata-matlab-r).

---

## 0. Open Work after 1.12.0

Open items last verified against `origin/main` (release 1.11.0); for 1.12.0 only the model-completed sections (§2.1, §2.2, §2.6, §2.8, §3.1, §3.3, §3.4, §3.6, §4.5, §5.2, §5.4) were updated to reflect the models added via #164–#170. Completed items are removed from these tables and recorded in [CHANGELOG.md](../CHANGELOG.md). Open items with a GitHub issue link to it in the status column. Columns: priority (P0 = correctness/data loss, P1 = fix next release, P2 = cleanup), size (S/M/L), status (`open` or `in progress (#PR)`). Parity numbers and verification tiers live in [Software Parity Benchmarks](validation/benchmarks.md); they are not duplicated here. Paths: `st/` = `src/stats_transformer/`, `fe/` = `src/stats_transformer/featurization/`.

### Forecast evaluation

| Item | Location | Pri | Size | Status |
| --- | --- | --- | --- | --- |
| Recorded cross-language parity fixture for CRPS / pinball / DM / MCS (reference outputs from a Julia forecasting package, recorded on a host with Julia) | `tests/external_benchmarks/julia/`, `docs/validation/benchmarks.md` | P2 | S | open |

### Library correctness

| Item | Location | Pri | Size | Status |
| --- | --- | --- | --- | --- |
| `DiDModel` accepts `control_variables` but never conditions on them; SEs are unclustered, so the Lane (2025) example cannot use the paper's product-clustered TWFE inference | `st/models/regression/did.py:73-92` | P0 | M | in progress (raises on controls; conditional DiD still open); [#142](https://github.com/corybaird/stats-transformer/issues/142) |
| `BayesianSignZeroSVARModel` draws not re-weighted to the ARW conditional posterior | `st/models/timeseries/identification/bayesian_sign_zero.py:176-188` | P1 | M | open |
| `VolatilitySVARModel` regime variance ratio differs from R `svars::id.cv` | `docs/validation/model_status.yaml:200-207` | P1 | M | open |
| Nonlinear models compute AIC/BIC from summed SSR instead of $\log\det\hat\Sigma_u$ | `st/models/timeseries/nonlinear/tvar.py:172-173` (+`tvecm.py`, `stvar.py`) | P2 | S | open |
| Nonlinear models overwrite config `self.params` with the regime-1 DataFrame | `st/models/timeseries/nonlinear/tvar.py:185` | P2 | S | open |
| Upstream statsmodels SVAR type-A, $K=2$, 1-free-parameter crash | `tests/test_models/test_svar.py:42` | P2 | S | open (upstream xfail) |
| LP-extension options (`transition`, `threshold`, `gamma`, `center`, `penalty_lambda`, `n_basis`, `quantiles`, `lags`, `cumulative`, `cov_type`) are not reachable from YAML: the kind-`lp` builder branch passes only target, shock, controls, horizon and date column | `st/models/builder.py` (kind `lp`) | P1 | S | open |
| `GaRModel` does not receive `date_column` from YAML, so rows must already be in time order in pipeline runs | `st/models/builder.py` | P1 | S | open |
| `StateDependentLPModel`/`SmoothLPModel` `lags` omit target lags, unlike `LocalProjectionsModel`'s base design (which `QuantileLPModel` inherits) | `st/models/timeseries/reduced_form/lp_extensions.py` | P1 | S | open |

Planned Tier 1–4 model features remain open as detailed in §2–§5 below; the sections marked `[Completed]` (§2.1 VARX, §2.2 LP multipliers, §2.6 Fry–Pagan, §2.8 MIDAS / U-MIDAS, §3.1 max-share, §3.3 `lp_state`, §3.4 `smooth_lp`, §3.6 `quantile_lp`, §4.5 conditional forecasting, §5.2 FAVAR, §5.4 GaR) are done, most of them in 1.12.0.

### Pipeline / data

| Item | Location | Pri | Size | Status |
| --- | --- | --- | --- | --- |
| `zscore` uses full-sample mean/std per entity (look-ahead leakage) | `st/featurization/feature_engineering.py:272-276` | P1 | M | open |
| `EventStudyBuilder` clamps event horizon to sample end, fabricating tail values | `st/featurization/event_study.py:131` | P1 | S | open |
| `KMeansModel` `n_clusters` not configurable from YAML; seed hardcoded to 42 | `st/models/unsupervised/unsupervised.py:127` | P1 | S | open |
| `structural_restrictions.yaml` is a restriction-matrix input, not a standalone pipeline config | `references/configs/timeseries/identification/structural_restrictions.yaml`, `tests/test_configs/test_cross_sectional_configs.py:225` (xfail) | P2 | S | open |

### Validation / parity

| Item | Location | Pri | Size | Status |
| --- | --- | --- | --- | --- |
| R `svars::id.cv` wrapper test for `VolatilitySVARModel` | `docs/validation/model_status.yaml:207`, `benchmarks.md` §2.2.4 | P1 | M | open |
| R `svars` drivers for `IndependenceSVAR`, `CVMSVAR`, `NonGaussianSVAR` (`id.dc`/`id.cvm`/`id.ngml`) | `docs/validation/model_status.yaml:220-228` | P1 | M | open |
| R `tsDyn` drivers for `TVARModel`/`TVECMModel` | `docs/validation/model_status.yaml:241-257` | P1 | M | open |
| MATLAB host benchmarks: `BVARModel` (fixed-hyperparameter), `PandemicBVARModel` (Cascaldi-Garcia) | `tests/external_benchmarks/matlab/`, `benchmarks.md` §2.2.4 | P1 | M | open |
| Wrapper tests against MATLAB paper-spec `lp_jt2025`/`lpiv_jt2025` (long differences, lagged controls) | `benchmarks.md` §2.2.2 | P1 | S | open |
| R `lpirfs` comparator for the LP wrappers | `benchmarks.md` §2.2.4 | P2 | M | open |
| DGP-recovery simulation tests for nonlinear and Bayesian models | `tests/test_models/` | P2 | M | open |
| Stata/R drivers for `PanelIV2SLSModel` and `GMMModel` | `docs/validation/model_status.yaml:73-86` | P2 | M | open |
| External driver for `DynamicFactorModel` (MATLAB `ssm` / R `dfms`) | `docs/validation/model_status.yaml:155-160` | P2 | M | open |
| External driver for `KMeansModel` with fixed starts | `docs/validation/model_status.yaml:299-307` | P2 | S | open |

### Examples

| Item | Location | Pri | Size | Status |
| --- | --- | --- | --- | --- |
| Ghysels Ch 7 example uses `deterministic='co'` on 500 rows; book uses `'ci'` on rows 1–400 | `src/examples/timeseries/ghysels_chap7.py:13` | P2 | S | open |
| Undefined name `r_sim_data_est` | `data/examples/regression/ghysels_ch2/Chap2.py:84` | P1 | S | open |
| Miranda-Agrippino & Rey (2020, AEA P&P) replication: example still uses simulated data; port the authors' MATLAB specification (`MAIN_GFC_and_USUMP_FIGURE1/2.m`, proxy identification with Swanson's FG/LSAP factors) onto their `MAIN_DataFile.xlsx`; a frequentist ProxySVAR port gives signs opposite to their Figure 1 (global factor, cross-border flows, global liquidity, TYVIX), likely because of their Bayesian NIW prior on the short sample (124 months, 8 variables, 6 lags), so needs a Bayesian proxy-SVAR or a check against their identification code | `src/examples/academic/miranda_agrippino_rey_2020.py` | P2 | L | open ([#140](https://github.com/corybaird/stats-transformer/issues/140)) |
| Nine replication scripts compare nothing to published or reference output (Lane, Coibion–Gorodnichenko, Jarociński–Karadi, Stock–Watson, Shapiro et al., Cieślak et al., Kilian–Lütkepohl, Balke, Acosta et al.); add authors' output files and assert against them as Nakamura–Steinsson does | `src/examples/academic/` | P2 | L | open ([#139](https://github.com/corybaird/stats-transformer/issues/139)) |
| Coibion–Gorodnichenko Table 1 coefficients printed by the script are not yet compared with the paper; AR(1)-error columns use exact ML, EViews uses least squares with backcasting | `src/examples/academic/coibion_gorodnichenko_2012.py` | P2 | S | open ([#141](https://github.com/corybaird/stats-transformer/issues/141)) |
| `jorda2005estimation` row in the paper's replications table has no dedicated script | `src/examples/academic/` | P2 | S | open ([#143](https://github.com/corybaird/stats-transformer/issues/143)) |
| Move `src/examples/` to top-level `examples/` | `src/examples/` | P2 | S | open |
| Move `canada.csv`/`data_usa.csv` to `data/examples/timeseries/`; document in `data.md` | `tests/integration/var/canada.csv`, `tests/integration/{,svar/}data_usa.csv` | P2 | S | open |

### Docs

| Item | Location | Pri | Size | Status |
| --- | --- | --- | --- | --- |
| One-line docstrings are in place; add a generated API reference (MkDocs + mkdocstrings) and generate the model list from `MODEL_REGISTRY` and the example catalog from `src/examples/` so they cannot drift | `docs/` | P2 | M | open ([#144](https://github.com/corybaird/stats-transformer/issues/144)) |
| `macrodata.csv` = 100 × log-diff growth of statsmodels macrodata; say so, recommend Ghysels Ch 7 for cointegration | `docs/library/data.md` | P2 | S | open |

### Packaging / CI

| Item | Location | Pri | Size | Status |
| --- | --- | --- | --- | --- |
| Every pipeline run logs `Could not apply style default`; the default `plot_style` name does not resolve | `st/reporting/` | P2 | S | open ([#147](https://github.com/corybaird/stats-transformer/issues/147)) |
| CI builds the wheel but does not execute the notebooks | `.github/workflows/ci.yml` | P2 | M | open ([#146](https://github.com/corybaird/stats-transformer/issues/146)) |
| Remove the deprecated top-level export shim (37 names) after one release | `st/__init__.py` | P2 | S | open ([#148](https://github.com/corybaird/stats-transformer/issues/148)) |
| sdist ships `scripts/` and `docker-compose.yml` | `pyproject.toml` `[tool.hatch.build.targets.sdist]` | P2 | S | open ([#149](https://github.com/corybaird/stats-transformer/issues/149)) |
| Test hygiene: `"\+"` regex escapes warn in `test_nonlinear_models.py`; unused fixtures; R integration tests overwrite tracked `*_results.json` | `tests/` | P2 | S | open ([#149](https://github.com/corybaird/stats-transformer/issues/149)) |
| Coverage gap: `data_merger.py` 46% | `st/featurization/data_merger.py` | P2 | M | open ([#149](https://github.com/corybaird/stats-transformer/issues/149)) |
| Date-sorted time-series input keeps a shuffled integer index, so statsmodels warns "unsupported index" and cannot forecast from the fit (allowed in `pyproject.toml` filterwarnings) | `st/models/timeseries/utilities.py:55` | P2 | S | open |
| Duplicate `*_results.json` fixtures (subdir + root) | `tests/integration/{panel,regression,svars,var}_results.json` | P2 | S | open |
| No pre-commit hook / notebook output stripping | `.pre-commit-config.yaml` missing | P2 | S | open |
| Wheel force-includes example data files | `pyproject.toml:117` | P2 | M | open |
| Pin R Docker image by digest; it is `r-base:4.4.2` while the recorded outputs came from R 4.6.1 | `tests/external_benchmarks/r/Dockerfile:1` | P2 | S | open ([#149](https://github.com/corybaird/stats-transformer/issues/149)) |
| Retire legacy `tests/integration/*.R` raw-library suite | `tests/integration/` | P2 | S | open |

### Refactor

| Item | Location | Pri | Size | Status |
| --- | --- | --- | --- | --- |
| Root-logger `basicConfig`/StreamHandler in library code | `st/reporting/base.py:19` | P1 | S | open |
| Custom exception hierarchy | absent (`src/stats_transformer/exceptions.py`) | P1 | S | open |
| Uniform `random_state` handling | `st/models/unsupervised/unsupervised.py:127` | P2 | M | open |
| Decouple config loading / I/O from `ModelBase` | `st/models/base.py:20-68` | P2 | M | open |
| Split `params_` (fitted) from `params` (config) | `st/models/timeseries/nonlinear/tvar.py:185` | P2 | S | open |
| Declarative model registry replacing `if/elif` build ladders | `st/pipeline.py:173-200` | P2 | M | open |
| Expose `RestrictedVAR` (or `VARModel(mask=...)`) through YAML | `st/models/registry.py` | P2 | S | open |
| Relocate `SpecificationRunner`, `GIRFEngine` out of `models/` | `st/models/regression/spec_runner.py`, `st/models/timeseries/nonlinear/girf.py` | P2 | S | open |
| Standardized result objects / uniform multivariate schema | absent | P2 | L | open |
| Public API exports & deprecation policy | `src/stats_transformer/__init__.py` (no `Logit`/`Probit`/`ARIMA`/`SVEC`) | P2 | S | open |
| MkDocs Material docs site built in CI | absent (no `mkdocs.yml`) | P2 | M | open |

### New models (MaRCo@BIS gaps)

From §7 below; MaRCo@BIS dictionary entries not yet covered as model classes (Bańbura–Modugno ragged-edge DFM nowcasting is already tracked in §5.3, so no row here).

| Item | Location | Pri | Size | Status |
| --- | --- | --- | --- | --- |
| Hamilton (2018) regression trend-cycle filter | absent (§7) | P2 | S | open |
| Diebold–Yilmaz (2012) connectedness index (GFEVD post-processing of `var`) | planned in §2.4 `connectedness` | P2 | S | open |
| Kamber–Morley–Wong (2018) Beveridge–Nelson filter | absent (§7) | P2 | M | open |
| GLP (2015) BVAR marginal-likelihood hyperparameter selection | `st/models/timeseries/reduced_form/bvar.py` | P2 | M | open |
| MF-VAR (Schorfheide & Song, 2015) beyond the existing MIDAS | `st/models/timeseries/reduced_form/midas.py` | P2 | L | open |
| Panel VAR with exchangeable prior (Canova & Ciccarelli, 2013) | absent (§7) | P2 | L | open |
| TVP-VAR with stochastic volatility (Primiceri, 2005); intersects the MCMC deferral in §6.1 | absent (§7) | P2 | L | open |
| Higher-moment sharpening of Bayesian sign restrictions (Andrade, Ferroni & Melosi, 2023); requires paper read first | `st/models/timeseries/identification/bayesian_sign_zero.py` | P2 | M | open |

---

## 1. Roadmap Architecture & Complexity Tiers

Planned models are triaged across four implementation tiers based on mathematical complexity, optimization routines, and algorithmic dependencies:

```text
  [ Tier 1: Low Complexity ] ────► Closed-Form / OLS / Basic Matrix Algebra
               │
               ▼
  [ Tier 2: Medium Complexity ] ──► Standard Solvers / Iterative 2-Step
               │
               ▼
  [ Tier 3: Medium-High ] ────────► Numerical MLE / GARCH / Structural Breaks
               │
               ▼
  [ Tier 4: High Complexity ] ────► Dynamic Covariances / High-Dimensional / Robust Bounds
```

| Triage Tier | Algorithmic Complexity | Representative Planned Methods | Primary Computational Requirements | Target Benchmark Software |
| --- | --- | --- | --- | --- |
| **Tier 1: Low Complexity** | Low | VARX, LP Multiplier, Stambaugh Regression, Diebold-Yilmaz Connectedness, Nelson-Siegel, Fry-Pagan Selection, Survey Diagnostics | Closed-form OLS, 2SLS, QR/SVD linear algebra, analytic bias formulas | `ambropo/VAR-Toolbox`, `cacoleman16/tsecon`, R `vars` |
| **Tier 2: Medium Complexity** | Medium | Max-Share SVAR, Proxy SVAR + Sign, State-Dependent LP, Smooth LP, HAR-RV, Quantile LP, Linear DSGE Solver, Panel Time Series (MG/PMG/CCE) | Generalized eigenvalue optimization, penalized B-splines, IRLS quantile solvers, QZ decomposition | `ambropo/VAR-Toolbox`, `cacoleman16/tsecon`, R `lpirfs` |
| **Tier 3: Medium-High Complexity** | Medium / High | GARCH / EGARCH / GJR-GARCH, GAS / DCS Volatility, Bai-Perron Breaks, Markov-Switching AR, Conditional Forecasting, IVX Test, Dynamic Probit/Logit | Constrained non-linear QMLE (BHHH/L-BFGS-B), dynamic programming break search, Hamilton filter recursion | Python `arch`, `statsmodels`, `ambropo/VAR-Toolbox`, `cacoleman16/tsecon` |
| **Tier 4: High Complexity** | High | CCC / DCC-GARCH, FAVAR, Ragged-Edge DFM Nowcasting + News, Growth-at-Risk (GaR), Giacomini-Kitagawa Prior-Robust SVAR Bounds, Functional LP (FLP / FVAR) | Multi-stage dynamic covariance MLE, EM missing-data Kalman smoothing, continuous FPCA, robust set optimization | `cacoleman16/tsecon`, R `rmgarch` |

---

## 2. Tier 1: Low Complexity (Closed-Form / OLS / Basic Matrix Algebra)

### 2.1 VARX & Exogenous Regressors [Completed]
- **Description**: Vector Autoregressions augmented with exogenous deterministic and stochastic drivers $X_t$:
  $$Y_t = \sum_{i=1}^p A_i Y_{t-i} + B X_t + u_t$$
- **Implementation Strategy**: Extend regressor matrix assembly in `VARModel` to append exogenous columns and calculate dynamic multipliers.
- **Status**: Implemented in `VARXModel` (`src/stats_transformer/models/timeseries/reduced_form/varx.py`) with `ConditionalForecaster` for restricted future paths.
- **Target Benchmark**: `ambropo/VAR-Toolbox` (`VARmodel.m`), R (`vars::VAR(..., exogen=)`)

### 2.2 Local Projections Multipliers (`lp_multiplier`) [Completed]
- **Status**: PR #98 added `cumulative`, `lags` and HAC inference to `LocalProjectionsModel`. PR #105 added the 2SLS counterparts to `LocalProjectionsIVModel` (`cumulative`, `multiplier`, `lags`, `cov_type` with HAC bandwidth $h+1$).
- **Description**: Cumulative and integral multiplier estimation using local projections, estimated via 2SLS instrumented by narrative shocks $Z_t$:
  $$\sum_{j=0}^h Y_{t+j} = \beta_h \left(\sum_{j=0}^h X_{t+j}\right) + \Gamma_h W_t + \epsilon_{t+h}$$
- **Implementation Strategy**: Add cumulative summation transformations inside `LocalProjectionsIVModel`.
- **Target Benchmark**: Ramey & Zubairy (2018), `cacoleman16/tsecon` (`lp_multiplier`)

### 2.3 Stambaugh Bias-Corrected Predictive Regression
- **Description**: Analytical bias correction for predictive regressions with persistent regressors:
  $$r_{t+1} = \alpha + \beta x_t + u_{t+1}, \quad x_{t+1} = \mu + \rho x_t + v_{t+1}$$
  $$\mathbb{E}[\hat\beta - \beta] = -\frac{\sigma_{uv}}{\sigma_v^2} \left(\frac{1 + 3\rho}{T}\right)$$
- **Implementation Strategy**: Analytical post-estimation coefficient adjustment in `RegressionModel`.
- **Target Benchmark**: Stambaugh (1999), `cacoleman16/tsecon` (`predictive_regression`)

### 2.4 Diebold-Yilmaz Connectedness Index (`connectedness`)
- **Description**: Total, directional, and net spillover connectedness indices derived from generalized forecast error variance decompositions (GFEVD):
  $$S(H) = \frac{\sum_{i \ne j} \tilde\theta_{ij}(H)}{\sum_{i,j} \tilde\theta_{ij}(H)} \times 100$$
- **Implementation Strategy**: Post-processing utility consuming `VARModel` GFEVD matrices.
- **Target Benchmark**: Diebold & Yilmaz (2012), `cacoleman16/tsecon` (`connectedness`)

### 2.5 Nelson-Siegel & Svensson Yield Curve Models
- **Description**: Parametric yield curve fitting based on level, slope, and curvature factor loadings:
  $$y(\tau) = \beta_0 + \beta_1 \left(\frac{1 - e^{-\lambda \tau}}{\lambda \tau}\right) + \beta_2 \left(\frac{1 - e^{-\lambda \tau}}{\lambda \tau} - e^{-\lambda \tau}\right)$$
- **Implementation Strategy**: Closed-form OLS given fixed decay parameter $\lambda$ or 1D grid search.
- **Target Benchmark**: Nelson & Siegel (1987), `cacoleman16/tsecon` (`nelson_siegel`)

### 2.6 Fry-Pagan Median Target Selection [Completed]
- **Status**: Implemented via `get_representative_draw()` in `SignZeroSVARModel` and `BayesianSignZeroSVARModel`.
- **Description**: Selection routine finding the single structural identification draw $Q^*$ whose IRF profile minimizes quadratic distance to the pointwise median IRF:
  $$Q^* = \arg\min_k \sum_{i,j,h} \left( \frac{\text{IRF}_{i,j,h}^{(k)} - \text{median}_{i,j,h}}{\text{std}_{i,j,h}} \right)^2$$
- **Implementation Strategy**: Post-draw selection helper in `SignZeroSVARModel` and `BayesianSignZeroSVARModel`.
- **Target Benchmark**: Fry & Pagan (2011), `ambropo/VAR-Toolbox` (`VARsign.m`)

### 2.7 Survey Expectations Diagnostics
- **Description**: Diagnostic regression tests for forecast rationality and informational frictions:
  - Coibion-Gorodnichenko: $x_{t+h} - F_t x_{t+h} = \alpha + \beta (F_t x_{t+h} - F_{t-1} x_{t+h}) + \epsilon_{t+h}$
  - Mincer-Zarnowitz: $x_{t+h} = \alpha + \beta F_t x_{t+h} + \epsilon_{t+h}$
- **Implementation Strategy**: Linear regression helper with Newey-West standard errors.
- **Target Benchmark**: Coibion & Gorodnichenko (2015), `cacoleman16/tsecon` (`cg_regression`)

---

### 2.8 MIDAS / U-MIDAS Regressions [Completed]
- **Status**: Implemented via `UMIDASModel` and `MIDASModel` (`src/stats_transformer/models/timeseries/reduced_form/midas.py`).
- **Description**: Mixed-data sampling regressions bridging mixed-frequency predictors: unconstrained (U-MIDAS) OLS on aligned lag blocks and algebraically constrained MIDAS weighting schemes.
- **Target Benchmark**: `cacoleman16/tsecon` (`midas`)

---

## 3. Tier 2: Medium Complexity (Standard Solvers / Iterative 2-Step)

### 3.1 Max-Share / Max-FEV SVAR [Completed]
- **Description**: Identification of news and technology shocks by finding an impact rotation column $q$ that maximizes forecast error variance contribution at horizon $H$:
  $$\max_{q} q' V(H) q \quad \text{s.t.} \quad q' q = 1$$
- **Implementation Strategy**: Generalized eigenvalue decomposition of the target horizon FEVD matrix.
- **Status**: Implemented as `MaxShareSVARModel` (`src/stats_transformer/models/timeseries/identification/max_share.py`).
- **Target Benchmark**: Barsky & Sims (2011), Uhlig (2004), `cacoleman16/tsecon` (`max_share_svar`)

### 3.2 Proxy SVAR Combined with Sign Restrictions
- **Description**: Joint structural identification where an external instrument pins down the first column of the impact matrix and remaining columns are restricted via sign inequalities.
- **Implementation Strategy**: Combine `ProxySVARModel` first-stage instrument regression with QR sign-rotation acceptance loop on the orthogonal subspace.
- **Target Benchmark**: `ambropo/VAR-Toolbox` (`VARsign_proxy.m`)

### 3.3 State-Dependent Local Projections (`lp_state`) [Completed]
- **Description**: Local projections with dynamics interacted with continuous or binary regime indicator $F(z_t)$:
  $$Y_{t+h} = F(z_t) (\alpha_h^{(1)} + \beta_h^{(1)} X_t) + (1 - F(z_t)) (\alpha_h^{(2)} + \beta_h^{(2)} X_t) + \Gamma_h W_t + \epsilon_{t+h}$$
- **Implementation Strategy**: Extend `LocalProjectionsModel` with interaction terms and regime-specific HAC inference.
- **Status**: Implemented as `StateDependentLPModel` (`src/stats_transformer/models/timeseries/reduced_form/lp_extensions.py`).
- **Target Benchmark**: Ramey & Zubairy (2018), `cacoleman16/tsecon` (`lp_state`)

### 3.4 Smooth Local Projections (`smooth_lp`) [Completed]
- **Description**: Regularized local projections estimating impulse responses across all horizons simultaneously via penalized B-spline basis expansion:
  $$\min_{\theta} \sum_{h=0}^H \| Y_{t+h} - B_h \theta X_t \|^2 + \lambda \theta' D' D \theta$$
- **Implementation Strategy**: Ridge-regularized generalized least squares with cross-validated penalty $\lambda$.
- **Status**: Implemented as `SmoothLPModel` (`src/stats_transformer/models/timeseries/reduced_form/lp_extensions.py`).
- **Target Benchmark**: Barnichon & Brownlees (2019), `cacoleman16/tsecon` (`smooth_lp`)

### 3.5 Heterogeneous Autoregressive Realized Volatility (HAR-RV)
- **Description**: Multi-component volatility model aggregating daily, weekly, and monthly realized variance:
  $$RV_{t+1}^{(d)} = \beta_0 + \beta_d RV_t^{(d)} + \beta_w RV_t^{(w)} + \beta_m RV_t^{(m)} + \epsilon_{t+1}$$
- **Implementation Strategy**: Rolling multi-frequency feature extraction followed by robust OLS.
- **Target Benchmark**: Corsi (2009), `cacoleman16/tsecon` (`har_rv`)

### 3.6 Quantile Local Projections (`quantile_lp`) [Completed]
- **Description**: Estimating horizon-dependent conditional quantile impulse responses:
  $$Q_{\tau}(Y_{t+h} | X_t, W_t) = \alpha_h(\tau) + \beta_h(\tau) X_t + \Gamma_h(\tau) W_t$$
- **Implementation Strategy**: Iteratively reweighted least squares (IRLS) quantile solver across projection horizons.
- **Status**: Implemented as `QuantileLPModel` (`src/stats_transformer/models/timeseries/reduced_form/lp_extensions.py`).
- **Target Benchmark**: `cacoleman16/tsecon` (`quantile_lp`)

### 3.7 Linear Rational Expectations DSGE Solver (`dsge_solve`)
- **Description**: Solving linear first-order rational expectations systems:
  $$A \mathbb{E}_t [y_{t+1}] = B y_t + C x_t$$
- **Implementation Strategy**: Generalized Schur / QZ matrix decomposition implementing Blanchard-Kahn saddle-path stability conditions.
- **Target Benchmark**: Blanchard & Kahn (1980), Klein (2000), `cacoleman16/tsecon` (`dsge_solve`)

### 3.8 Panel Time Series (MG, PMG, CCE-MG)
- **Description**: Heterogeneous and cross-sectionally dependent panel estimators:
  - Mean Group (MG): unweighted average of entity-specific coefficients.
  - Pooled Mean Group (PMG): common long-run cointegrating vectors with heterogeneous short-run adjustment.
  - Common Correlated Effects (CCE-MG): cross-sectional averages proxying for unobserved common factors.
- **Implementation Strategy**: Multi-entity estimation loop with Pesaran (2006) cross-sectional augmentation.
- **Target Benchmark**: Pesaran (2006), `cacoleman16/tsecon` (`panel_mean_group`)

---

## 4. Tier 3: Medium-High Complexity (Numerical MLE / Nonlinear Optimization)

### 4.1 Univariate GARCH Suite (GARCH, GJR-GARCH, EGARCH)
- **Description**: Autoregressive conditional heteroskedasticity models capturing volatility clustering and leverage asymmetries:
  $$\sigma_t^2 = \omega + \sum_{i=1}^q (\alpha_i + \gamma_i \mathbb{I}(\epsilon_{t-i} < 0)) \epsilon_{t-i}^2 + \sum_{j=1}^p \beta_j \sigma_{t-j}^2$$
- **Implementation Strategy**: Constrained quasi-maximum likelihood estimation (QMLE) with analytical gradients and Bollerslev-Wooldridge standard errors.
- **Target Benchmark**: Engle (1982), Bollerslev (1986), Python `arch`, `cacoleman16/tsecon` (`garch`)

### 4.2 Generalized Autoregressive Score (GAS / DCS) Volatility
- **Description**: Observation-driven time-varying parameter model driven by the score of the conditional distribution:
  $$f_{t+1} = \omega + \sum_{i=1}^p A_i s_t + \sum_{j=1}^q B_j f_{t-j}, \quad s_t = S_t \nabla_t$$
- **Implementation Strategy**: Numerical MLE under Gaussian and Student-$t$ conditional densities.
- **Target Benchmark**: Creal, Koopman, & Lucas (2013), `cacoleman16/tsecon` (`gas_volatility`)

### 4.3 Bai-Perron Multiple Structural Breaks
- **Description**: Dynamic programming algorithm estimating $m$ unknown break dates in linear regression systems:
  $$\min_{(T_1, \dots, T_m)} \sum_{k=1}^{m+1} \sum_{t=T_{k-1}+1}^{T_k} (y_t - x_t' \beta_k)^2$$
- **Implementation Strategy**: Triangular sum-of-squares matrix search with Sup-F tests and BIC selection.
- **Target Benchmark**: Bai & Perron (1998, 2003), `cacoleman16/tsecon` (`bai_perron`)

### 4.4 Markov-Switching Autoregression (MS-AR)
- **Description**: Autoregressive system with discrete unobserved Markov state regimes $S_t \in \{1, \dots, M\}$:
  $$y_t = \mu(S_t) + \sum_{i=1}^p \phi_i(S_t) y_{t-i} + \sigma(S_t) \epsilon_t$$
- **Implementation Strategy**: Hamilton filter recursion with numerical log-likelihood optimization and smoothed probabilities.
- **Target Benchmark**: Hamilton (1989), `statsmodels.tsa.regime_switching`, `cacoleman16/tsecon` (`markov_switching_ar`)

### 4.5 Counterfactual Conditional Forecasting & Scenario Projections [Completed]
- **Description**: Generating system forecasts conditional on specified future shock trajectories or fixed endogenous variable paths:
  $$\mathbb{E}[Y_{T+1:T+H} | Y_{1:T}, \mathcal{R} \epsilon_{T+1:T+H} = r]$$
- **Implementation Strategy**: Waggoner & Zha (1999) restricted least squares shock inversion.
- **Status**: Implemented via `ConditionalForecaster` (`src/stats_transformer/models/timeseries/reduced_form/varx.py`).
- **Target Benchmark**: `ambropo/VAR-Toolbox` (`VARcondfore.m`), Bańbura et al. (2015)

### 4.6 Persistence-Robust IVX Testing
- **Description**: Robust inference in predictive regressions with near-unit-root or persistent predictors via mildly integrated instrument construction.
- **Implementation Strategy**: IVX filter generation followed by instrumental variables estimation and Wald tests.
- **Target Benchmark**: Kostakis, Magdalinos, & Stamatogiannis (2015), `cacoleman16/tsecon` (`ivx_test`)

### 4.7 Dynamic Probit & Logit Models
- **Description**: Autoregressive binary classification models for recession forecasting with lagged probability feedback.
- **Implementation Strategy**: Numerical maximum likelihood estimation under log-concave binary densities.
- **Target Benchmark**: Kauppi & Saikkonen (2008), `cacoleman16/tsecon` (`recession_probit`)

---

## 5. Tier 4: High Complexity (Dynamic Covariances / High-Dimensional / Robust Bounds)

### 5.1 Multivariate GARCH (CCC / DCC-GARCH)
- **Description**: Dynamic conditional correlation model decomposing covariance into time-varying standard deviations and correlations:
  $$\Sigma_t = D_t R_t D_t, \quad Q_t = (1 - \alpha - \beta) \bar Q + \alpha \epsilon_{t-1}^* {\epsilon_{t-1}^*}' + \beta Q_{t-1}$$
- **Implementation Strategy**: Two-stage quasi-maximum likelihood optimization with positive definiteness projection constraints.
- **Target Benchmark**: Bollerslev (1990), Engle (2002), `cacoleman16/tsecon` (`dcc_garch`)

### 5.2 Factor-Augmented VAR (FAVAR) [Completed]
- **Description**: VAR augmenting observed macroeconomic variables $Y_t$ with unobserved latent factors $F_t$ extracted from large data panels $X_t$.
- **Implementation Strategy**: Two-step principal components extraction with factor rotation and structural impulse response mapping.
- **Status**: Implemented as `FAVARModel` (`src/stats_transformer/models/timeseries/reduced_form/favar.py`).
- **Target Benchmark**: Bernanke, Boivin, & Eliasz (2005), `cacoleman16/tsecon` (`favar`)

### 5.3 Ragged-Edge DFM Nowcasting with News Decomposition
- **Description**: Maximum likelihood dynamic factor model supporting unbalanced panel ragged edges and news attribution decomposition:
  $$\mathcal{N}_{t} = \mathbb{E}[y_{t+h} | \Omega_{\text{new}}] - \mathbb{E}[y_{t+h} | \Omega_{\text{old}}] = \sum_i \beta_i (v_{i,t} - \mathbb{E}[v_{i,t} | \Omega_{\text{old}}])$$
- **Implementation Strategy**: Expectation-Maximization (EM) algorithm with missing-data Kalman smoother and Bańbura-Modugno shock attribution.
- **Target Benchmark**: Doz, Giannone, & Reichlin (2011), Bańbura & Modugno (2014), `cacoleman16/tsecon` (`dfm_nowcast`, `dfm_news`)

### 5.4 Growth-at-Risk (GaR) Modeling [Completed]
- **Description**: Macroeconomic downside risk evaluation estimating conditional quantiles, fitting skewed-$t$ parametric densities, and computing tail loss probabilities.
- **Implementation Strategy**: Koenker-Bassett quantile regressions, Azzalini skew-$t$ density parameter inversion, and monotone quantile rearrangement.
- **Status**: Implemented as `GaRModel` (`src/stats_transformer/models/timeseries/reduced_form/gar.py`).
- **Target Benchmark**: Adrian, Boyarchenko, & Giannone (2019), `cacoleman16/tsecon` (`growth_at_risk`)

### 5.5 Giacomini-Kitagawa Prior-Robust SVAR Bounds
- **Description**: Set-identified structural VAR inference providing prior-robust bounds without requiring uniform Haar prior imposition over orthogonal rotation matrices $Q$.
- **Implementation Strategy**: Numerical global optimization minimizing and maximizing structural target responses over the identified set $\mathcal{Q}(B)$.
- **Target Benchmark**: Giacomini & Kitagawa (2021), `cacoleman16/tsecon` (`robust_svar_bounds`)

### 5.6 Functional Local Projections & FVAR (`flp`)
- **Description**: Impulse response analysis for continuous curve-valued outcomes such as high-frequency yield curves:
  $$Y_{t+h}(u) = \alpha_h(u) + \beta_h(u) X_t + \epsilon_{t+h}(u), \quad u \in [0, 1]$$
- **Implementation Strategy**: Functional Principal Component Analysis (FPCA) dimensionality reduction followed by multi-horizon curve projection.
- **Target Benchmark**: Inoue & Rossi (2021), `cacoleman16/tsecon` (`flp`)

---

## 6. Deferred Scope & Architecture Boundaries

### 6.1 Explicitly Deferred Scope
- **General Bayesian MCMC Sampling**: Gibbs samplers, Metropolis-Hastings chains, and hierarchical state-space priors are explicitly deferred to maintain a lightweight codebase without external C++/sampler dependencies. Analytical conjugate Bayesian estimation (see `BVARModel`, `PandemicBVARModel`, and `BayesianSignZeroSVARModel` in [Implemented Models Catalog](library/models.md#55-analytical-conjugate-bayesian-var-bvarmodel)) is in scope because its posterior moments and QR rotations are available in closed form.
- **High-Dimensional Penalized VARs**: Regularized L1/L2 lasso and elastic net VAR estimators are deferred to a dedicated high-dimensional module.

### 6.2 Model Registry and Utility Tooling Harmonization
- **Estimator and Utility Decoupling**: Separate standalone `ModelBase` statistical estimators from post-estimation computation engines (`GIRFEngine`) and batch runners (`SpecificationRunner`).
- **Restricted VAR Pipeline Integration**: Expose `RestrictedVAR` through `params.yaml` either via a dedicated `restricted_var` model key or through `model.var.restrictions` configuration in `VARModel`.
- **Multi-Specification Runner Relocation**: Relocate `SpecificationRunner` from `src/stats_transformer/models/regression/` to `src/stats_transformer/pipeline/` or `src/stats_transformer/reporting/` to maintain `models/` exclusively for single-model estimators.
- **Simulation Engine Relocation**: Relocate `GIRFEngine` to a dedicated time series diagnostics or IRF calculation module.

---

## 7. MaRCo@BIS coverage

Mapping between the MaRCo@BIS model dictionary — 30 entries in [`skills/model-dictionary/index.yaml`](https://github.com/bis-med-it/marco-BIS/blob/main/skills/model-dictionary/index.yaml) of [Lombardi, Park & Perez-Cruz (2026), *MaRCo@BIS: AI-agentic econometric analysis for central bankers*, BIS Working Paper No 1395](https://www.bis.org/publ/work1395.htm) — and the models implemented in `stats-transformer` on this branch. "Covered" means the model class exists; parity against each MaRCo replication script (data, spec, published output) is a separate follow-up item, distinct from the software parity benchmarks in [Software Parity Benchmarks](validation/benchmarks.md#2-software-parity-benchmarks-stata-matlab-r).

### Covered (21)

| MaRCo id | stats-transformer key | Module |
| --- | --- | --- |
| `sims_1980_var` | `var` | `st/models/timeseries/reduced_form/var.py` (`VARModel`) |
| `litterman_1986_bvar` | `bvar` (Minnesota prior) | `st/models/timeseries/reduced_form/bvar.py` (`BVARModel`) |
| `cee_1996_flow_of_funds` | `svar` (Cholesky A/B) | `st/models/timeseries/identification/svar.py` (`SVARModel`) |
| `cee_1999_monetary_svar` | `svar` (Cholesky A/B) | `st/models/timeseries/identification/svar.py` (`SVARModel`) |
| `kilian_2009_oil_svar` | `svar` (Cholesky A/B) | `st/models/timeseries/identification/svar.py` (`SVARModel`) |
| `bgr_2010_large_bvar` | `bvar` | `st/models/timeseries/reduced_form/bvar.py` (`BVARModel`) |
| `bbe_2005_favar` | `favar` | `st/models/timeseries/reduced_form/favar.py` (`FAVARModel`) |
| `banbura_giannone_lenza_2015_conditional_forecasts` | `varx` (`ConditionalForecaster`, constrained-path conditional forecasts with minimum-norm structural shocks) | `st/models/timeseries/reduced_form/varx.py` |
| `uhlig_2005_sign_restrictions` | `sign_restrictions` | `st/models/timeseries/identification/sign_zero.py` (`SignZeroSVARModel`, plus Fry–Pagan median-target selection, §2.6) |
| `antolin_diaz_rubio_ramirez_2018` | `bsvar_sign_zero` (sign, zero and narrative restrictions; ARW 2018 zero-restriction algorithm) | `st/models/timeseries/identification/bayesian_sign_zero.py` (`BayesianSignZeroSVARModel`) |
| `gertler_karadi_2015_proxy_svar` | `proxy_svar` | `st/models/timeseries/identification/proxy_svar.py` (`ProxySVARModel`) |
| `mertens_ravn_2013_tax_proxy_svar` | `proxy_svar` | `st/models/timeseries/identification/proxy_svar.py` (`ProxySVARModel`) |
| `romer_romer_2004_narrative_mp` | `proxy_svar` (shock series as external instrument; downstream `local_projections`/`lp_iv`) | `st/models/timeseries/identification/proxy_svar.py`, `st/models/timeseries/reduced_form/local_projections*.py` |
| `rigobon_2003_heteroskedasticity_id` | `volatility_svar` (regime variance shifts) | `st/models/timeseries/identification/volatility.py` (`VolatilitySVARModel`) |
| `lenza_primiceri_2022_covid_var` | `pandemic_bvar` (variance-scaled outlier treatment) | `st/models/timeseries/reduced_form/pandemic_bvar.py` (`PandemicBVARModel`) |
| `lanne_meitz_saikkonen_2017_nongaussian_svar` | `non_gaussian_svar` | `st/models/timeseries/identification/non_gaussian.py` (`NonGaussianSVARModel`) |
| `jorda_2005_lp` | `local_projections` | `st/models/timeseries/reduced_form/local_projections.py` (`LocalProjectionsModel`) |
| `stock_watson_2018_lpiv` | `lp_iv` | `st/models/timeseries/reduced_form/local_projections_iv.py` (`LocalProjectionsIVModel`) |
| `auerbach_gorodnichenko_2012` | `stvar` (smooth-transition VAR) | `st/models/timeseries/nonlinear/stvar.py` (`STVARModel`) |
| `blanchard_quah_1989` | `blanchard_quah` (long-run restrictions) | `st/models/timeseries/identification/blanchard_quah.py` (`BlanchardQuahModel`) |
| `gali_1999_technology_var` | `blanchard_quah` (long-run restrictions) | `st/models/timeseries/identification/blanchard_quah.py` (`BlanchardQuahModel`) |

Registry entries for the v1.12.0 models (FAVAR, VARX, U-MIDAS, MIDAS, Growth-at-Risk, Max-Share) are in `MODEL_REGISTRY` (`model_type`: `favar`, `varx`, `umidas`, `midas`, `gar`, `max_share_svar`; see [`src/stats_transformer/models/registry.py`](../src/stats_transformer/models/registry.py)).

### Partial (3)

| MaRCo id | What exists | What is missing |
| --- | --- | --- |
| `glp_2015_prior_selection` | `BVARModel` with Minnesota prior (`lambda1`–`lambda4`, conjugate posterior draws) | Marginal-likelihood-based hyperparameter selection (grid/optimization over shrinkage as in Giannone, Lenza & Primiceri, 2015); hyperparameters are fixed config today | 
| `banbura_modugno_2014_bdfm` | `DynamicFactorModel` (EM + Kalman smoother on a balanced panel, missing values tolerated in the likelihood) | Ragged-edge mixed-frequency nowcasting with publication lags and news decomposition — tracked as the Tier 4 plan in §5.3 (Bańbura & Modugno 2014 is its target benchmark) |
| `schorfheide_song_2015_mfvar` | Mixed-frequency regressions: `UMIDASModel`/`MIDASModel` | Bayesian state-space MF-VAR (stacked mixed-frequency BVAR, Minnesota prior); MIDAS covers univariate mixed-frequency forecasting only |

### Missing (6)

| MaRCo id | Size | One-line plan |
| --- | --- | --- |
| `hamilton_2018_filter` | S | Regression-based trend/cycle split (`y_{t+h}` on lagged levels), a closed-form OLS filter; add as a utility next to `TimeSeriesDecompositions` |
| `diebold_yilmaz_2012_connectedness` | S | GFEVD post-processing of `VARModel` (total/directional/net spillover indices) — already planned as §2.4 `connectedness` |
| `kamber_morley_wong_2018_bnf` | M | Beveridge–Nelson decomposition with signal-to-noise bias correction from an auxiliary AR(p) fit |
| `canova_ciccarelli_2013_panel_var` | L | Panel VAR with exchangeable (Bayesian hierarchical) pooling of cross-unit dynamics; builds on `PanelRegressionModel` data handling but needs factor-style shrinkage structure |
| `primiceri_2005_tvpvar` | L | TVP-VAR with stochastic volatility via Gibbs sampling — MCMC-heavy, intersects the general-MCMC deferral in §6.1, so reconsider the boundary before committing |
| `andrade_ferroni_melosi_2023_higher_moments` | M | Sharpening of sign-restriction posteriors with higher-moment (non-Gaussian) restrictions; extends `BayesianSignZeroSVARModel`, requires a paper read first |

