# Implemented Models Catalog

`stats-transformer` provides a comprehensive suite of econometric and statistical models. Every estimator model exposes a unified API contract via `ModelBase` and can be executed either programmatically via Python or configured in YAML and orchestrated via `Pipeline` (post-estimation utilities such as `GIRFEngine` and `ConditionalForecaster` operate on fitted models rather than implementing the fit contract).

---

## 1. Master Model Inventory & Reference Tables

### Column Definitions
- **YAML Pipeline Key**: The string identifier passed to `model.model_type` in `params.yaml` (e.g. `ols`, `var`, `logit`). Classes marked as `None` are invoked exclusively via direct Python API.
- **Direct Python API**: The importable class name for programmatic Python invocation (`from stats_transformer.models import ...`).
- **Benchmark Dataset**: The packaged empirical dataset used to fit and verify the model.
- **Reference Target**: The reference function, package, or toolbox in R, Stata, or MATLAB against which the model is compared.
- **Verification Parity Status**:
  - **Verified**: A wrapper test in `tests/test_external_parity/` asserts parameter point estimates, standard errors, or structural impact matrices against outputs recorded from the reference software (Stata, MATLAB, R), at the tolerance shown. See [Software Parity Benchmarks](../validation/benchmarks.md#2-software-parity-benchmarks-stata-matlab-r).
  - **Implemented**: Class is fully implemented and covered by unit/integration tests in Python, with cross-language benchmarks planned or in development.
  - **Known issue**: A documented library issue tracked as a strict `xfail` in `tests/test_external_parity/` (or an open bug with a recorded failure); see [Software Parity Benchmarks](../validation/benchmarks.md#2-software-parity-benchmarks-stata-matlab-r).
  - **Utility Wrapper**: Helper or grid runner orchestrating underlying model fits.

### 1.1 Cross-Language Numerically Verified Models

These models are asserted by automated wrapper tests against outputs recorded from native Stata, MATLAB, or R routines on packaged benchmark datasets. Tolerances are relative unless stated.

| Family | Class Name | YAML Pipeline Key | Direct Python API | Benchmark Dataset | Reference Target | Verification Parity Status |
| --- | --- | --- | --- | --- | --- | --- |
| **Applied Regression** | `RegressionModel` | `ols` | `RegressionModel` | Longley (`data/examples/regression/longley.csv`) | R `stats::lm`, Stata `regress`, MATLAB `mldivide` | **Verified** ($10^{-7}$) |
| **Applied Regression** | `RobustOLSModel` | `robust_ols` | `RobustOLSModel` | Longley (`data/examples/regression/longley.csv`) | R `sandwich::vcovHC`, Stata `regress, vce(hc1/hc2/hc3)` | **Verified** (HC1, HC2, HC3, $10^{-6}$) |
| **Applied Regression** | `IV2SLSModel` | `iv` (`iv_2sls`, `2sls`) | `IV2SLSModel` | Mroz (`data/examples/regression/mroz.csv`) | R `AER::ivreg`, Stata `ivregress 2sls` | **Verified** ($10^{-6}$) |
| **Applied Regression** | `PanelRegressionModel` | `panel_ols` | `PanelRegressionModel` | Grunfeld (`data/examples/regression/grunfeld.csv`) | R `plm::plm`, Stata `xtreg, fe` | **Verified** (fixed effects, $10^{-6}$) |
| **Discrete Choice** | `LogitModel` | `logit` | `LogitModel` | Spector & Mazzeo (`data/examples/discrete/spector.csv`) | R `stats::glm`, Stata `logit` | **Verified** ($10^{-5}$) |
| **Discrete Choice** | `ProbitModel` | `probit` | `ProbitModel` | Spector & Mazzeo (`data/examples/discrete/spector.csv`) | R `stats::glm(probit)`, Stata `probit` | **Verified** ($10^{-5}$) |
| **Unsupervised Learning** | `PCAModel` | `pca` | `PCAModel` | Longley (`data/examples/regression/longley.csv`) | R `stats::prcomp`, Stata `pca` | **Verified** ($10^{-8}$) |
| **Reduced-Form Time Series** | `VARModel` | `var` | `VARModel` | US Macro growth rates (`data/examples/timeseries/macrodata.csv`) | R `vars::VAR`, Stata `var` | **Verified** ($10^{-8}$) |
| **Reduced-Form Time Series** | `VECMModel` | `vecm` | `VECMModel` | Ghysels & Marcellino Ch 7 (`data/examples/timeseries/ghysels_ch7/`), US Macro | R `urca::ca.jo`, Stata `vec`, MATLAB `vecm` | **Verified** (rank 1 and rank 3, `ci` and `co`, $10^{-6}$) |
| **Reduced-Form Time Series** | `ARIMAModel` | `arima` | `ARIMAModel` | US Macro growth rates (`data/examples/timeseries/macrodata.csv`) | R `stats::arima`, Stata `arima` | **Verified** (log-likelihood $10^{-7}$) |
| **Reduced-Form Time Series** | `LocalProjectionsModel` | `local_projections` | `LocalProjectionsModel` | JT Macro (`data/examples/matlab_examples/JT2025_Data.xlsx`) | Stata `regress` per horizon (HC3) | **Verified** (level-lead spec, $10^{-6}$) |
| **Reduced-Form Time Series** | `LocalProjectionsIVModel` | `lp_iv` | `LocalProjectionsIVModel` | JT Macro (`data/examples/matlab_examples/JT2025_Data.xlsx`) | Stata `ivregress 2sls` per horizon | **Verified** (level-lead spec, $10^{-6}$) |
| **Structural Identification** | `BlanchardQuahModel` | `blanchard_quah` | `BlanchardQuahModel` | Blanchard & Quah (`data/examples/matlab_examples/BQ1989_Data.xlsx`) | MATLAB `VAR-Toolbox 4.0`, R `vars::BQ` | **Verified** ($10^{-8}$) |
| **Structural Identification** | `SVARModel` | `svar` | `SVARModel` | Canada (`tests/integration/var/canada.csv`) | R `vars::SVAR` | **Verified** (A-model, $10^{-4}$, sign and scale normalised) |

### 1.2 Implemented Models (Python Tested, External Parity Benchmarks Planned)

These models are fully implemented and covered by automated Python unit and integration test suites. External cross-language comparators are planned, in development, or blocked on a library fix; see Section 2.2 of [Software Parity Benchmarks](../validation/benchmarks.md#2-software-parity-benchmarks-stata-matlab-r).

| Family | Class Name | YAML Pipeline Key | Direct Python API | Benchmark Dataset | Reference Target | Verification Parity Status |
| --- | --- | --- | --- | --- | --- | --- |
| **Applied Regression** | `PanelIV2SLSModel` | `panel_iv` | `PanelIV2SLSModel` | Grunfeld (`data/examples/regression/grunfeld.csv`) | R `fixest::feols`, Stata `xtivreg` | **Implemented** |
| **Applied Regression** | `GMMModel` | `gmm` | `GMMModel` | Greenbook (`data/examples/academic/coibion_gorodnichenko_2012/`) | R `gmm::gmm`, Stata `gmm` | **Implemented** |
| **Applied Regression** | `DiDModel` | `did` | `DiDModel` | Policy Loans (`data/examples/academic/lane_2025/`) | R `did::att_gt`, Stata `csdid` | **Known issue** (control variables accepted but unused; standard errors not yet validated, benchmarks.md 2.2.3) |
| **Applied Regression** | `SpecificationRunner` | `None` | `SpecificationRunner` | Longley (`data/examples/regression/longley.csv`) | Custom grid runner | **Utility Wrapper** |
| **Unsupervised Learning** | `KMeansModel` | `kmeans` | `KMeansModel` | Spector & Mazzeo (`data/examples/discrete/spector.csv`) | R `stats::kmeans`, Stata `cluster kmeans` | **Implemented** |
| **Reduced-Form Time Series** | `RestrictedVAR` | `None` | `RestrictedVAR` | US Macro (`data/examples/timeseries/macrodata.csv`) | R `vars::restrict`, Stata `var (constrained)` | **Implemented** |
| **Reduced-Form Time Series** | `BVARModel` | `bvar` | `BVARModel` | FOMC Surprises (`data/examples/academic/jarocinski_karadi_2020/`) | R `BVAR::bvar`, Stata `bayes: var` | **Implemented** |
| **Reduced-Form Time Series** | `DynamicFactorModel` | `dynamic_factor` | `DynamicFactorModel` | Global Factor (`data/examples/academic/miranda_agrippino_rey_2020/`) | R `MARSS`, Stata `dfactor` | **Implemented** |
| **Reduced-Form Time Series** | `PandemicBVARModel` | `pandemic_bvar` | `PandemicBVARModel` | US Macro (`data/examples/timeseries/macrodata.csv`) | Cascaldi-Garcia (2022) | **Implemented** |
| **Structural Identification** | `ProxySVARModel` | `proxy_svar` | `ProxySVARModel` | GK Macro (`data/examples/matlab_examples/GK2015_Data.xlsx`) | R `svars`, MATLAB `VAR-Toolbox 4.0` | **Verified** (MATLAB `gk2015_iv`, $2 \times 10^{-8}$) |
| **Structural Identification** | `SignZeroSVARModel` | `sign_restrictions` (`sign_zero`) | `SignZeroSVARModel` | Kilian & Lütkepohl (`data/examples/timeseries/macrodata.csv`) | MATLAB `VAR-Toolbox 4.0`, R `BMR` | **Implemented** (zero restrictions by construction, ARW 2018) |
| **Structural Identification** | `BayesianSignZeroSVARModel` | `bsvar_sign_zero` (`bayesian_sign_zero`) | `BayesianSignZeroSVARModel` | UK SVAR (`data/examples/timeseries/macrodata.csv`) | Bank of England (Brignone & Piffer 2025), Arias et al. (2018) | **Implemented** (zero restrictions by construction; ARW importance weights not applied) |
| **Structural Identification** | `VolatilitySVARModel` | `volatility_svar` | `VolatilitySVARModel` | US output gap, inflation, rate (`tests/integration/svar/data_usa.csv`) | R `svars::id.cv` | **Unresolved** (regime variance ratios differ from R by up to 0.16) |
| **Structural Identification** | `IndependenceSVARModel` | `independence_svar` | `IndependenceSVARModel` | FastICA Macro Panel (`data/examples/timeseries/macrodata.csv`) | R `svars::id.dc` | **Implemented** |
| **Structural Identification** | `CVMSVARModel` | `cvm_svar` (`cvm`) | `CVMSVARModel` | FastICA Macro Panel (`data/examples/timeseries/macrodata.csv`) | R `svars::id.cvm` | **Implemented** |
| **Structural Identification** | `NonGaussianSVARModel` | `non_gaussian_svar` (`non_gaussian`) | `NonGaussianSVARModel` | FastICA Macro Panel (`data/examples/timeseries/macrodata.csv`) | R `svars::id.ng` | **Implemented** |
| **Structural Identification** | `SVECModel` | `svec` | `SVECModel` | King et al. (`tests/integration/var/canada.csv`) | R `vars::SVEC`, MATLAB `VAR-Toolbox 4.0` | **Verified** (R `svec_canada`, $10^{-6}$; column signs aligned) |
| **Nonlinear Dynamics** | `TVECMModel` | `tvecm` | `TVECMModel` | Cointegration Panel (`data/examples/timeseries/ghysels_ch7/`) | R `tsDyn::TVECM` | **Implemented** (ECT regressor ECT_{t-1}, threshold ECT_{t-d}; empty regime raises) |
| **Nonlinear Dynamics** | `TVARModel` | `tvar` | `TVARModel` | US Macro (`data/examples/timeseries/macrodata.csv`) | R `tsDyn::TVAR` | **Unresolved** (recorded Stata `threshold` comparison provides no evidence of agreement; empty/undersized regime raises) |
| **Nonlinear Dynamics** | `STVARModel` | `stvar` | `STVARModel` | Smooth Transition Panel (`data/examples/timeseries/macrodata.csv`) | R `sstvars::STVAR` | **Implemented** |
| **Nonlinear Dynamics** | `GIRFEngine` | `None` | `GIRFEngine` | Smooth Transition Panel (`data/examples/timeseries/macrodata.csv`) | R `sstvars::GIRF` | **Implemented** |
| **Local Projections Extensions** | `StateDependentLPModel` | `lp_state` | `StateDependentLPModel` | Simulated threshold DGP (`tests/test_models/test_lp_extensions.py`) | Ramey & Zubairy (2018), `cacoleman16/tsecon` (`lp_state`) | **Implemented** (regime weights via threshold or logistic transition; simulated-data tests only) |
| **Local Projections Extensions** | `SmoothLPModel` | `smooth_lp` | `SmoothLPModel` | Simulated DGP (`tests/test_models/test_lp_extensions.py`) | Barnichon & Brownlees (2019), `cacoleman16/tsecon` (`smooth_lp`) | **Implemented** (second-difference penalty, GCV-selected lambda) |
| **Local Projections Extensions** | `QuantileLPModel` | `quantile_lp` | `QuantileLPModel` | Simulated DGP (`tests/test_models/test_lp_extensions.py`) | `cacoleman16/tsecon` (`quantile_lp`) | **Implemented** (statsmodels `QuantReg` per horizon and quantile) |
| **Mixed-Frequency Regressions** | `UMIDASModel` | `umidas` | `UMIDASModel` | Simulated weighting-scheme DGP (`tests/test_models/test_midas.py`) | `cacoleman16/tsecon` (`midas`) | **Implemented** (unconstrained OLS on aligned HF lag blocks) |
| **Mixed-Frequency Regressions** | `MIDASModel` | `midas` | `MIDASModel` | Simulated weighting-scheme DGP (`tests/test_models/test_midas.py`) | `cacoleman16/tsecon` (`midas`) | **Implemented** (`almon`, `exp_almon`, `beta` weight functions) |
| **Reduced-Form Time Series** | `GaRModel` | `gar` (`growth_at_risk`) | `GaRModel` | Simulated DGP (`tests/test_models/test_gar.py`) | Adrian, Boyarchenko & Giannone (2019), `cacoleman16/tsecon` (`growth_at_risk`) | **Implemented** (quantile regressions, monotone rearrangement, skewed-$t$ density) |
| **Reduced-Form Time Series** | `FAVARModel` | `favar` | `FAVARModel` | Simulated panel (`tests/test_models/test_favar.py`) | Bernanke, Boivin & Eliasz (2005), `cacoleman16/tsecon` (`favar`) | **Implemented** (BBE two-step factor rotation) |
| **Reduced-Form Time Series** | `VARXModel` | `varx` | `VARXModel` | Simulated DGP (`tests/test_models/test_varx_cond.py`) | `ambropo/VAR-Toolbox` (`VARmodel.m`), R `vars::VAR(exogen=)` | **Implemented** (exogenous variables with lags; dynamic multipliers; forecasts) |
| **Structural Identification** | `MaxShareSVARModel` | `max_share_svar` (`max_share`) | `MaxShareSVARModel` | Simulated VAR (`tests/test_models/test_max_share.py`) | Barsky & Sims (2011), Uhlig (2004), `cacoleman16/tsecon` (`max_share_svar`) | **Implemented** (FEVD-share-maximizing impact rotation, optional `zero_impact`) |
| **Conditional Forecasting** | `ConditionalForecaster` | `None` | `ConditionalForecaster` | Simulated DGP (`tests/test_models/test_varx_cond.py`) | Waggoner & Zha (1999), `ambropo/VAR-Toolbox` (`VARcondfore.m`) | **Utility Wrapper** (minimum-norm structural shocks under path constraints) |

---

## 2. Applied Regression Models

### 2.1 Ordinary Least Squares (`RegressionModel`)
- **Description**: Standard linear regression estimated via OLS, supporting entity fixed-effects dummy variables and constant intercepts.
- **Specification**: $y = X \beta + u$, where $\mathbb{E}[u | X] = 0$.
- **Module Location**: `src/stats_transformer/models/regression/regression.py`
- **Pipeline Access**: `ols` (direct instantiation: `RegressionModel`)
- **Benchmark Target**: R (`stats::lm`), Stata (`regress`), MATLAB (`mldivide`)
- **Verified Discrepancy**: Relative agreement $10^{-7}$ with R, Stata and MATLAB on Longley (collinear; coefficients agree to about $10^{-12}$ between R and MATLAB).
- **Out-of-Sample Prediction**: Exposes `.predict(new_data)` accepting DataFrames or NumPy matrices, automatically appending constant terms when the fitted model includes an intercept.
- **Performance Optimization**: `.fit(data, compute_metrics=False)` allows bypassing diagnostic calculations (F-statistic, AIC/BIC, condition number) for high-frequency rolling forecasts.

### 2.2 Robust OLS (`RobustOLSModel`)
- **Description**: OLS regression with heteroskedasticity-consistent (HC0, HC1, HC2, HC3) or autocorrelation-consistent (HAC / Newey-West) standard errors.
- **Specification**: $\text{Var}(\hat\beta) = (X'X)^{-1} X' \Omega X (X'X)^{-1}$
- **Module Location**: `src/stats_transformer/models/regression/robust_ols.py`
- **Pipeline Access**: `robust_ols` (direct instantiation: `RobustOLSModel`)
- **Benchmark Target**: R (`sandwich::vcovHC`), Stata (`regress, robust`)
- **Verified Discrepancy**: HC1, HC2 and HC3 standard errors agree with R `sandwich` and Stata to $10^{-6}$ on Longley.

### 2.3 Panel Regression (`PanelRegressionModel`)
- **Description**: Static panel data regression supporting entity fixed effects, two-way fixed effects, and random effects.
- **Specification**: $y_{it} = \alpha_i + \gamma_t + x_{it}' \beta + \epsilon_{it}$
- **Module Location**: `src/stats_transformer/models/regression/panel.py`
- **Pipeline Access**: `panel_ols` (direct instantiation: `PanelRegressionModel`)
- **Benchmark Target**: R (`plm::plm`), Stata (`xtreg`)
- **Verified Discrepancy**: Fixed-effects coefficients and standard errors agree with R `plm` and Stata `xtreg, fe` to $10^{-6}$ on Grunfeld. Random effects and clustered errors are not yet covered.

### 2.4 Instrumental Variables 2SLS (`IV2SLSModel`)
- **Description**: Two-Stage Least Squares (2SLS) instrumental variables estimation for endogenous regressors.
- **Specification**: First stage: $\hat X = Z (Z'Z)^{-1} Z' X$; Second stage: $y = \hat X \beta + u$.
- **Module Location**: `src/stats_transformer/models/regression/iv.py`
- **Pipeline Access**: `iv` (aliases: `iv_2sls`, `2sls`)
- **Benchmark Target**: R (`AER::ivreg`), Stata (`ivregress 2sls`), Python (`linearmodels.iv`)
- **Verified Discrepancy**: Coefficients and classical standard errors agree with R `AER::ivreg` and Stata `ivregress 2sls` to $10^{-6}$ on Mroz (Stata divides by $N$, R by $N-k$; the test uses the matching convention).

### 2.5 Panel IV 2SLS (`PanelIV2SLSModel`)
- **Description**: Panel instrumental variables estimation combining fixed effects with two-stage least squares.
- **Specification**: $\tilde y_{it} = \tilde X_{it} \beta + \tilde u_{it}$, where regressors are projected on instruments $\tilde Z_{it}$ after within-transformation.
- **Module Location**: `src/stats_transformer/models/regression/panel_iv.py`
- **Pipeline Access**: `panel_iv` (direct instantiation: `PanelIV2SLSModel`)
- **Benchmark Target**: R (`fixest::feols`), Stata (`xtivreg`)

### 2.6 Generalized Method of Moments (`GMMModel`)
- **Description**: GMM estimation supporting one-step, two-step, iterated, and continuous updating estimator (CUE) formulations with HAC weighting matrices and Sargan-Hansen $J$-tests of overidentifying restrictions.
- **Specification**: $\mathbb{E}[g(w_t, \theta_0)] = 0$, minimizing $\hat g(\theta)' W \hat g(\theta)$.
- **Module Location**: `src/stats_transformer/models/regression/gmm.py`
- **Pipeline Access**: `gmm` (direct instantiation: `GMMModel`)
- **Benchmark Target**: R (`gmm::gmm`), Stata (`gmm`)

### 2.7 Difference-in-Differences (`DiDModel`)
- **Description**: Callaway and Sant'Anna staggered difference-in-differences estimator identifying group-time average treatment effects ($ATT(g, t)$).
- **Specification**: Identification under conditional parallel trends using not-yet-treated or never-treated comparison groups.
- **Module Location**: `src/stats_transformer/models/regression/did.py`
- **Pipeline Access**: `did` (direct instantiation: `DiDModel`)
- **Benchmark Target**: R (`did::att_gt`), Stata (`csdid`)

### 2.8 Specification Runner (`SpecificationRunner`)
- **Description**: Multi-specification grid runner executing and compiling regressions across multiple combinations of controls, fixed effects, and clustering rules.
- **Module Location**: `src/stats_transformer/models/regression/spec_runner.py`
- **Pipeline Access**: `None` (direct instantiation: `SpecificationRunner`)

---

## 3. Discrete Choice Models

### 3.1 Binary Logit (`LogitModel`)
- **Description**: Maximum likelihood binary logit classification model with robust covariance options and average marginal effects.
- **Specification**: $P(y = 1 | x) = \Lambda(x' \beta) = \frac{1}{1 + \exp(-x' \beta)}$
- **Module Location**: `src/stats_transformer/models/discrete/logit.py`
- **Pipeline Access**: `logit` (direct instantiation: `LogitModel`)
- **Benchmark Target**: R (`stats::glm`), Stata (`logit`)
- **Verified Discrepancy**: Coefficients, standard errors and log-likelihood agree with R and Stata to $10^{-5}$ on Spector.

### 3.2 Binary Probit (`ProbitModel`)
- **Description**: Maximum likelihood binary probit classification model under standard normal cumulative density.
- **Specification**: $P(y = 1 | x) = \Phi(x' \beta) = \int_{-\infty}^{x' \beta} \frac{1}{\sqrt{2\pi}} e^{-z^2/2} dz$
- **Module Location**: `src/stats_transformer/models/discrete/probit.py`
- **Pipeline Access**: `probit` (direct instantiation: `ProbitModel`)
- **Benchmark Target**: R (`stats::glm(family=binomial(link="probit"))`), Stata (`probit`)
- **Verified Discrepancy**: Coefficients and log-likelihood agree with R and Stata to $10^{-5}$; R uses expected information so its standard errors differ by up to 0.03, while Stata matches the observed-information standard errors.

---
## 4. Unsupervised Learning Models

### 4.1 Principal Component Analysis (`PCAModel`)
- **Description**: Standardized or demean-only PCA feature extraction producing factor loadings, scree variance shares, and orthogonal latent components.
- **Specification**: Spectral decomposition of correlation or covariance matrix $\Sigma_X = V \Lambda V'$.
- **Parameters**: `standardize: bool = True` (set `standardize=False` for demean-only/covariance PCA preserving relative variance scale across variables, e.g. for yield curves or macroeconomic factor models), `with_mean: bool = True` (set `with_mean=False` to skip centering: `PCAModel` then performs non-centered SVD, since sklearn `PCA` always centers).
- **Module Location**: `src/stats_transformer/models/unsupervised/unsupervised.py`
- **Pipeline Access**: `pca` (direct instantiation: `PCAModel`)
- **Benchmark Target**: R (`stats::prcomp`), Stata (`pca`)
- **Verified Discrepancy**: Variance shares and absolute loadings agree with R `prcomp` and Stata `pca` to $10^{-8}$ on Longley (component signs are arbitrary).
- **GSS Target/Path rotation**: `PCAModel(n_components=2).rotate_target_path(target_index=0, path_index=None)` (module-level helper `rotate_target_path(factors, loadings, target_index=0, path_index=None)` is usable standalone) implements the Gürkaynak–Sack–Swanson (2005) factor rotation for FOMC futures surprises. The first two principal components $F$ and loadings $\Lambda$ are rotated by the orthogonal $U=\begin{pmatrix}\cos\theta & \sin\theta\\ -\sin\theta & \cos\theta\end{pmatrix}$ with $\theta=\mathrm{atan2}(-\Lambda_{i,1}, \Lambda_{i,0})$ chosen so the rotated *path* factor has **zero loading** on the target surprise at row `target_index` (e.g. MP1), i.e. $\Lambda^*_{i,1}=0$. Following GSS, factors are pre-scaled to unit variance (which keeps $F^*$ columns uncorrelated under the rotation) and then normalised: with `path_index` set, the Target factor has unit effect on the target surprise and the Path factor unit effect on the path surprise (e.g. the 4-quarter-ahead ED/FF future); with `path_index=None` both factors are left at unit standard deviation. Scores and loadings rotate by the same orthogonal $U$ (with the matching rescalings applied consistently to both), so the fitted reconstruction $F\Lambda'$ is preserved. Returns a DataFrame with columns `target` and `path` (also written to `df_clean`); rotated loadings are exposed as `rotated_loadings_`.

### 4.2 K-Means Clustering (`KMeansModel`)
- **Description**: Standardized K-means clustering algorithm partitioning observations into $K$ disjoint clusters by minimizing within-cluster sum of squares.
- **Specification**: $\arg\min_S \sum_{i=1}^K \sum_{x \in S_i} \| x - \mu_i \|^2$
- **Module Location**: `src/stats_transformer/models/unsupervised/unsupervised.py`
- **Pipeline Access**: `kmeans` (direct instantiation: `KMeansModel`)
- **Benchmark Target**: R (`stats::kmeans`), Stata (`cluster kmeans`)



---

## 5. Reduced-Form Time Series Models

### 5.1 Vector Autoregression (`VARModel`)
- **Description**: Linear multivariate time series system estimating dynamic interactions across $K$ endogenous variables with $p$ lags.
- **Specification**: $Y_t = c + \sum_{i=1}^p A_i Y_{t-i} + u_t$, where $u_t \sim \mathcal{N}(0, \Sigma_u)$.
- **Module Location**: `src/stats_transformer/models/timeseries/reduced_form/var.py`
- **Pipeline Access**: `var` (direct instantiation: `VARModel`)
- **Benchmark Target**: R (`vars::VAR`), Stata (`var`), Python (`statsmodels`)
- **Verified Discrepancy**: Coefficients, $\hat\Sigma_u$ (both divisors) and log-likelihood agree with R `vars::VAR` and Stata `var` to $10^{-8}$ on US macro growth rates.

### 5.2 Vector Error Correction Model (`VECMModel`)
- **Description**: Cointegrated multivariate time series model capturing long-run equilibrium relationships alongside short-run adjustment dynamics.
- **Specification**: $\Delta Y_t = \Pi Y_{t-1} + \sum_{i=1}^{p-1} \Gamma_i \Delta Y_{t-i} + c + u_t$, where $\Pi = \alpha \beta'$.
- **Module Location**: `src/stats_transformer/models/timeseries/reduced_form/vecm.py`
- **Pipeline Access**: `vecm` (direct instantiation: `VECMModel`)
- **Benchmark Target**: R (`urca::ca.jo`), Stata (`vec`), MATLAB (`vecm`)
- **Verified Discrepancy**: Normalised $\beta$ and $\alpha$ agree with Stata `vec` and MATLAB `vecm` to $10^{-6}$ on three Ghysels & Marcellino Ch 7 datasets and US macro, for `deterministic="ci"` (restricted constant) and `"co"`. The UK term structure parity is also verified at rank 3 against R (`coint_rank=3`, R fixes the top three rows of $\beta$ to the identity, same as statsmodels).
- **Cointegration Rank**: `model.coint_rank` (constructor arg `coint_rank`), default 1. Passed to the underlying statsmodels `VECM` fit.

### 5.3 Restricted VAR (`RestrictedVAR`)
- **Description**: VAR enforced with structural zero restrictions on lag coefficients at the equation level.
- **Specification**: Mask matrix $M \in \{0, 1\}^{K \times (K \cdot p + 1)}$ constraining specific coefficients to zero.
- **Module Location**: `src/stats_transformer/models/timeseries/reduced_form/restrictions.py`
- **Pipeline Access**: Direct instantiation via `RestrictedVAR`
- **Benchmark Target**: R (`vars::restrict`), Stata (`var, constraint`)

### 5.4 Univariate ARIMA (`ARIMAModel`)
- **Description**: Autoregressive Integrated Moving Average model for single-series time-series forecasting.
- **Specification**: $\Phi(L)(1-L)^d y_t = c + \Theta(L) \epsilon_t$
- **Module Location**: `src/stats_transformer/models/timeseries/arima.py`
- **Pipeline Access**: `arima` (direct instantiation: `ARIMAModel`)
- **Benchmark Target**: R (`forecast::auto.arima`), Stata (`arima`)
- **Verified Discrepancy**: Log-likelihood agrees with R `arima` and Stata `arima` to $10^{-7}$ for ARIMA(1,0,1) on US macro growth rates; MATLAB `estimate` uses a conditional likelihood and is not comparable.

### 5.5 Analytical Conjugate Bayesian VAR (`BVARModel`)
- **Description**: Conjugate Normal-Inverse-Wishart prior BVAR with Minnesota prior moments, estimated analytically in closed form without MCMC dependencies.
- **Specification**: $B | \Sigma \sim \mathcal{MN}(\bar B, \Sigma \otimes \bar V)$, $\Sigma \sim \mathcal{IW}(\bar S, \bar\nu)$. Because equation $i$'s coefficient prior covariance is $\sigma_i^2 \bar V$ (Kadiyala & Karlsson 1997), the Minnesota scaling $\sigma_i^2/\sigma_j^2$ lives entirely in $\bar V$: the diagonal entry for $y_j$ at lag $l$ is blended own/cross tightness ($\lambda_1/l^{\lambda_3}$, cross part times $\lambda_2^2$) divided by $\hat\sigma_j^2$.
- **Module Location**: `src/stats_transformer/models/timeseries/reduced_form/bvar.py`
- **Pipeline Access**: `bvar` (direct instantiation: `BVARModel`)
- **Benchmark Target**: R (`BVAR::bvar`)

### 5.6 Dynamic Factor Model (`DynamicFactorModel`)
- **Description**: High-dimensional dynamic factor extraction estimated via Expectation-Maximization (EM) algorithm and Kalman filter/smoother.
- **Specification**: $X_t = \Lambda F_t + e_t$, $F_t = A F_{t-1} + u_t$.
- **Module Location**: `src/stats_transformer/models/timeseries/reduced_form/dynamic_factor.py`
- **Pipeline Access**: `dynamic_factor` (direct instantiation: `DynamicFactorModel`)
- **Benchmark Target**: R (`MARSS`), Stata (`dfactor`)

### 5.7 Local Projections (`LocalProjectionsModel`)
- **Description**: Jordà (2005) multi-horizon direct regression estimating impulse response functions robust to misspecification of lag dynamics.
- **Specification**: $y_{t+h} = \alpha_h + \beta_h x_t + \sum_{i=1}^p \gamma_{h,i} W_{t-i} + \epsilon_{t+h}$ for $h = 0, 1, \dots, H$, with optional cumulative transforms $y_{t+h} - y_{t-1}$.
- **Module Location**: `src/stats_transformer/models/timeseries/reduced_form/local_projections.py`
- **Pipeline Access**: `local_projections` (direct instantiation: `LocalProjectionsModel`)
- **Benchmark Target**: R (`lpirfs::lp_lin`), Stata (`jorda`)
- **Verified Discrepancy**: Per-horizon coefficient and HC3 standard error agree with Stata `regress F(h).y x controls, vce(hc3)` to $10^{-6}$ on the Jordà & Taylor Example 5 sample.
- **Enhancements**:
  - `cumulative`: Boolean or string (`True`, `"cumulative"`, or `"baseline"` for $y_{t+h} - y_{t-1}$; `"diff"` or `"change"` for $y_{t+h} - y_t$) enabling cumulative IRF estimation (e.g. cumulative price/output responses to monetary shocks as in Nakamura & Steinsson 2018b). Unknown string values raise `ValueError`.
  - `lags`: Integer $P \ge 0$ injecting lag blocks of target, shock, and control variables ($t-1, \dots, t-P$) into each horizon regression.
  - `cov_type`: Covariance estimator selection, supporting `"HAC"` (Newey-West autocorrelation-consistent standard errors with bandwidth defaulting to $h+1$ per horizon; a user-supplied `maxlags` in `cov_kwds` applies to every horizon), `"HC0"`, `"HC1"`, `"HC2"`, `"HC3"`, or `"standard"` (classical OLS standard errors).

### 5.8 Local Projections IV (`LocalProjectionsIVModel`)
- **Description**: Instrumented local projections (Stock & Watson 2018) using external narrative or high-frequency surprises as instruments for policy treatments.
- **Specification**: 2SLS estimation at each horizon $h$ with treatment $x_t$ instrumented by $z_t$.
- **Module Location**: `src/stats_transformer/models/timeseries/reduced_form/local_projections_iv.py`
- **Pipeline Access**: `lp_iv` (direct instantiation: `LocalProjectionsIVModel`)
- **Benchmark Target**: R (`lpirfs::lp_lin_iv`), Stata (`lproj`)
- **Verified Discrepancy**: Per-horizon coefficient and standard error agree with Stata `ivregress 2sls F(h).y controls (x = z)` to $10^{-6}$ on the Jordà & Taylor Example 6 sample, with the same level-lead caveat as `LocalProjectionsModel`.
- **Enhancements**:
  - `cumulative`: Boolean enabling cumulative IRF estimation with dependent variable $y_{t+h} - y_{t-1}$ (pre-shock baseline), e.g. cumulative price/output responses instrumented by narrative or high-frequency shocks.
  - `multiplier`: Boolean enabling the Ramey & Zubairy (2018) integral multiplier $\sum_{j=0}^h y_{t+j} = \beta_h \left(\sum_{j=0}^h x_{t+j}\right) + \Gamma_h W_t$, with the cumulative treatment $\sum_{j=0}^h x_{t+j}$ instrumented by $z_t$. Mutually exclusive with `cumulative` (raises `ValueError`).
  - `lags`: Integer $P \ge 0$ injecting lag blocks ($t-1, \dots, t-P$) of target, treatment, instrument, and controls into each horizon regression.
  - `cov_type`: Covariance estimator: `"nonrobust"` (classical; default — kept because the Stata `ivregress 2sls, small` parity test pins unadjusted standard errors), `"HC1"` (heteroskedasticity-robust), or `"HAC"` (Newey-West Bartlett kernel with bandwidth $h+1$ per horizon). `"HC3"` raises `ValueError` (no HC3 estimator for 2SLS in linearmodels; use HC1 or HAC).

### 5.9 Pandemic BVAR (`PandemicBVARModel`)
- **Description**: Bayesian Vector Autoregression incorporating the Cascaldi-Garcia (2022) pandemic prior to downweight extreme volatility during pandemic or crisis quarters without distorting autoregressive lag shrinkage.
- **Specification**: Weighted conjugate Normal-Inverse-Wishart estimator with observation rescaling $w_t = 1 / \sqrt{s_t}$ during specified pandemic regimes.
- **Module Location**: `src/stats_transformer/models/timeseries/reduced_form/pandemic_bvar.py`
- **Pipeline Access**: `pandemic_bvar` (direct instantiation: `PandemicBVARModel`)
- **Benchmark Target**: Cascaldi-Garcia (2022), Bank of England (Brignone & Piffer 2025)

---

### 5.10 Factor-Augmented VAR (`FAVARModel`)
- **Description**: VAR in the observed macroeconomic variables augmented with latent factors extracted by PCA from a large panel, following Bernanke, Boivin & Eliasz (2005).
- **Specification**: $X_t = \Lambda F_t + e_t$ (PCA on standardized data); when `slow_variables` is given, the BBE two-step rotation regresses the panel common component on slow-variable factors and the observed variables $Y_t$ and removes the $Y_t$ component, so the rotated factors are purged of the observables' direct influence (without `slow_variables` the principal components are used unpurged); the state vector $Z_t = [F_t', Y_t']'$ places the observed variables last, so the recursive (Cholesky) orthogonalized IRFs leave the latent factors unresponsive to observable-variable shocks on impact.
- **Module Location**: `src/stats_transformer/models/timeseries/reduced_form/favar.py`
- **Pipeline Access**: `favar` (direct instantiation: `FAVARModel`); parameters `observed_variables`, `panel_variables`, `slow_variables`, `n_factors` (default 3), `maxlags` (default 2)
- **Benchmark Target**: Bernanke, Boivin & Eliasz (2005), `cacoleman16/tsecon` (`favar`)
- **Behaviour**: `irf(steps=12)` and `fevd(steps=12)` map the state-VAR Cholesky IRFs back to **panel variable** responses through the factor-loading matrix (responses in the original panel scale); the slow variables must be part of the panel, more factors than panel variables raise `ValueError`, and the IRF/loading mapping is verified in `tests/test_models/test_favar.py` (simulated panel; FEVD rows sum to one).

### 5.11 VARX and Conditional Forecasting (`VARXModel`, `ConditionalForecaster`)
- **Description**: `VARXModel` is a VAR in `target_variables` augmented with exogenous variables; `ConditionalForecaster` (same module, not a `ModelBase` subclass) generates conditional forecasts under path constraints.
- **Specification**: $Y_t = c + \sum_{i=1}^{p} A_i Y_{t-i} + \sum_{j=0}^{q} B_j X_{t-j} + u_t$, with `exog_lags` q (default 0) and `maxlags` p (default 2).
- **Module Location**: `src/stats_transformer/models/timeseries/reduced_form/varx.py`
- **Pipeline Access**: `varx` (direct instantiation: `VARXModel`; `conditional` forecasts via `ConditionalForecaster`)
- **Benchmark Target**: `ambropo/VAR-Toolbox` (`VARmodel.m`), R `vars::VAR(exogen=)`, Waggoner & Zha (1999), `ambropo/VAR-Toolbox` (`VARcondfore.m`)
- **Behaviour**: `dynamic_multipliers(steps=12)` computes the impulse-response path of the endogenous variables to the exogenous variables; `forecast(steps, exog_future=None)` defaults to holding exogenous variables at their last value. `ConditionalForecaster(model, active_shocks=None).run(constraints, horizon=None)` accepts constraints as a `dict {variable: {step: value}}` (1-based steps) or a DataFrame (rows = variables, columns = steps) and returns `(forecast_df, shocks_df)`, inverting the constraints to minimum-norm structural shocks in the whitened (unit-variance) metric, optionally restricted to the `active_shocks` variables. Unknown variables, out-of-range indices, negative steps and empty constraints raise `ValueError`. Tests recover a known VARX DGP and check the forecaster's single-step and multi-step solutions (`tests/test_models/test_varx_cond.py`, simulated data).

### 5.12 Mixed-Frequency Regressions (`UMIDASModel`, `MIDASModel`)
- **Description**: `UMIDASModel` is unconstrained MIDAS: OLS on an automatically aligned high-frequency lag matrix; `MIDASModel` extends it with algebraically constrained weight functions over the high-frequency lags.
- **Specification**: $y_t = \alpha + \beta(L) x_t^{HF} + \sum_{j=1}^{r} \phi_j y_{t-j} + u_t$; the MIDAS lag polynomial $\beta(L)$ is parameterized by `"almon"` (Almon polynomial, `poly_degree`, estimated by OLS on the basis), `"exp_almon"` (two-parameter exponential Almon) or `"beta"` (weights proportional to $u^a (1-u)^b$ with $u = k/(K+1)$ for lag order $k$, where $a, b$ are the two `theta` shape parameters). For `"exp_almon"` and `"beta"` the model is $y_t = \alpha + \gamma \sum_k w_k(\theta) x_{t-k/m}^{HF} + u_t$: `const` and `slope` $\gamma$ are concentrated out by least squares for each $\theta$ and $\theta$ is fitted by nonlinear least squares from several deterministic starting points, so positive and negative total effects $\gamma$ are identified without user-supplied starting values. The lag coefficients reported in `model.params` are $\gamma \cdot w(\theta)$; the normalized weights are `model.weights` (also exposed as `model.normalized_weights`) and the total effect as `model.slope` with `model.slope_se`. Standard errors come from the delta method on the full (const, slope, theta) parameter vector, so `weight_se` includes slope uncertainty. When $\gamma \approx 0$ the shape parameters are weakly identified but estimation does not crash. `y_lags` is U-MIDAS only: `MIDASModel` raises `ValueError` when autoregressive lags are requested.
- **Module Location**: `src/stats_transformer/models/timeseries/reduced_form/midas.py`
- **Pipeline Access**: `umidas`, `midas` (direct instantiation: `UMIDASModel`, `MIDASModel`); parameters `hf_lags`, `freq_ratio`, `y_lags`, ridge `alpha` (U-MIDAS), `weight_function`, `poly_degree` (MIDAS)
- **Benchmark Target**: `cacoleman16/tsecon` (`midas`)
- **Behaviour**: both expose `predict(new_data)`; the `hf_lags`/`freq_ratio` mode expects exactly one high-frequency series. `weight_function` values other than `almon`/`exp_almon`/`beta` and prediction before fitting raise `ValueError`. Tests recover simulated weighting schemes from the data-generating process and check hold-out prediction (`tests/test_models/test_midas.py`, simulated data).

---

## 6. Structural Identification (SVAR & SVEC)

### 6.1 Short-Run SVAR (`SVARModel`)
- **Description**: Structural VAR identification enforcing linear recursive (Cholesky) or exact/over-identifying $AB$-model matrix restrictions.
- **Specification**: $A u_t = B \epsilon_t$, with $\epsilon_t \sim (0, I_K)$ and $A \Sigma_u A' = B B'$.
- **Module Location**: `src/stats_transformer/models/timeseries/identification/svar.py`
- **Pipeline Access**: `svar` (direct instantiation: `SVARModel`)
- **Benchmark Target**: R (`vars::SVAR`), Stata (`svar`), MATLAB (`VAR-Toolbox 4.0`)
- **Verified Discrepancy**: A-model matrix agrees with R `vars::SVAR` to $10^{-4}$ after sign and scale normalisation (R uses divisor $T-k$, Stata `svar` divisor $T$). The Keating non-recursive case did not converge in Stata or R and is MATLAB-only.

### 6.2 Blanchard-Quah Long-Run SVAR (`BlanchardQuahModel`)
- **Description**: Identification imposing cumulative long-run neutrality restrictions on structural shocks ($C(1) = (I - \sum A_i)^{-1} B$ is triangular).
- **Specification**: Supply and demand shock identification following Blanchard and Quah (1989).
- **Module Location**: `src/stats_transformer/models/timeseries/identification/blanchard_quah.py`
- **Pipeline Access**: `blanchard_quah` (direct instantiation: `BlanchardQuahModel`)
- **Benchmark Target**: MATLAB (`VAR-Toolbox 4.0`), R (`vars::BQ`)
- **Verified Discrepancy**: Impact matrix agrees with MATLAB VAR-Toolbox 4.0 and R `vars::BQ` to $10^{-8}$ (VAR(8) with constant, 159 observations). Stata `svar` differs by the factor $\sqrt{134/151}$ because it uses the ML covariance.

### 6.3 Proxy SVAR / SVAR-IV (`ProxySVARModel`)
- **Description**: Structural shock identification using external instruments correlated with target shock but orthogonal to other structural shocks.
- **Specification**: Two-stage regression of reduced-form residuals on instrument $z_t$ identifying impact vector $b_1$.
- **Module Location**: `src/stats_transformer/models/timeseries/identification/proxy_svar.py`
- **Pipeline Access**: `proxy_svar` (direct instantiation: `ProxySVARModel`)
- **Benchmark Target**: R (`svars`), MATLAB (`VAR-Toolbox 4.0`)
- **Verified Discrepancy**: Impact column matches MATLAB VAR-Toolbox `gk2015_iv` to $2 \times 10^{-8}$ (shock scaling by $\sqrt{\Sigma_{11}}$ and instrument-missing rows dropped before VAR estimation).

### 6.4 Sign, Zero, & Narrative Restrictions (`SignZeroSVARModel`)
- **Description**: Non-Bayesian set identification imposing directional inequality signs, exact zero impact constraints, and historical narrative restrictions (Antolín-Díaz & Rubio-Ramírez 2018).
- **Algorithm**: QR decomposition of random orthonormal rotation matrices $Q$ with acceptance rejection loop. Zero restrictions are imposed by construction (Arias, Rubio-Ramírez & Waggoner 2018, Algorithm 2): the restricted shocks are ordered first and each column of $Q$ is drawn from the null space of the stacked zero-restriction matrix $Z_j F(\theta)$, so the zero-restricted responses are exactly zero; sign and narrative restrictions are then checked as usual. Without zero restrictions the draws are unchanged (Haar rotations for a fixed seed). Tested deterministically (`tests/test_models/test_structural_restrictions.py`); the acceptance-rate test with a zero restriction fails on `origin/main`, where zeros were accept/reject with a 1e-10 tolerance.
- **Module Location**: `src/stats_transformer/models/timeseries/identification/sign_zero.py`
- **Pipeline Access**: `sign_restrictions` (alias: `sign_zero`)
- **Benchmark Target**: MATLAB (`VAR-Toolbox 4.0`), R (`BMR`)

### 6.5 Changes in Volatility SVAR (`VolatilitySVARModel`)
- **Description**: Heteroskedastic identification across discrete variance regimes (Rigobon 2003).
- **Specification**: $\Sigma_u^{(1)} = B B'$ and $\Sigma_u^{(2)} = B \Lambda B'$, where $\Lambda$ is a diagonal eigenvalue matrix.
- **Module Location**: `src/stats_transformer/models/timeseries/identification/volatility.py`
- **Pipeline Access**: `volatility_svar` (direct instantiation: `VolatilitySVARModel`)
- **Benchmark Target**: R (`svars::id.cv`)
- **Unresolved**: Sorted regime variance ratios differ from R `svars::id.cv` by up to 0.161; the comparison provides no evidence of numerical agreement.

### 6.6 Distance Covariance & ICA SVAR (`IndependenceSVARModel`)
- **Description**: Data-driven structural identification by maximizing statistical independence across shock components via FastICA or distance covariance minimization.
- **Module Location**: `src/stats_transformer/models/timeseries/identification/independence.py`
- **Pipeline Access**: `independence_svar` (direct instantiation: `IndependenceSVARModel`)
- **Benchmark Target**: R (`svars::id.dc`)

### 6.7 Cramér-von Mises Distance SVAR (`CVMSVARModel`)
- **Description**: Data-driven structural identification minimizing Cramér-von Mises distance of joint empirical copulas.
- **Module Location**: `src/stats_transformer/models/timeseries/identification/cvm.py`
- **Pipeline Access**: `cvm_svar` (alias: `cvm`)
- **Benchmark Target**: R (`svars::id.cvm`)

### 6.8 Non-Gaussian Maximum Likelihood SVAR (`NonGaussianSVARModel`)
- **Description**: Structural identification assuming non-Gaussian (Student-$t$) shock distributions estimated via numerical maximum likelihood.
- **Module Location**: `src/stats_transformer/models/timeseries/identification/non_gaussian.py`
- **Pipeline Access**: `non_gaussian_svar` (alias: `non_gaussian`)
- **Benchmark Target**: R (`svars::id.ng`)

### 6.9 Structural VECM (`SVECModel`)
- **Description**: Combining long-run cointegrating vectors with structural short-run and permanent/transitory shock decompositions (King et al. 1991).
- **Module Location**: `src/stats_transformer/models/timeseries/structural/svec.py`
- **Pipeline Access**: `svec` (direct instantiation: `SVECModel`)
- **Benchmark Target**: R (`vars::SVEC`), MATLAB (`VAR-Toolbox 4.0`)
- **Verified Discrepancy**: Restricted $B$ and $LR = \Xi B$ agree with R `vars::SVEC` (Canada example, `svec_canada`) to $10^{-6}$ (observed $4 \times 10^{-10}$) with only column signs aligned (the estimated scale is identified because the ML optimum pins $B B^T$ to $\hat\Sigma_u$). For a just-identified restriction set the ML system {restrictions, $B B^T = \hat\Sigma_u$} is solved directly; otherwise the concentrated likelihood is maximised in the free directions from several deterministic starts, and the max restriction violation is exposed as `SVEC.max_restriction_violation`.

### 6.10 Bayesian Sign & Zero Restrictions SVAR (`BayesianSignZeroSVARModel`)
- **Description**: Bayesian Structural VAR identification combining Minnesota prior parameter draws with simultaneous sign, zero, and narrative restrictions via Haar/QR rotation sampling and Chan et al. (2025) column-permutation efficiency acceleration.
- **Specification**: $Y_t = c + \sum_{i=1}^p A_i Y_{t-i} + u_t$ with $u_t = P Q \epsilon_t$, where $P = \text{chol}(\Sigma^{(d)})$ and $Q$ is an orthonormal rotation matrix drawn conditionally across posterior draws.
- **Zero restrictions**: imposed by construction (Arias, Rubio-Ramírez & Waggoner 2018, Algorithm 2), one rotation per posterior draw; the ARW importance weights are NOT applied, so these draws are from the ARW proposal distribution, not the exact sign-and-zero-restriction posterior. Tested deterministically (`tests/test_models/test_bayesian_sign_zero.py`); the test with a zero restriction fails on `origin/main`.
- **Module Location**: `src/stats_transformer/models/timeseries/identification/bayesian_sign_zero.py`
- **Pipeline Access**: `bsvar_sign_zero` (alias: `bayesian_sign_zero`)
- **Benchmark Target**: Bank of England (Brignone & Piffer 2025), Arias et al. (2018), Chan et al. (2025)

### 6.11 Max-Share SVAR (`MaxShareSVARModel`)
- **Description**: Structural identification choosing the impact rotation column $q$ that maximizes the target variable's forecast-error variance share over a horizon window (Uhlig 2004; Barsky & Sims 2011 news-shock identification).
- **Specification**: $V = \sum_{h=\min_h}^{\max_h} v_h v_h'$ with $v_h = P' \Phi_h' e_i$ the Cholesky-shock response of the target variable at horizon $h$ (`min_horizon`–`max_horizon` window), $\max_q q' V q$ subject to $q' q = 1$; `zero_impact=True` instead maximizes $q' V q$ on the orthogonal complement of the contemporaneous response $P' e_i$, so the shock has no impact on the target variable at horizon 0.
- **Module Location**: `src/stats_transformer/models/timeseries/identification/max_share.py`
- **Pipeline Access**: `max_share_svar` (alias: `max_share`; direct instantiation: `MaxShareSVARModel`); parameters `target_variables`, `target_variable`/`target_index`, `maxlags` (default 1), `min_horizon` (0), `max_horizon` (40), `zero_impact`
- **Benchmark Target**: Barsky & Sims (2011), Uhlig (2004), `cacoleman16/tsecon` (`max_share_svar`)
- **Behaviour**: `max_share` in [0, 1], `impact_matrix` and `Q` exposed; the sign convention is that the shock raises the target variable at `max_horizon`; `irf(steps=20)` and `fevd(steps=20)`; the tests assert $Q Q' = I$ and $B B' = \hat\Sigma_u$ and the zero-impact property (`tests/test_models/test_max_share.py`, simulated VAR).

---

## 7. Non-Linear Models

The three local-projection extensions in §7.5–§7.7 are `LocalProjectionsModel` subclasses through `_LPExtensionBase`: `StateDependentLPModel` and `QuantileLPModel` run one regression per horizon, while `SmoothLPModel` estimates all horizons jointly as a single penalized system. None is a state-space regime-switching model; `GaRModel` is a conditional quantile/density model.

### 7.1 Threshold Vector Autoregression (`TVARModel`)
- **Description**: Two-regime threshold VAR where dynamic coefficients switch based on whether a transition variable $y_{t-d}$ exceeds threshold $\gamma$.
- **Specification**: $Y_t = (A_0^{(1)} + \sum A_i^{(1)} Y_{t-i}) \mathbb{I}(s_{t-d} \le \gamma) + (A_0^{(2)} + \sum A_i^{(2)} Y_{t-i}) \mathbb{I}(s_{t-d} > \gamma) + u_t$.
- **Module Location**: `src/stats_transformer/models/timeseries/nonlinear/tvar.py`
- **Pipeline Access**: `tvar` (direct instantiation: `TVARModel`)
- **Benchmark Target**: R (`tsDyn::TVAR`), Stata (`threshold`)
- **Verified Discrepancy**: None recorded. Stata `threshold` is a single-equation threshold regression and does not check a TVAR; R `tsDyn::TVAR` driver is planned.
- **Behaviour**: a user-supplied gamma that leaves either regime empty or below the minimum (`max(num_regressors + 2, floor(trim * T_eff))` observations) raises `ValueError`; previously both regimes were silently estimated on the full sample. Tested in `tests/test_models/test_nonlinear_models.py`.

### 7.2 Threshold VECM (`TVECMModel`)
- **Description**: Threshold cointegrated vector error correction model switching regimes based on error correction deviation magnitude.
- **Alignment**: ECT regressor is ECT_{t-1} regardless of the threshold delay; the threshold variable is ECT_{t-d} (Hansen & Seo 2002; tsDyn::TVECM). A user-supplied gamma that leaves either regime empty or below the minimum raises `ValueError` (previously a silent full-sample fallback). Tested in `tests/test_models/test_nonlinear_models.py`.
- **Module Location**: `src/stats_transformer/models/timeseries/nonlinear/tvecm.py`
- **Pipeline Access**: `tvecm` (direct instantiation: `TVECMModel`)
- **Benchmark Target**: R (`tsDyn::TVECM`)

### 7.3 Smooth Transition VAR (`STVARModel`)
- **Description**: Continuous regime-switching model with logistic or exponential smooth transition weights.
- **Specification**: $Y_t = (1 - G(s_t; \gamma, c)) F_1(Y) + G(s_t; \gamma, c) F_2(Y) + u_t$.
- **Module Location**: `src/stats_transformer/models/timeseries/nonlinear/stvar.py`
- **Pipeline Access**: `stvar` (direct instantiation: `STVARModel`)
- **Benchmark Target**: R (`sstvars::STVAR`)

### 7.4 Generalized Impulse Response Functions (`GIRFEngine`)
- **Description**: History-dependent and shock-sign-dependent impulse response simulation engine for nonlinear multivariate models (Koop, Pesaran, & Potter 1996).
- **Module Location**: `src/stats_transformer/models/timeseries/nonlinear/girf.py`
- **Pipeline Access**: Direct utility instantiation via `GIRFEngine`
- **Benchmark Target**: R (`sstvars::GIRF`)

### 7.5 State-Dependent Local Projections (`StateDependentLPModel`)
- **Description**: Local projections with every regressor interacted with regime weights from a transition variable: regimes are estimated jointly and regime IRFs reported separately (Ramey & Zubairy 2018).
- **Specification**: $Y_{t+h} = F(z_t) X_t' \beta_h^{(1)} + (1 - F(z_t)) X_t' \beta_h^{(2)} + \epsilon_{t+h}$; `transition="threshold"` (default, step weight $\mathbb{I}(z_t > \text{threshold})$) or `transition="logistic"` ($1/(1+e^{-\gamma(z_t - c)})$ with `gamma`, `center`).
- **Module Location**: `src/stats_transformer/models/timeseries/reduced_form/lp_extensions.py`
- **Pipeline Access**: `lp_state` (direct instantiation: `StateDependentLPModel`); parameters `transition_variable` (defaults to the shock variable), `transition`, `threshold`, `gamma`, `center`. From YAML the builder passes only `target`, `shock_variable`, controls (`independent_variables`), `horizon` and `date_column`, plus `transition_variable` from the model config; every other option above is direct-instantiation only.
- **Benchmark Target**: Ramey & Zubairy (2018), `cacoleman16/tsecon` (`lp_state`)
- **Behaviour**: regime-1/regime-2 rows in `irf_regime1_df`/`irf_regime2_df` and a stacked `irf_df` with a `regime` column; a transition variable leaving a regime empty raises `ValueError`; supports `cumulative` and `lags` (lags of the shock and controls, not the target), with the per-horizon OLS cov-type handling including HAC bandwidth $h+1$. Tests recover a threshold DGP's two known regime coefficients and check the logistic/HAC path (`tests/test_models/test_lp_extensions.py`, simulated data).

### 7.6 Smooth Local Projections (`SmoothLPModel`)
- **Description**: Penalized local projections estimating the impulse-response path across all horizons simultaneously with a second-difference roughness penalty (Barnichon & Brownlees 2019).
- **Specification**: $\min_\theta \| y - Z \theta \|^2 + \lambda \theta' (I \otimes B' D' D B) \theta$, horizon-specific intercepts unpenalized; `penalty_lambda=None` (default) selects $\lambda$ by generalized cross-validation over `np.logspace(-3, 5, 33)` (`selected_lambda`).
- **Module Location**: `src/stats_transformer/models/timeseries/reduced_form/lp_extensions.py`
- **Pipeline Access**: `smooth_lp` (direct instantiation: `SmoothLPModel`); parameters `n_basis` (default 4, capped at `horizon + 1`), `penalty_lambda`. From YAML the builder passes only `target`, `shock_variable`, controls (`independent_variables`), `horizon` and `date_column`; `n_basis` and `penalty_lambda` are direct-instantiation only.
- **Benchmark Target**: Barnichon & Brownlees (2019), `cacoleman16/tsecon` (`smooth_lp`)
- **Behaviour**: `irf_df` (shock coefficient, standard error, 95% CI as $\pm 1.96$ standard errors) and `irf_paths` (all smooth regressors); standard errors are homoskedastic (penalized least squares with a common variance); supports `cumulative` and `lags` (lags of the shock and controls, not the target). Tests check an explicit-penalty fit and GCV selection (`tests/test_models/test_lp_extensions.py`, simulated data).

### 7.7 Quantile Local Projections (`QuantileLPModel`)
- **Description**: Horizon-dependent conditional quantile impulse responses estimated by quantile regression at each horizon and quantile.
- **Specification**: $Q_\tau(Y_{t+h} | X_t, W_t) = \alpha_h(\tau) + \beta_h(\tau) X_t + \Gamma_h(\tau) W_t$, via statsmodels `QuantReg` (`max_iter=5000`).
- **Module Location**: `src/stats_transformer/models/timeseries/reduced_form/lp_extensions.py`
- **Pipeline Access**: `quantile_lp` (direct instantiation: `QuantileLPModel`); parameters `quantiles` (default `(0.1, 0.5, 0.9)`). From YAML the builder passes only `target`, `shock_variable`, controls (`independent_variables`), `horizon` and `date_column`; `quantiles` is direct-instantiation only.
- **Benchmark Target**: `cacoleman16/tsecon` (`quantile_lp`)
- **Behaviour**: per-quantile tables in `irf_by_quantile` and a stacked `irf_df`; quantiles outside (0, 1) raise `ValueError`; the median quantile regression tracks the OLS estimate in the test DGP (`tests/test_models/test_lp_extensions.py`, simulated data).

### 7.8 Growth-at-Risk (`GaRModel`)
- **Description**: Conditional quantile and downside-risk model: quantile regressions of $y_{t+h}$ on the predictors, monotone rearrangement of crossed quantile predictions, a skewed-$t$ density fit over the quantile predictions, and tail-risk quantities (Adrian, Boyarchenko & Giannone 2019).
- **Specification**: $Q_\tau(y_{t+h}) = \alpha(\tau) + X_t' \beta(\tau)$ for `quantiles` (default `(0.05, 0.25, 0.50, 0.75, 0.95)`), `horizon` (default 1); a skewed-$t$ distribution is fitted **per observation** by nonlinear least squares (`scipy.optimize.least_squares` on the skewed-$t$ quantile function against the rearranged fitted quantile predictions), exposing `skewed_t_location`, `skewed_t_scale`, `skewed_t_skewness` and `skewed_t_df` in the model metrics.
- **Module Location**: `src/stats_transformer/models/timeseries/reduced_form/gar.py`
- **Pipeline Access**: `gar` (alias: `growth_at_risk`; direct instantiation: `GaRModel`). From YAML, `target_variable`/`independent_variables`, `quantiles` and `horizon` are read from the model config, but `date_column` is not configurable and defaults to `None`, so rows must already be in time order when run through the pipeline.
- **Benchmark Target**: Adrian, Boyarchenko & Giannone (2019), `cacoleman16/tsecon` (`growth_at_risk`)
- **Behaviour**: `predict_quantiles(new_data=None)` returns ordered `q05`–`q95` columns; `compute_gar(alpha=0.05)` and `compute_expected_shortfall(alpha=0.05)` evaluate the fitted rows' skewed-$t$ tail quantile and the mean below it (in-sample: they operate on the fitted-data rows, not new data); fewer than `max(10, 2 * columns)` observations raises `ValueError`. Tests check quantile column order, rearrangement, new-data prediction and that ES lies below GaR (`tests/test_models/test_gar.py`, simulated data).

---

## 8. Time-Series Diagnostics & Utilities

| Class / Function | Module Location | Responsibility |
| --- | --- | --- |
| `GrangerCausalityTester` | `src/stats_transformer/models/timeseries/granger.py` | Bivariate and system Granger causality Wald F-tests |
| `ResidualDiagnostics` | `src/stats_transformer/models/timeseries/diagnostics/residuals.py` | Portmanteau Q-test, Jarque-Bera multivariate normality, ARCH-LM |
| `StabilityDiagnostics` | `src/stats_transformer/models/timeseries/diagnostics/stability.py` | Companion matrix eigenvalue modulus calculations and unit circle plots |
| `StationarityDiagnostics` | `src/stats_transformer/models/timeseries/diagnostics/stationarity.py` | Augmented Dickey-Fuller (ADF) and KPSS unit root testing |
| `VARLagSelector` | `src/stats_transformer/models/timeseries/reduced_form/lag_selection.py` | Information criteria evaluation across lag orders ($AIC, HQ, SC/BIC, FPE$) |
| `VARForecaster` | `src/stats_transformer/models/timeseries/reduced_form/forecasting.py` | Iterative and direct multi-step point forecasting with analytical confidence intervals |
| `ForecastEvaluator` | `src/stats_transformer/models/timeseries/utilities.py` | Out-of-sample RMSE, MAE, and directional forecast evaluation |
| `ForecastPanel`, `pinball`, `crps`, `mae`, `rmse`, `coverage`, `ace`, `pips` | `src/stats_transformer/models/timeseries/analysis/forecast_evaluation.py` | Score pre-computed point and quantile forecast panels without refitting; CRPS is twice the mean pinball loss over the evaluated levels |
| `diebold_mariano`, `clark_west`, `giacomini_white`, `model_confidence_set` | `src/stats_transformer/models/timeseries/analysis/forecast_evaluation.py` | Equal-accuracy tests (HAC lag `h-1`), nested-model adjustment, conditional predictive ability, and the Hansen--Lunde--Nason MCS with a seeded block bootstrap |
| `score_panels` | `src/stats_transformer/models/timeseries/analysis/forecast_evaluation.py` | Tidy `(method, metric, level, value)` frame from a dict of `ForecastPanel`s |
| `TimeSeriesDecompositions` | `src/stats_transformer/models/timeseries/decompositions.py` | Historical shock decomposition and forecast error variance decomposition |
