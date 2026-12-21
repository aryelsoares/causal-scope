import numpy as np
import pandas as pd

from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import acf, pacf, adfuller, kpss, grangercausalitytests
from scipy.stats import norm, kruskal, friedmanchisquare
from sklearn.ensemble import RandomForestRegressor

import tigramite.data_processing as pp
from tigramite.pcmci import PCMCI
from tigramite.independence_tests.parcorr import ParCorr

from dowhy import CausalModel
from econml.dml import LinearDML, CausalForestDML, SparseLinearDML

# Descriptive Statistics
class Descriptive_Statistics:
    def __init__(self, time: pd.Series, variables: pd.DataFrame, periods: dict[str, int]):
        self.time = time
        self.variables = variables
        self.periods = periods

    # Description
    def describe(self) -> pd.DataFrame:
        info = self.variables.describe().T
        return info.drop(columns=["count"])

    # Decomposition
    def decomposition(self, model: str = "additive"):
        if model not in ["additive", "multiplicative"]:
            raise ValueError("Invalid decomposition model.")

        results = {}

        for col_name, col_data in self.variables.items():
            # Convert data to numeric
            series = pd.to_numeric(col_data, errors="coerce")

            # Build time series
            series.index = self.time

            # Get dominant period
            period = self.periods.get(str(col_name))

            if period is None:
                raise ValueError(
                    f"Period for variable '{col_name}' was not estimated."
                )

            if len(series) < 2 * period:
                raise ValueError(
                    f"Variable '{col_name}' requires at least "
                    f"{2 * period} observations."
                )

            # Seasonal decomposition
            decomposition = seasonal_decompose(
                series,
                model=model,
                period=period,
                extrapolate_trend=period
            )

            results[col_name] = {
                "observed": series,
                "trend": decomposition.trend,
                "seasonality": decomposition.seasonal,
                "residuals": decomposition.resid
            }

        return results

    # Rolling mean/std
    def rolling(self) -> dict[str, pd.DataFrame]:
        results = {
            "mean": {},
            "std": {}
        }

        for col_name, col_data in self.variables.items():
            roll = col_data.rolling(
                window=self.periods[str(col_name)],
                min_periods=1
            )

            results["mean"][col_name] = roll.mean()
            results["std"][col_name] = roll.std()

        return {
            key: pd.DataFrame(value)
            for key, value in results.items()
        }

    # Normality
    def normality(self, variable: str) -> tuple[list, np.ndarray]:
        var = self.variables[variable]
        mean, std = var.mean(), var.std()

        x = np.linspace(var.min(), var.max(), 300)

        return (x, norm.pdf(x, mean, std))

    # Covariance
    def covariance(self) -> pd.DataFrame:
        return self.variables.cov()

    # Correlation
    def correlation(self, method: str = "pearson") -> pd.DataFrame:
        return self.variables.corr(method=method) # type: ignore

# Inferential Statistics
class Inferential_Statistics:
    def __init__(self, variables: pd.DataFrame, periods: dict[str, int]):
        self.variables = variables
        self.periods = periods

    # Stationarity
    def stationarity(self) -> pd.DataFrame:
        results = []
        for col in self.variables.columns:
            series = self.variables[col].dropna()

            try:
                adf_pvalue = adfuller(series, autolag="AIC", result_object=True)[1]
                kpss_pvalue = kpss(
                    series,
                    regression="c",
                    nlags="auto",
                    result_object=True
                )[1]

            except (ValueError, np.linalg.LinAlgError):
                adf_pvalue = np.nan
                kpss_pvalue = np.nan

            results.append({
                "Variable": col,
                "ADF": adf_pvalue,
                "KPSS": kpss_pvalue
            })

        return pd.DataFrame(results)

    # Get stationary data
    def get_stationary_data(
            self, max_d: int = 4, alpha: float = 0.05
        ) -> tuple[pd.DataFrame, dict[str, int | None]]:
            
            stationary_data = pd.DataFrame(index=self.variables.index)
            orders: dict[str, int | None] = {}

            for col in self.variables.columns:
                series = self.variables[col].astype(float).copy()
                d = 0

                while d <= max_d:
                    clean = series.dropna()

                    try:
                        adf_pvalue = adfuller(clean, autolag="AIC", result_object=True)[1]
                        kpss_pvalue = kpss(
                            clean,
                            regression="c",
                            nlags="auto",
                            result_object=True
                        )[1]

                    except (ValueError, np.linalg.LinAlgError):
                        break

                    if adf_pvalue < alpha and kpss_pvalue > alpha:
                        orders[col] = d
                        stationary_data[col] = series
                        break
                    if d < max_d:
                        series = series.diff()
                        d += 1
                    else:
                        orders[col] = None
                        stationary_data[col] = series

            return stationary_data.dropna(), orders

    def acf(self, series: pd.Series):
        return acf(series.dropna(), nlags=30, alpha=0.05, fft=True, result_object=True)

    def pacf(self, series: pd.Series):
        return pacf(series.dropna(), nlags=30, alpha=0.05, method="ywm", result_object=True)

    # Autocorrelation
    def autocorrelation(self) -> pd.DataFrame:
        return acorr_ljungbox(self.variables, lags=20)

    # Seasonality
    def seasonality(self) -> pd.DataFrame:
        results = []

        for col in self.variables.columns:
            period = self.periods[col]
            series = self.variables[col].dropna()

            try:
                # Kruskal-Wallis
                groups = [
                    series.iloc[i::period].dropna().values
                    for i in range(period)
                ]

                groups = [group for group in groups if len(groups) > 0]

                if len(groups) >= 2:
                    kruskal_pvalue = kruskal(*groups).pvalue
                else:
                    kruskal_pvalue = np.nan

                # Friedman
                values = self.variables[col].to_numpy()

                n_cycles = len(values) // period

                if n_cycles >= 2 and period >= 3:
                    matrix = values[:n_cycles * period].reshape(
                        n_cycles,
                        period
                    )

                    matrix = matrix[
                        ~np.isnan(matrix).any(axis=1)
                    ]

                    if len(matrix) >= 2:
                        friedman_pvalue = friedmanchisquare(*matrix.T).pvalue
                    else:
                        friedman_pvalue = np.nan
                else:
                    friedman_pvalue = np.nan

            except (ValueError, np.linalg.LinAlgError):
                kruskal_pvalue = np.nan
                friedman_pvalue = np.nan

            results.append({
                "Variable": col,
                "Kruskal": kruskal_pvalue,
                "Friedman": friedman_pvalue
            })

        return pd.DataFrame(results)

    # Cross Correlation
    def cross_correlation(
        self,
        series: pd.DataFrame, 
        maxlag: int = 20
    ) -> pd.DataFrame:
        results = {}

        for col1 in series.columns:
            for col2 in series.columns:
                x = series[col1]
                y = series[col2]

                correlations = []

                for lag in range(-maxlag, maxlag + 1):
                    correlations.append(x.corr(y.shift(lag)))

                results[(col1, col2)] = correlations

        index = range(-maxlag, maxlag + 1)

        return pd.DataFrame(
            results,
            index=index
        )

    # Granger Causality Test
    def causality(self, series: pd.DataFrame, maxlag=3, test="ssr_chi2test") -> pd.DataFrame:
        df = pd.DataFrame(
            np.zeros((len(series.columns), len(series.columns))),
            columns=series.columns,
            index=series.columns
        )
    
        for col in df.columns:
            for idx in df.index:
    
                if col == idx:
                    df.loc[idx, col] = np.nan
                    continue
    
                result = grangercausalitytests(
                    self.variables[[idx, col]],
                    maxlag=maxlag
                )
    
                p_values = [
                    result[i][0][test][1]
                    for i in range(1, maxlag + 1)
                ]
    
                df.loc[idx, col] = min(p_values)
    
        return df

# Causal Discovery
class Causal_Discovery:
    def __init__(self, data: pd.DataFrame):
        self.data = data

    def pcmci(self, tau_max: int = 5, alpha: float = 0.05):
        dataframe = pp.DataFrame(
            self.data.to_numpy(dtype=float),
            var_names=self.data.columns.tolist()
        )

        parcorr = ParCorr(significance="analytic")

        model = PCMCI(
            dataframe=dataframe,
            cond_ind_test=parcorr,
            verbosity=0
        )

        results = model.run_pcmci(
            tau_min=1,
            tau_max=tau_max,
            pc_alpha=alpha,
            alpha_level=alpha,
            fdr_method="none"
        )

        p_matrix = results["p_matrix"]
        val_matrix = results["val_matrix"]

        q_matrix = model.get_corrected_pvalues(
            p_matrix=p_matrix,
            tau_min=1,
            tau_max=tau_max,
            fdr_method="fdr_bh"
        )

        variables = self.data.columns.tolist()
        causal_links = []

        for i, source in enumerate(variables):
            for j, target in enumerate(variables):

                for lag in range(1, tau_max + 1):

                    p_value = p_matrix[i, j, lag]
                    q_value = q_matrix[i, j, lag]
                    value = val_matrix[i, j, lag]

                    if np.isfinite(p_value):
                        causal_links.append({
                            "Cause": source,
                            "Effect": target,
                            "Lag": lag,
                            "Value": value,
                            "P-Value": round(p_value, 4),
                            "Q-Value": round(q_value, 4)
                        })

        return pd.DataFrame(
            causal_links,
            columns=[
                "Cause", "Effect",
                "Lag", "Value",
                "P-Value", "Q-Value"
            ]
        )

# Causal Inference
class Causal_Inference:
    def __init__(self, variables):
        self.variables = variables

    # Get Model
    @property
    def model(self):
        return self._model

    # Get Identified Estimand
    @property
    def estimand(self):
        return self._estimand

    # Get Estimate
    @property
    def estimation(self):
        return self._estimation

    def get_p_value(self):
        result = self.estimation.test_stat_significance()
        p_value = np.asarray(result["p_value"]).squeeze()

        if p_value.ndim > 0:
            p_value = p_value[-1]

        return float(p_value)

    # Train Causal Model
    def train(self, treatment: str, outcome: str, graph: str):
        self._model = CausalModel(
            self.variables,
            treatment=treatment,
            outcome=outcome,
            graph=graph
        )

    # Estimate
    def estimate(self):
        self._estimand = self._model.identify_effect()

        self._estimation = self._model.estimate_effect(
            self.estimand,
            method_name="backdoor.linear_regression",
            test_significance="bootstrap",
            confidence_intervals=True
        )

    def _extract_refutation(self, refutation) -> dict:
        result = refutation.refutation_result or {}

        return {
            "New Effect": refutation.new_effect,
            "P-Value": result.get("p_value")
        }

    def refute(self) -> pd.DataFrame:
        results = []

        # Common Cause
        common_cause = self.model.refute_estimate(
            self.estimand,
            self.estimation,
            method_name="random_common_cause",
            show_progress_bar=False
        )

        results.append({
            "Test": "Common Cause",
            **self._extract_refutation(common_cause)
        })

        # Placebo
        placebo = self.model.refute_estimate(
            self.estimand,
            self.estimation,
            method_name="placebo_treatment_refuter",
            show_progress_bar=False,
            placebo_type="permute"
        )

        results.append({
            "Test": "Placebo",
            **self._extract_refutation(placebo)
        })

        # Remove random subset
        subset = self.model.refute_estimate(
            self.estimand,
            self.estimation,
            method_name="data_subset_refuter",
            show_progress_bar=False,
            subset_fraction=0.9
        )

        results.append({
            "Test": "Remove Subset",
            **self._extract_refutation(subset)
        })

        # Dummy Outcome
        dummy = self.model.refute_estimate(
            self.estimand,
            self.estimation,
            method_name="dummy_outcome_refuter",
            num_simulations=100
        )

        dummy_results = [
            self._extract_refutation(refutation)
            for refutation in dummy
        ]

        dummy_mean = pd.DataFrame(dummy_results).mean(numeric_only=True).to_dict()

        results.append({
            "Test": "Dummy Outcome",
            **dummy_mean
        })

        # Bootstrap
        bootstrap = self.model.refute_estimate(
            self.estimand,
            self.estimation,
            method_name="bootstrap_refuter",
            num_simulations=100
        )

        results.append({
            "Test": "Bootstrap",
            **self._extract_refutation(bootstrap)
        })

        return pd.DataFrame(results)

    # Sensitivity
    def sensitivity(self, treatment_strength, outcome_strength) -> pd.DataFrame:
        matrix = []

        for y in outcome_strength:
            row = []

            for t in treatment_strength:
                refutation = self.model.refute_estimate(
                    self.estimand,
                    self.estimation,
                    method_name="add_unobserved_common_cause",
                    confounders_effect_on_treatment="binary_flip",
                    confounders_effect_on_outcome="linear",
                    effect_strength_on_treatment=t,
                    effect_strength_on_outcome=y
                )

                row.append(float(refutation.new_effect))

            matrix.append(row)

        return pd.DataFrame(
            matrix,
            index=outcome_strength,
            columns=treatment_strength
        )

# Causal Machine Learning
class Machine_Learning_Analysis:
    def __init__(
        self,
        data: pd.DataFrame,
        Y: str,
        T: str,
        X: list[str],
        W: list[str] | None = None
    ):
        self.Y = data[Y].to_numpy()
        self.T = data[T].to_numpy()

        self.X_df = data[X].copy()
        self.X = self.X_df.to_numpy()

        self.W = data[W].to_numpy() if W else None

        self.index = data.index

    def estimate(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        models = {
            "LinearDML": LinearDML(
                model_y=RandomForestRegressor( # type: ignore
                    n_estimators=100,
                    random_state=42
                ),
                model_t=RandomForestRegressor( # type: ignore
                    n_estimators=100,
                    random_state=42
                ),
                random_state=42
            ),
            "CausalForestDML": CausalForestDML(
                model_y="auto",
                model_t="auto",
                n_estimators=100,
                random_state=42
            ),
            "SparseLinearDML": SparseLinearDML(
                model_y="auto",
                model_t="auto",
                random_state=42
            )
        }

        ate_results, cate_results = [], []

        for name, model in models.items():
            model.fit(self.Y, self.T, X=self.X, W=self.W)

            # ATE values
            ate = model.ate(X=self.X)
            ate_inference = model.ate_inference(X=self.X)

            ate_ci = ate_inference.conf_int_mean()
            ate_stderr = ate_inference.stderr_mean
            ate_pvalue = ate_inference.pvalue()

            ate_results.append({
                "Model": name,
                "ATE": float(np.asarray(ate).mean()),
                "CI Lower": float(np.asarray(ate_ci[0]).item()),
                "CI Upper": float(np.asarray(ate_ci[1]).item()),
                "Standard Error": round(np.asarray(ate_stderr).item(), 4),
                "P-Value": round(np.asarray(ate_pvalue).item(), 4)
            })

            # CATE values
            cate = np.asarray(model.effect(X=self.X)).reshape(-1)
            cate_inference = model.effect_inference(X=self.X)

            cate_ci_lower, cate_ci_upper = cate_inference.conf_int()
            cate_stderr = np.asarray(cate_inference.stderr).reshape(-1)
            cate_pvalue = np.asarray(cate_inference.pvalue()).reshape(-1)

            cate_df = self.X_df.copy()

            cate_df.insert(0, "Observation", self.index)
            cate_df["Model"] = name
            cate_df["CATE"] = cate

            cate_df["Standard Error"] = cate_stderr
            cate_df["CI Lower"] = np.asarray(cate_ci_lower).reshape(-1)
            cate_df["CI Upper"] = np.asarray(cate_ci_upper).reshape(-1)

            cate_df["P-Value"] = cate_pvalue

            cate_results.append(cate_df)

        return (
            pd.DataFrame(ate_results),
            pd.concat(cate_results, ignore_index=True)
        )

# Get lag variables
def get_lagged_variables(variables: list[str], max_lag: int = 5) -> dict[str, tuple[str, int]]:
    options = {}

    for var in variables:
        options[var] = (var, 0)

        for lag in range(1, max_lag + 1):
            options[f"{var} (t-{lag})"] = (var, lag)

    return options

# Apply lags
def apply_lags(data: pd.DataFrame, specification: dict):
    result = pd.DataFrame(index=data.index)

    for role, variables in specification.items():
        if role in ["treatment", "outcome"]:
            variables = [variables]

        for var, lag in variables:
            column = f"{var}_lag{lag}"

            result[column] = data[var].shift(lag)

    return result.dropna()