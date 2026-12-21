# Causal Scope

**Causal Inference and Discovery for Data Analysis**

Causal Scope is an interactive analytical application built with Python and Streamlit, designed to explore relationships between variables, investigate causal structures, and estimate causal effects using statistical and machine learning methods.

![CausalScope](https://github.com/user-attachments/assets/f30da542-d48f-45d8-8de8-b0aee874bfa3)

The application combines exploratory data analysis, causal discovery, causal inference, and treatment effect estimation into a unified workflow, providing statistical tools and visualizations to support data-driven investigations for multivariate time series.

## ✨ Features

### Exploratory Data Analysis

A collection of statistical methods and visualizations to understand the dataset before causal analysis.

- **Data Overview:** Dataset dimensions, missing values, duplicated observations, and temporal inconsistencies.
- **Time Series Visualization:** Explore the evolution of variables over time.
- **Descriptive Statistics:** Summary statistics and distribution analysis.
- **Decomposition:** Identify trend, seasonal, and residual components.
- **Periodicity:** Investigate recurring temporal patterns.
- **Rolling Statistics:** Analyze changes in statistical properties over time.
- **Distribution Analysis:** Histograms, boxplots, and normality assessment.
- **Covariance Matrices:** Capture how variables vary together.
- **Correlation Matrices:** Pearson, Kendall, and Spearman correlation values.
- **Seasonality:** Kruskal-Wallis and Friedman tests.
- **Stationarity:** Augmented Dickey-Fuller (ADF) and KPSS tests.
- **Autocorrelation:** ACF and PACF functions to identify temporal dependencies.

### Causal Discovery

Investigate potential causal relationships and temporal dependencies between variables.

* **Cross-Correlation:** Examine relationships between variables at different time lags.
* **Granger Causality:** Test whether the past values of one variable improve the prediction of another.
* **PCMCI:** Discover potential causal links using the Tigramite framework.

### Causal Inference

Estimate causal effects using graphical causal models and statistical estimators.

* **Directed Acyclic Graphs (DAGs):** Define causal relationships, confounders, and effect modifiers.
* **Causal Identification:** Identify estimands using the backdoor criterion.
* **Treatment Effect Estimation:** Estimate causal effects using DoWhy.
* **Refutation Tests:** Evaluate the robustness of causal estimates through:
    * Random Common Cause.
    * Placebo Treatment.
    * Data Subset.
    * Dummy Outcome.
    * Bootstrap.

### Machine Learning for Causal Effects

Complement traditional causal inference with machine learning estimators through EconML.

* **LinearDML:** Double Machine Learning with linear final-stage estimation.
* **CausalForestDML:** Estimate heterogeneous treatment effects using causal forests.
* **SparseLinearDML:** Estimate treatment effects with sparse linear models.
* **ATE (Average Treatment Effect):** Estimate the average effect of a treatment across the population.
* **CATE (Conditional Average Treatment Effect):** Investigate how treatment effects vary across observed characteristics.

## 🚀 Installation

### Requirements

* Python 3.12+
* uv
* Git

### Clone the repository

```
git clone aryelsoares/causal-scope.git
cd causal-scope
```

### Install dependencies

```uv sync```

### Run the application

```uv run streamlit run app.py```

### Usage

After starting the application, open the local streamlit address displayed in the terminal.

Upload a dataset containing a time column followed by the variables to be analyzed.

The application uses the first column as the temporal index and the remaining columns as analytical variables.

Proceed through the available sections to explore the dataset, investigate potential causal relationships, configure causal models, and estimate treatment effects.

## 📊 Methodology and Limitations

Causal Scope combines statistical analysis, causal discovery algorithms, graphical causal models, and machine learning estimators.

The analytical methods serve different purposes:

- Correlation measures statistical association, not causation.
- Granger causality evaluates predictive precedence and does not independently establish structural causality.
- PCMCI identifies potential causal dependencies under its statistical and modeling assumptions.
- DoWhy provides a framework for causal identification, estimation, and refutation based on the specified causal assumptions.
- EconML supports treatment effect estimation and the investigation of treatment effect heterogeneity when effect modifiers are part of the analysis.

The reliability of causal estimates depends on dataset quality, model specification, identification assumptions, and the availability of relevant confounding variables.

Results should therefore be interpreted in the context of the underlying assumptions and limitations of each method.



























