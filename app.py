import pandas as pd
import streamlit as st

from src.constants import *
from src.graph import *

from src.loader import Dataset
from src.analysis import *

st.set_page_config(
    page_title="Causal Scope",
    page_icon="🔬",
    layout="wide"
)

st.title("Causal Scope")
st.markdown("Exploratory Data Analysis for Causal Inference in Multivariate Time Series")

uploaded_file = st.file_uploader(
    "Select CSV File",
    type=["csv"],
    width=250,
)

if uploaded_file is not None:
    try:
        raw_data = pd.read_csv(uploaded_file)

        dataset = Dataset(raw_data)
        metadata = dataset.metadata

        variables = dataset.variables.columns.tolist()

        # Dataset overview
        st.subheader("Dataset Overview")

        st.markdown(
            "Summarizes the dataset structure, including the total number "
            "of observations, variables, missing values, duplicated records, "
            "and invalid timestamps before ETL processing."
        )

        data1, data2, data3, data4, data5 = st.columns(5)

        data1.metric("Observations", metadata["rows"])
        data2.metric("Variables", metadata["columns"])
        data3.metric("Missing Values", metadata["missing_values"])
        data4.metric("Duplicated Data", metadata["duplicated_values"] + metadata["duplicated_dates"])
        data5.metric("Invalid Dates", metadata["invalid_dates"])

        # ETL
        dataset.etl()
        dataset.set_periods()

        #################################
        ### Exploratory Data Analysis ###
        #################################

        stats = Descriptive_Statistics(dataset.time, dataset.variables, dataset.periods)

        ### Temporal analysis ###
        st.divider()
        st.subheader("Time Series")

        st.markdown(
            "Displays the time series of all variables, providing an overview "
            "of their temporal behavior and underlying patterns."
        )

        dataset_norm = Dataset(
            pd.concat(
                [dataset.time, dataset.normalize()],
                axis=1
            )
        )

        data_transform = {
            "Default": dataset,
            "Normalized": dataset_norm
        }

        @st.fragment
        def time_series_section():
            ts_scale = st.radio(
                "Data Scale",
                list(data_transform.keys()),
                key="ts_data",
                horizontal=True
            )

            ts_fig = time_series_plot(data_transform[ts_scale])

            st.plotly_chart(ts_fig)

        time_series_section()

        ### Description ###
        st.divider()
        st.subheader("Descriptive Statistics")

        st.markdown(
            "Presents descriptive statistics for each variable, including "
            "mean, standard deviation, and quartiles."
        )

        st.dataframe(stats.describe())

        ### Decomposition ###
        st.divider()
        st.subheader("Decomposition")

        st.markdown(
            "Decomposes each time series into its observed values, trend, "
            "seasonal component, and residuals to identify its underlying "
            "temporal structure."
        )

        try:
            @st.fragment
            def decomposition_section():
                decomp_var = st.selectbox(
                    "Select Variable",
                    variables,
                    key="decomp_var",
                    width=200
                )

                decomposition = stats.decomposition("additive")

                # Select variable components
                components = decomposition[decomp_var]

                decomp_fig = decomposition_plot(components)

                st.plotly_chart(decomp_fig)

            decomposition_section()

        except Exception as error:
            st.error(error)

        ### Periodicity ###
        st.divider()
        st.subheader("Periodicity")

        st.markdown(
            "Visualizes the detected periodicity of each variable, highlighting "
            "the dominant frequencies and recurring temporal patterns."
        )

        periods_df = pd.DataFrame(
            list(stats.periods.items()),
            columns=["Variable", "Period"]
        )
        
        periods_fig = periodicity_plot(periods_df)
        
        st.plotly_chart(periods_fig)

        ### Rolling Statistics ###
        st.divider()
        st.subheader("Rolling Statistics")

        st.markdown("""
        Displays rolling mean and standard deviation for each variable,
        using the detected periodicity as the rolling window to examine
        local trends and temporal variability.
        """)

        @st.fragment
        def rolling_section():
            roll_scale = st.radio(
                "Data Scale",
                list(data_transform.keys()),
                key="rolling_scale",
                horizontal=True
            )

            roll = Descriptive_Statistics(
                dataset.time, data_transform[roll_scale].variables, dataset.periods
            ).rolling()

            roll_fig = rolling_plot(dataset.time, roll)

            st.plotly_chart(roll_fig)

        rolling_section()

        ### Boxplot ###
        st.divider()
        st.subheader("Boxplot")

        st.markdown("""
        Visualizes the distribution of each variable and highlights
        potential outliers through the interquartile range (IQR).
        """)

        boxplot_fig = box_plot(dataset.variables)

        st.plotly_chart(boxplot_fig)

        ### Normality Distribution ###
        st.divider()
        st.subheader("Normality Distribution")

        st.markdown("""
        Examines the distribution of each variable through Gaussian
        distribution plots and Q-Q Plots, helping assess deviations
        from normality, including skewness and kurtosis.
        """)

        @st.fragment
        def normality_section():
            normality_var = st.selectbox(
                "Select Variable",
                variables,
                key="normality_var",
                width=200
            )

            x_normal, gaussian = stats.normality(normality_var)

            normality_fig = normality_plot(
                dataset.variables[normality_var],
                x_normal,
                gaussian
            )

            st.plotly_chart(normality_fig)

        normality_section()

        ### Covariance analysis ###
        st.divider()
        st.subheader("Covariance")

        st.markdown("""
        Displays the covariance matrix to evaluate the joint variability
        and directional relationships between variables.
        """)

        cov = stats.covariance()

        st.dataframe(stats.covariance())

        ### Correlation analysis ###
        st.divider()
        st.subheader("Correlation")

        st.markdown("""
        Displays the correlation matrix to evaluate the strength and direction
        of relationships between variables.

        - **Pearson:** Linear relationships with normally distributed data.
        - **Spearman:** Monotonic association (ranks).
        - **Kendall:** Concordance of pairs.
        """)

        @st.fragment
        def corr_section():
            corr_method = st.radio(
                "Correlation method",
                ["pearson", "spearman", "kendall"],
                horizontal=True
            )

            corr = stats.correlation(corr_method)

            corr_fig = correlation_plot(corr, corr_method)

            st.plotly_chart(corr_fig)

        corr_section()

        ##############################
        ### Inferential Statistics ###
        ##############################

        inference = Inferential_Statistics(dataset.variables, dataset.periods)

        ### Seasonality ###
        st.divider()
        st.subheader("Seasonality")

        st.markdown("""
        Presents p-value matrices from the Kruskal-Wallis and Friedman
        tests to evaluate statistically significant seasonal patterns.

        - **Kruskal-Wallis:** Functions as a one-way ANOVA without
        repeated measures, comparing the mean ranks of observations
        across different seasonal periods (e.g., months or quarters)
        to identify significant differences in distribution.

        - **Friedman:** Acts as a one-way ANOVA with repeated measures,
        comparing mean ranks within the same time points across different
        cycles to detect stable seasonality while controlling for block effects.
        """)
        
        seasonality = inference.seasonality()
        
        st.dataframe(p_matrix(seasonality), hide_index=True)

        ### Stationarity ###
        st.divider()
        st.subheader("Stationarity")

        st.markdown("""
        Presents p-value matrices from the Augmented Dickey-Fuller (ADF)
        and KPSS tests to assess the stationarity of each time series.
        """)

        stationarity = inference.stationarity()
        st.dataframe(p_matrix(stationarity, condition=[True, False]), hide_index=True)

        stationary_data, stationary_orders = inference.get_stationary_data(DIFF_LIMIT, 0.05)

        st.markdown("Order differentiation by variable:")

        stationary_columns = list(stationary_orders.items())
        for i in range(0, len(stationary_columns), 4):
            metrics = st.columns(4)
            for column, (variable, order) in zip(metrics, stationary_columns[i:i + 4]):
                with column:
                    st.metric(
                        label=variable,
                        value=order if order is not None else "N/A"
                    )

        ### Autocorrelation ###
        st.divider()
        st.subheader("Autocorrelation")

        st.markdown("""
        Displays Autocorrelation Function (ACF) and Partial
        Autocorrelation Function (PACF) plots to identify temporal
        dependencies within each variable.
        """)

        @st.fragment
        def autocorr_section():
            autocorr_var = st.selectbox(
                "Select Variable",
                list(stationary_data.columns),
                key="autocorr_var",
                width=200
            )

            series = stationary_data[autocorr_var].dropna()

            acf = inference.acf(stationary_data[autocorr_var])
            pacf = inference.pacf(stationary_data[autocorr_var])
            nobs = len(series)

            autocorr_fig = autocorrelation_plot(acf[0], pacf[0], nobs)

            st.plotly_chart(autocorr_fig)

        autocorr_section()

        ### Cross Correlation ###
        st.divider()
        st.subheader("Cross Correlation")

        st.markdown("""
        Visualizes the cross-correlation between two variables across
        different time lags, helping identify potential temporal
        relationships and lead-lag patterns.
        """)

        @st.fragment
        def cross_corr_section():
            cross_corr = inference.cross_correlation(stationary_data, 20)
            cross_pairs = cross_corr.columns

            cross_selected_pair = st.selectbox(
                "Select Variable Pair",
                cross_pairs,
                format_func=lambda pair: f"{pair[0]} x {pair[1]}",
                key="cross_pair",
                width=200
            )

            cross_fig = cross_correlation_plot(cross_corr[cross_selected_pair])

            st.plotly_chart(cross_fig)

        cross_corr_section()

        ### Granger Causality Test ###
        st.divider()
        st.subheader("Granger Causality Test")

        st.markdown(
            "Presents a p-value matrix to evaluate Granger-causal relationships "
            "between variables. The maximum lag can be configured based on "
            "cross-correlation analysis to investigate potential predictive "
            "relationships at different time intervals."
        )

        @st.fragment
        def causality_section():
            causality_lag = st.selectbox(
                "Select max lag",
                [lag for lag in range(2, 11)],
                key="causality_lag",
                width=100
            )

            causality = inference.causality(stationary_data, causality_lag)
            causality_fig = granger_causality_plot(causality)

            st.plotly_chart(causality_fig)

        causality_section()

        ### PCIMI ###
        st.divider()
        st.subheader("Causal Discovery")

        st.markdown("""
        Identify potential causal relationships and temporal dependencies
        between variables using the PCMCI algorithm. The method evaluates
        lagged associations while accounting for autocorrelation and
        conditional dependencies, helping uncover potential causal links.
        """)

        discovery = Causal_Discovery(stationary_data)
        causal_links = discovery.pcmci(tau_max=TAU_MAX)

        st.dataframe(
            p_matrix(causal_links, p_columns=["P-Value", "Q-Value"]),
            hide_index=True
        )

        ########################
        ### Causal Inference ###
        ########################
        st.divider()
        st.subheader("Causal Specification")

        st.markdown(
            "Define the causal role of the variable used "
            "to investigate the treatment effect."
        )

        lagged_variables = get_lagged_variables(variables, max_lag=TAU_MAX)
        options = list(lagged_variables.keys())

        with st.form("causal_specification"):

            causal1, causal2 = st.columns(2)

            with causal1:
                treatment = st.selectbox(
                    "Treatment",
                    options=options,
                    index=1 if len(variables) > 1 else 0,
                )

            with causal2:
                outcome = st.selectbox(
                    "Outcome",
                    options=options,
                    index=0
                )

            causal1, causal2 = st.columns(2)

            with causal1:
                confounders = st.multiselect(
                    "Confounders",
                    options=options,
                    help="Variables that potentially influence both treatment and outcome."
                )

            with causal2:
                effect_modifiers = st.multiselect(
                    "Effect Modifiers",
                    options=options,
                    help="Variables that may modify the treatment effect."
                )

            submitted = st.form_submit_button("Apply Specification")

        # Start causality test
        invalid_variable = (treatment in confounders) or (treatment in effect_modifiers) or (outcome in confounders) or (outcome in effect_modifiers)

        if submitted:
            if treatment == outcome:
                st.error("Treatment and Outcome must be different.")
            elif invalid_variable:
                st.error("Treatment and Outcome are not allowed to be Confounders or Effect Modifiers.")
            elif set(confounders) & set(effect_modifiers):
                st.error("Confounders and Effect Modifiers must be different.")
            else:
                st.session_state["saved_causal_specification"] = {
                    "treatment": lagged_variables[treatment],
                    "outcome": lagged_variables[outcome],
                    "confounders": [
                        lagged_variables[var] for var in confounders
                    ],
                    "effect_modifiers": [
                        lagged_variables[var] for var in effect_modifiers
                    ]
                }

        specification = st.session_state.get(
            "saved_causal_specification"
        )

        if specification is not None:
            # Generate lagged dataset
            lag_data = apply_lags(stationary_data, specification)

            treatment_col = (
                f"{specification["treatment"][0]}_lag"
                f"{specification["treatment"][1]}"
            )

            outcome_col = (
                f"{specification["outcome"][0]}_lag"
                f"{specification["outcome"][1]}"
            )

            # Generate DAG
            dag = create_dag(
                treatment=treatment_col,
                outcome=outcome_col,
                confounders=[
                    f"{var}_lag{lag}"
                    for var, lag in specification["confounders"]
                ],
                effect_modifiers=[
                    f"{var}_lag{lag}"
                    for var, lag in specification["effect_modifiers"]
                ]
            )

            st.subheader("Causal Graph")
            st.graphviz_chart(dag)

            causal = Causal_Inference(lag_data)

            causal.train(
                treatment_col,
                outcome_col,
                dag.source
            )

            # Estimation
            st.divider()
            st.subheader("Estimation")

            st.markdown("""
            Estimate the causal effect of a treatment variable on an outcome
            using the selected causal model. The estimation results include
            the average treatment effect, confidence intervals, and statistical
            significance, providing insights into the magnitude and uncertainly
            of the estimated effect.
            """)

            causal.estimate()
            estimation = causal.estimation

            estimation_effect = round(estimation.value, 4)
            estimation_lower = round(estimation.get_confidence_intervals()[0][0], 4)
            estimation_upper = round(estimation.get_confidence_intervals()[0][1], 4)
            estimation_stderr = round(estimation.get_standard_error()[0], 4)
            estimation_pvalue = round(causal.get_p_value(), 4)

            estimation_fig = estimation_plot(estimation_effect, estimation_lower, estimation_upper)

            st.plotly_chart(estimation_fig)

            e1, e2, e3 = st.columns(3)

            e1.metric("Effect", estimation_effect)
            e2.metric("Standard Error", estimation_stderr)
            e3.metric("P-Value", estimation_pvalue)

            # Refutation
            st.divider()
            st.subheader("Refutation")

            st.markdown("""
            Evaluate the robustess of the estimated causal effect through
            refutation tests. These tests challenge the underlying causal
            assumptions by introducing controlled modifications to the data
            or estimation process.

            - **Random Common Cause:** Introduces a randomly generated variable
            to test whether the estimated effect is sensitive to an additional
            potential confounder.

            - **Placebo Treatment:** Replaces the original treatment with a
            random variable. A substantial estimated effect may indicate
            potential issues with the causal model.

            - **Data Subset:** Re-estimates the causal effect using a subset
            of the original observations to evaluate its stability under
            changes in the sample.

            - **Dummy Outcome:** Replaces the original outcome with a randomly
            generated variable. A significant estimated effect may suggest
            that the model captures spurious relationships.

            - **Bootstrap:** Repeatedly resamples the observations and
            re-estimates the causal effect to assess its variability and
            statistical stability.
            """)

            refutation = causal.refute()

            st.dataframe(
                p_matrix(refutation, p_columns=["P-Value"], condition=[False]),
                hide_index=True
            )

            # Sensitivity
            st.divider()
            st.subheader("Sensitivity")

            st.markdown("""
            Examines how strong an unmeasured confounder would need to be to
            alter the estimated effect or compromise the conclusions of the
            causal analysis.
            """)

            causal_sensitivity = causal.sensitivity(SENSITIVITY_TREATMENT, SENSITIVITY_OUTCOME)
            sensitivity_fig = sensitivity_plot(causal_sensitivity)

            st.plotly_chart(sensitivity_fig)

            # Machine Learning
            if len(specification["effect_modifiers"]) > 0:
                @st.fragment
                def run_ml_analysis(
                    data: pd.DataFrame,
                    outcome: str,
                    treatment: str,
                    effect_modifiers: list[str],
                    confounders: list[str]
                ):
                    ml_analysis = Machine_Learning_Analysis(
                        data=data,
                        Y=outcome,
                        T=treatment,
                        X=effect_modifiers,
                        W=confounders
                    )

                    return ml_analysis.estimate()

                ml_results = run_ml_analysis(
                    data=lag_data,
                    outcome=outcome_col,
                    treatment=treatment_col,
                    effect_modifiers=[
                        f"{var}_lag{lag}"
                        for var, lag in specification["effect_modifiers"]
                    ],
                    confounders=[
                        f"{var}_lag{lag}"
                        for var, lag in specification["confounders"]
                    ]
                )

                # ATE
                st.divider()
                st.subheader("Average Treatment Effect")

                st.markdown("""
                Measures the average causal effect of a treatment on an outcome
                across the entire population.
                
                It estimates how much the outcome
                would change, on average, if the treatment were applied compared
                to a scenario where it was not applied.
                """)

                @st.fragment
                def ate_estimation_section():
                    ate_model = st.radio(
                        "Model",
                        ["LinearDML", "CausalForestDML", "SparseLinearDML"],
                        horizontal=True
                    )

                    ate_data = ml_results[0].loc[
                     ml_results[0]["Model"] == ate_model
                    ].iloc[0]

                    ate_effect = round(ate_data["ATE"], 4)
                    ate_lower = round(ate_data["CI Lower"], 4)
                    ate_upper = round(ate_data["CI Upper"], 4)
                    ate_stderr = round(ate_data["Standard Error"], 4)
                    ate_pvalue = round(ate_data["P-Value"], 4)

                    ate_fig = estimation_plot(ate_effect, ate_lower, ate_upper)

                    st.plotly_chart(ate_fig)

                    ate1, ate2, ate3 = st.columns(3)

                    ate1.metric("Effect", ate_effect)
                    ate2.metric("Standard Error", ate_stderr)
                    ate3.metric("P-Value", ate_pvalue)

                ate_estimation_section()

                # CATE
                st.divider()
                st.subheader("Conditional Average Treatment Effect")

                st.markdown("""
                Measures how the causal effect of a treatment varies across
                individuals or observations with different characteristics.
                
                It allows the identification of heterogenerous treatment effects
                by considering distribution from effect modifiers.
                """)

                cate_results = ml_results[1]

                cate_dist_fig = cate_distribution_plot(cate_results)

                st.plotly_chart(cate_dist_fig)

                st.divider()
                st.subheader("Effect Impact")

                st.markdown("""
                Allows for the identification of the treatment variable's behavior
                based on the impact of the effect modifier.
                """)

                @st.fragment
                def cate_em_section():
                    cate_var = st.selectbox(
                        "Effect Modifier",
                        options=[
                            col for col in cate_results.columns
                            if col.endswith(tuple(
                                f"_lag{i}" for i in range(6)
                            ))
                        ],
                        width=200
                    )

                    cate_em_fig = cate_effect_modifier(cate_results, cate_var)

                    st.plotly_chart(cate_em_fig)

                cate_em_section()

    except Exception as error:
        st.error(f"Error processing dataset: {error}")