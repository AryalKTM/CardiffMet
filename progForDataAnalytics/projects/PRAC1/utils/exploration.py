import pandas as pd
import plotly.express as px
import streamlit as st


def show_exploration(filtered_df, numerical_variables, categorical_variables):
    st.subheader("Interactive Exploration")

    analysis_type = st.radio(
        "Choose Analysis Type",
        [
            "Univariate",
            "Bivariate",
            "Multivariate"
        ]
    )

    st.write("")

    if analysis_type == "Univariate":
        st.subheader("Univariate Exploration")

        var_type = st.radio(
            "Select Variable Type",
            ["Numerical Variable", "Categorical Variable"]
        )

        if var_type == "Numerical Variable":
            variable = st.selectbox(
                "Select Numerical Variable",
                numerical_variables
            )
            fig = px.histogram(
                filtered_df,
                x=variable,
                nbins=20,
                title=f"Distribution of {variable}"
            )
            st.plotly_chart(
                fig,
                use_container_width=True
            )
            st.write(f"This histogram shows the distribution of {variable} across the filtered patient group.")

        else:
            variable = st.selectbox(
                "Select Categorical Variable",
                categorical_variables
            )
            counts = (
                filtered_df[variable]
                .value_counts()
                .reset_index()
            )
            counts.columns = [variable, "Count"]

            fig = px.bar(
                counts,
                x=variable,
                y="Count",
                title=f"Distribution of {variable}"
            )
            st.plotly_chart(
                fig,
                use_container_width=True
            )
            st.write(f"This bar chart displays the count of patients in each {variable} category.")

    elif analysis_type == "Bivariate":
        st.subheader("Bivariate Exploration")

        bivariate_type = st.radio(
            "Select Bivariate Comparison",
            [
                "Numerical vs Numerical",
                "Population Group vs Hypertension Outcome"
            ]
        )

        if bivariate_type == "Numerical vs Numerical":
            col1, col2 = st.columns(2)
            x_variable = col1.selectbox(
                "Select X Variable",
                numerical_variables,
                index=0
            )
            y_variable = col2.selectbox(
                "Select Y Variable",
                numerical_variables,
                index=1 if len(numerical_variables) > 1 else 0
            )

            fig = px.scatter(
                filtered_df,
                x=x_variable,
                y=y_variable,
                title=f"{x_variable} vs {y_variable}"
            )
            st.plotly_chart(
                fig,
                use_container_width=True
            )

            correlation = filtered_df[x_variable].corr(
                filtered_df[y_variable]
            )
            st.metric(
                "Correlation",
                f"{correlation:.2f}"
            )
            st.write(f"This scatter plot shows the relationship between {x_variable} and {y_variable}. The Pearson correlation is {correlation:.2f}.")

        else:
            category = st.selectbox(
                "Select Categorical Variable",
                categorical_variables
            )
            percentage_table = pd.crosstab(
                filtered_df[category],
                filtered_df["Hypertension"],
                normalize="index"
            ) * 100
            percentage_df = percentage_table.reset_index()

            if "Yes" not in percentage_df.columns:
                percentage_df["Yes"] = 0.0

            fig = px.bar(
                percentage_df,
                x=category,
                y="Yes",
                title=f"Hypertension Percentage by {category}"
            )
            fig.update_layout(yaxis_title="Hypertension (%)")
            st.plotly_chart(
                fig,
                use_container_width=True
            )
            st.write(f"This bar chart compares the percentage of patients with hypertension across different {category} groups.")

    elif analysis_type == "Multivariate":
        st.subheader("Multivariate Exploration")

        col1, col2 = st.columns(2)
        x_variable = col1.selectbox(
            "Select X Variable",
            numerical_variables,
            index=0
        )
        y_variable = col2.selectbox(
            "Select Y Variable",
            numerical_variables,
            index=1 if len(numerical_variables) > 1 else 0
        )

        fig = px.scatter(
            filtered_df,
            x=x_variable,
            y=y_variable,
            color="Hypertension",
            title=f"{x_variable} vs {y_variable} by Hypertension Status"
        )
        st.plotly_chart(
            fig,
            use_container_width=True
        )
        st.write(f"This plot shows {x_variable} vs {y_variable} with points coloured by whether the patient has hypertension.")
