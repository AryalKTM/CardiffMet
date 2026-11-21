"""
Data quality assessment helpers for the hypertension dashboard.

Functions here compute completeness, duplicate counts, outlier summaries,
and cardinality reports that are presented on the Data Quality page.
"""

import pandas as pd
from utils.stats import count_outliers


def completeness_report(df):
    """
    Return a DataFrame summarising completeness for every column.

    Returns
    -------
    pd.DataFrame
        Columns: Column, Present, Missing, Missing (%), Dtype
    """
    total = len(df)
    missing = df.isnull().sum()
    present = total - missing
    pct = (missing / total * 100).round(2)
    return pd.DataFrame(
        {
            "Column": df.columns,
            "Present": present.values,
            "Missing": missing.values,
            "Missing (%)": pct.values,
            "Dtype": [str(dt) for dt in df.dtypes.values],
        }
    ).reset_index(drop=True)


def duplicate_count(df):
    """Return the number of exact duplicate rows."""
    return int(df.duplicated().sum())


def outlier_summary(df, numerical_columns, k=1.5):
    """
    Compute IQR-based outlier counts for each numeric column.

    Parameters
    ----------
    df : pd.DataFrame
    numerical_columns : list[str]
    k : float
        IQR multiplier (default 1.5 for Tukey fences).

    Returns
    -------
    pd.DataFrame
        Columns: Column, Outlier Count, Outlier (%)
    """
    rows = []
    for col in numerical_columns:
        series = df[col].dropna()
        n_out = count_outliers(series, k)
        rows.append(
            {
                "Column": col,
                "Outlier Count": n_out,
                "Outlier (%)": round(n_out / len(series) * 100, 2)
                if len(series) > 0
                else 0.0,
            }
        )
    return pd.DataFrame(rows)


def cardinality_report(df, categorical_columns):
    """
    Return distinct value counts and most/least common values per categorical column.

    Returns
    -------
    pd.DataFrame
        Columns: Column, Distinct Values, Most Common, Most Common Count,
                 Least Common, Least Common Count
    """
    rows = []
    for col in categorical_columns:
        vc = df[col].value_counts()
        rows.append(
            {
                "Column": col,
                "Distinct Values": int(vc.shape[0]),
                "Most Common": str(vc.index[0]) if len(vc) > 0 else "N/A",
                "Most Common Count": int(vc.iloc[0]) if len(vc) > 0 else 0,
                "Least Common": str(vc.index[-1]) if len(vc) > 0 else "N/A",
                "Least Common Count": int(vc.iloc[-1]) if len(vc) > 0 else 0,
            }
        )
    return pd.DataFrame(rows)
