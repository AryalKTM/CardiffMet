"""
Reusable statistical helper functions for the hypertension dashboard.

Each function accepts a pandas DataFrame (or Series) and returns either a
plain Python value or a dict suitable for display in Streamlit metrics.
"""

import numpy as np


def pearson_r(df, col_a, col_b):
    """Return the Pearson correlation coefficient between two numeric columns."""
    return df[col_a].corr(df[col_b])


def describe_correlation(r):
    """
    Return a human-readable description of a Pearson r value.

    Parameters
    ----------
    r : float
        Pearson correlation coefficient in [-1, 1].

    Returns
    -------
    str
        A short phrase such as 'strong positive'.
    """
    strength = "strong" if abs(r) >= 0.6 else "moderate" if abs(r) >= 0.3 else "weak"
    direction = "positive" if r >= 0 else "negative"
    return f"{strength} {direction}"


def hypertension_rate_by_group(df, group_col, htn_col="HTN"):
    """
    Compute hypertension rate (%) for each category in group_col.

    Parameters
    ----------
    df : pd.DataFrame
    group_col : str
        Name of a categorical column to group by.
    htn_col : str
        Name of the binary (0/1) hypertension indicator column.

    Returns
    -------
    pd.DataFrame
        Columns: [group_col, 'Hypertension Rate (%)']
    """
    result = (
        df.groupby(group_col)[htn_col]
        .mean()
        .mul(100)
        .round(1)
        .reset_index()
        .rename(columns={htn_col: "Hypertension Rate (%)"})
    )
    return result


def outlier_bounds_iqr(series, k=1.5):
    """
    Compute IQR-based outlier bounds for a numeric series.

    Parameters
    ----------
    series : pd.Series
    k : float
        Multiplier for IQR (default 1.5 for Tukey fences).

    Returns
    -------
    tuple[float, float]
        (lower_bound, upper_bound)
    """
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    return q1 - k * iqr, q3 + k * iqr


def count_outliers(series, k=1.5):
    """
    Count outliers in a numeric series using the IQR method.

    Parameters
    ----------
    series : pd.Series
    k : float
        Multiplier for IQR (default 1.5).

    Returns
    -------
    int
        Number of outlying observations.
    """
    lower, upper = outlier_bounds_iqr(series, k)
    return int(((series < lower) | (series > upper)).sum())


def summary_stats(series):
    """
    Return a dict of common descriptive statistics for a numeric series.

    Keys: mean, median, std, min, max, q1, q3, iqr, skewness, kurtosis,
          n_outliers
    """
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    return {
        "mean": round(series.mean(), 3),
        "median": round(series.median(), 3),
        "std": round(series.std(), 3),
        "min": round(series.min(), 3),
        "max": round(series.max(), 3),
        "q1": round(q1, 3),
        "q3": round(q3, 3),
        "iqr": round(q3 - q1, 3),
        "skewness": round(series.skew(), 3),
        "kurtosis": round(series.kurtosis(), 3),
        "n_outliers": count_outliers(series),
    }


def top_correlated_pairs(df, columns, n=5):
    """
    Return the top-n most correlated variable pairs from a correlation matrix.

    Parameters
    ----------
    df : pd.DataFrame
    columns : list[str]
        Numeric columns to include.
    n : int
        Number of pairs to return.

    Returns
    -------
    pd.DataFrame
        Columns: ['Variable A', 'Variable B', 'Pearson r']
    """
    corr = df[columns].corr()
    mask = np.triu(np.ones(corr.shape), k=1).astype(bool)
    pairs = (
        corr.where(mask)
        .stack()
        .reset_index()
        .rename(
            columns={"level_0": "Variable A", "level_1": "Variable B", 0: "Pearson r"}
        )
    )
    pairs["abs_r"] = pairs["Pearson r"].abs()
    return (
        pairs.sort_values("abs_r", ascending=False)
        .drop(columns="abs_r")
        .head(n)
        .reset_index(drop=True)
    )
