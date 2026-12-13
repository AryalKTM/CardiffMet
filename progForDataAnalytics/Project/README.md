# Hypertension Data Analysis App (CMP7005 / PFDA - PRAC1)

Streamlit application for exploring lifestyle, anthropometric, sleep, and physical activity factors associated with hypertension in the processed dataset (`data/cleaned_hypertension_data.csv`, n = 5,000).

## Application Structure

- `app.py`: Entry point configuring page layout, startup educational disclaimer dialog, sidebar population filters, and top-level `st.tabs` (`Data Overview`, `Interactive Exploration`, `EDA`) bound to URL query parameters.
- `utils/data_loader.py` & `utils/cleaning.py`: Cached data loading and preprocessing.
- `utils/overview.py`: Dataset KPIs, preview, schema summary, and baseline charts.
- `utils/exploration.py` & `utils/stats.py`: Univariate, bivariate, and multivariate interactive charts and summary statistics.
- `utils/eda.py`, `utils/eda_helpers.py`, `utils/eda_q1.py` – `utils/eda_q4.py`: Structured EDA section answering four research questions with aggregated hypertension rates, 95% Wilson confidence intervals, and sample-size (`n < 30`) reliability checks.

## EDA Tab & Navigation

The **EDA** tab opens a 2x2 grid of clickable question cards (`Q1`–`Q4`), each displaying the question title, summary, and live headline statistic computed from the active cohort. Selecting a card routes to that question's dedicated page using `st.session_state` and URL query parameters (`?section=EDA&eda_q=q1`..`q4`) so the selected view persists across browser reloads. Each question page includes **Back to EDA overview** controls at the top and bottom.

## Data Validation & Variable Definitions

### Shared Rules (`utils/eda_helpers.py`)
- **Outcome validation**: Checks 100% agreement between `Hypertension` (`"Yes"`/`"No"`) and `HTN` (`1`/`0`), using `HTN` (`0`/`1`) as the binary outcome.
- **Outcome-derived exclusions**: `Systolic_BP_mmHg`, `Diastolic_BP_mmHg`, `BP_Category`, `Pulse_Pressure`, and `Mean_Arterial_Pressure` are excluded as explanatory predictors in EDA analyses.
- **Implausible-value & missingness handling**: Rows missing the outcome or required EDA fields, or outside plausible physiological bounds (`Sleep_Hours` < 2 or > 16, `BMI` < 12 or > 70, `Waist_Circumference_cm` < 40 or > 200, `Age` < 18 or > 110), are excluded via `clean_eda_data()`, and the exact excluded counts are shown on every EDA page.
- **Aggregates & uncertainty**: All EDA charts display aggregated hypertension rates (%) with 95% Wilson score confidence intervals; subgroups with `n < 30` are visually flagged as unreliable.

### Question-Specific Definitions
- **Q1 — Lifestyle Risk Factor Count (`utils/eda_q1.py`)**:
  - `heavy_alcohol`: `Alcohol_Consumption == "Heavy"` (top category of `None < Occasional < Moderate < Heavy`)
  - `current_smoker`: `Smoking_Status == "Current"`
  - `unhealthy_bmi`: `BMI < 18.5` or `BMI >= 25` (equivalent to `BMI_Group != "Healthy"`)
  - `risk_count`: `heavy_alcohol + current_smoker + unhealthy_bmi` (`0` to `3`), with optional faceting by `Age_Group` and an 8-combination heatmap.
- **Q2 — BMI vs Waist Circumference (`utils/eda_q2.py`)**:
  - 2D hexagonal binned joint density by `Gender` with OLS trendlines, Pearson `r`, and Spearman `rho`.
  - `Waist_Tertile` (`Low Waist (T1)`, `Mid Waist (T2)`, `High Waist (T3)`) computed within each `Gender` and crossed with `BMI_Group` (`Underweight`, `Healthy`, `Overweight`, `Obese`).
  - Correlation matrix and multivariable Variance Inflation Factors (VIF) across continuous non-outcome predictors (`Age`, `BMI`, `Waist_Circumference_cm`, `Sleep_Hours`, `Creatinine_mg_dL`, `Fasting_Glucose_mg_dL`, `Cholesterol_mg_dL`).
- **Q3 — U-Shaped Sleep Association (`utils/eda_q3.py`)**:
  - `sleep_category`: `Short (<6 h)`, `Borderline (6-<7 h)` (bridges the gap between `<6` and `7-9`), `Normal (7-9 h)` (reference), and `Long (>9 h)`.
  - Includes 1-hour binned rates with a pure-numpy LOWESS curve, risk-ratio forest plot (95% Katz log-scale CIs vs `Normal (7-9 h)`), and `Age_Group`-stratified curves.
- **Q4 — Physical Activity x Risk Profile (`utils/eda_q4.py`)**:
  - `risk_profile`: `Low (0-1)` vs `High (2-3)` from `risk_count`.
  - `activity_binary`: `Active` (`Physical_Activity == "Active"`) vs `Sedentary` (`Physical_Activity == "Sedentary"`), with `Light` and `Moderate` reported separately in an expandable full-level table.
  - Highlights the focal comparison (`High (2-3) Active` vs `Low (0-1) Sedentary`), interaction slopes, 2x2 rate/`n` heatmap, and sample-size adequacy check.

## Running the App

```bash
cd Project
pip install -r requirements.txt
streamlit run app.py
```
