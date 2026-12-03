# Hypertension Risk Analytics App (CMP7005 - PRAC1)

Streamlit application for exploring demographic, lifestyle, anthropometric, and clinical patterns associated with hypertension in the clinic dataset (`data/cleaned_hypertension_data.csv`, n = 5,000).

## Application Structure

- `app.py`: Main Streamlit entry point with startup educational disclaimer, sidebar population filters (`Age`, `Gender`, `BP_Category`, `Smoking_Status`), and three tabs (`Data Overview`, `Explore Patterns`, `EDA`).
- `utils/data_loader.py` & `utils/cleaning.py`: Cached data loading and preprocessing.
- `utils/stats.py`: Helper functions for category ordering, readable labels, correlations, and summary statistics.
- `utils/overview.py`: **Data Overview** — population KPIs, blood pressure category distribution, hypertension rates by age group and BMI group, gender BP breakdown, and preprocessing notes.
- `utils/exploration.py`: **Explore Patterns** — interactive views for single risk factor rates, clinical measurement box plots, and two-factor comparisons & correlation heatmap.
- `utils/eda.py`: **EDA** — simple Q1–Q4 question pages (lifestyle risk count, BMI vs waist circumference, sleep duration, and physical activity × risk profile) with clear charts and plain-English interpretations.

## Running the App

```bash
cd Project
pip install -r requirements.txt
streamlit run app.py
```
