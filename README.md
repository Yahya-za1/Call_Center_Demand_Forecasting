# Call Center Demand Forecasting

A machine learning project that uses historical call center data to forecast daily incoming call volumes and support workforce planning.

## Project Overview

This project applies supervised machine learning regression techniques to historical call volume data to identify demand patterns and predict future incoming calls. The goal is to help call centers anticipate busy periods and make better staffing decisions.

**Note:** The dataset does not include staffing information, so the project focuses on demand forecasting rather than direct understaffing prediction.

## Dataset

- **Source:** Intuit Data Science Initiative
- **Records:** 1,247 daily observations
- **Date Range:** January 2022 – May 2025
- **Target Variable:** Incoming Calls
- **Forecasting Goal:** Predict daily call volume for the upcoming seven days.

## Project Workflow

| Notebook | Description |
|---|---|
| `01_Data_Preprocessing.ipynb` | Data cleaning and preparation |
| `02_Exploratory_Data_Analysis.ipynb` | Demand trends and pattern analysis |
| `03_Feature_Engineering.ipynb` | Calendar, lag, and rolling features |
| `04_Model_Training_&_Evaluation.ipynb` | Model training and evaluation |
| `05_Model_Optimization.ipynb` | Hyperparameter tuning and model comparison |

## Machine Learning Models

- Linear Regression
- Random Forest Regressor
- Gradient Boosting Regressor
- Ridge and Lasso Regression

Models were evaluated using an 80/20 chronological train-test split and five-fold `TimeSeriesSplit` cross-validation.

## Results

**Best Performing Model: Gradient Boosting Regressor**

| Metric | Result |
|---|---:|
| MAE | 55.31 |
| RMSE | 86.70 |
| R² | 0.4737 |

Feature importance analysis identified previous-day call volume (`Lag_1`) as the most influential forecasting feature.

## Technologies

Python · Pandas · NumPy · Scikit-learn · Matplotlib · GridSearchCV · Jupyter Notebook · Google Colab · Git

## Future Improvements

- Incorporate staffing data for understaffing risk prediction.
- Include holidays, weather, and other external factors.
- Improve forecasting accuracy during high-demand periods.
- Retrain models as new data becomes available.

## Project Status

**Completed – Project 1**
