# Wind Turbine Power Forecasting

A machine learning project for predicting active power output of wind turbines using time series data and various regression models.

## Project Overview

This project implements and compares multiple machine learning models to forecast wind turbine active power output at three different time horizons:
- 1-hour ahead forecast
- 2-hour ahead forecast
- 4-hour ahead forecast

The analysis uses data from 134 wind turbines collected over 245 days (January 1, 2022 - September 2, 2022), with measurements recorded every 10 minutes.

## Dataset

The dataset (`wtbdata_245days.csv`) contains approximately 4.7 million observations with the following features:

**Input Features:**
- `Wspd` - Wind speed (m/s)
- `Wdir` - Wind direction (degrees)
- `Etmp` - External temperature (Celsius)
- `Itmp` - Internal nacelle temperature (Celsius)
- `Ndir` - Nacelle direction/yaw angle (degrees)
- `Pab1`, `Pab2`, `Pab3` - Pitch angles of blades 1, 2, and 3 (degrees)
- `Prtv` - Reactive power (kW)

**Target Variable:**
- `Patv` - Active power output (kW)

## Methodology

### Data Preprocessing
- Outlier handling for temperature readings
- Linear interpolation for missing values
- Feature engineering: lag features (1, 2, 3, 6, 12 timesteps)
- Temporal features: hour and day of month
- Feature selection using mutual information regression

### Models Evaluated
1. **Ridge Regression** - Linear model with L2 regularization
2. **K-Nearest Neighbors (KNN)** - With PCA dimensionality reduction
3. **Random Forest** - LightGBM implementation
4. **Gradient Boosting** - Histogram-based gradient boosting

### Evaluation Metrics
- Root Mean Squared Error (RMSE)
- Mean Absolute Error (MAE)
- Mean Absolute Percentage Error (MAPE)

### Cross-Validation
Time Series Cross-Validation with 5 splits to preserve temporal ordering

## Results

Models were evaluated on held-out test data. Gradient Boosting generally achieved the best performance across forecast horizons, with performance degrading as forecast horizon increased from 1 to 4 hours.

## Project Structure

```
.
├── README.md                           # Project documentation
├── final_project.ipynb                 # Main Jupyter notebook with full analysis
├── final.py                            # Python script version of analysis
├── data/
│   └── wtbdata_245days.csv            # Wind turbine dataset
├── Final Project.pdf                   # Full project report
├── Midterm Project Report.pdf          # Midterm progress report
└── Project Proposal.pdf                # Initial project proposal
```

## Requirements

- Python 3.x
- pandas
- numpy
- scikit-learn
- matplotlib
- seaborn
- lightgbm

## Usage

To run the analysis:

```python
jupyter notebook final_project.ipynb
```

Or execute the Python script:

```python
python final.py
```

## Course Information

**Course:** ISYE 7406 - Data Mining and Statistical Learning
**Project Type:** Final Project
**Date:** Fall 2022

## License

This project was completed as academic coursework.
