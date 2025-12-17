import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge, SGDRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.feature_selection import mutual_info_regression
from lightgbm import LGBMRegressor
import math

# Set random seed for reproducibility
np.random.seed(123)

# read in data
df = pd.read_csv("data/wtbdata_245days.csv")

# Configure the datetime column
start_date = pd.to_datetime('2022-01-01')
df['Tmstamp'] = df['Tmstamp'].astype(str) + ":00"
df['Timestamp'] = start_date + pd.to_timedelta(df['Day'] - 1, unit='D') + pd.to_timedelta(df['Tmstamp'])
df = df.drop(columns=['Day', 'Tmstamp'])

# sort by the turbine and timestampe
df = df.set_index(['TurbID', 'Timestamp']).sort_index()
df.info()

############### Checking on Data Quality ###############
# confirm number of turbines
print("Unique turbines:", df.index.get_level_values('TurbID').nunique())
display(df.groupby(level='TurbID').size().describe())

# decent presence of NA values
display(df.isna().sum())

# take a deeper look at the missing values
na_rows = df[df.isna().any(axis=1)]
print(na_rows.index.get_level_values('Timestamp').unique())

############### explore the response variable and features ################
# view the features by checking distributions
print("Checking Distributions of Independent Variables...")
num_vars = ['Wspd','Wdir','Etmp','Itmp','Ndir','Pab1','Pab2','Pab3','Prtv']
df[num_vars].hist(bins=20, figsize=(10,6), layout=(3,3))
plt.tight_layout()
plt.show()

# check for outliers
print("Checking for outliers...")
df[num_vars].plot(kind='box', subplots=True, sharey=False, figsize=(10,6), layout=(2,5))
plt.suptitle('Boxplots of Independent Variables')
plt.show()

# get an idea of the average wind turbine power over time
sample_turbines = df.index.get_level_values('TurbID').unique()[:5]

for time in sample_turbines:
    df.loc[time]['Patv'].resample('1D').mean().plot(figsize=(10,4), title=f"Daily Avg Power Output of Sample Turbines")

# get an idea of daily average wind turbine power rate
df_reset = df.reset_index()
df_reset['hour'] = df_reset['Timestamp'].dt.hour

hourly_pattern = df_reset.groupby(['hour'], as_index=False)['Patv'].mean()
hourly_pattern.plot(x='hour', y='Patv', kind='line', figsize=(8,4), title='Average Hourly Power Output')

# correlation matrix between the response and independent variables 
corr = df.corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap='coolwarm', vmin=-1, vmax=1)
plt.title("Feature Correlation Matrix")
plt.show()

############### Feature Cleaning ################
# reduce the outliers in temp to median value
median_etemp = df['Etmp'].median()
medain_itemp = df['Itmp'].median()
df.loc[(df['Etmp'] > 55) | (df['Etmp'] < -20), 'Etmp'] = median_etemp
df.loc[(df['Itmp'] > 75) | (df['Itmp'] < -40), 'Itmp'] = medain_itemp

# handle NaN rows using linear interpolation
df = df.interpolate(method='linear')
df.iloc[0] = df.iloc[0].fillna(df.iloc[1])
# print(df.isna().sum())

# create lag features
df = df.reset_index()
lags = [1,2,3,6,12,24]
for lag in lags:
    df[f'Patv_lag{lag}'] = df.groupby('TurbID')['Patv'].shift(lag)
    for var in num_vars:
        df[f'{var}_lag{lag}'] = df.groupby('TurbID')[var].shift(lag)

# create forecast active power variables
forecasts = [6,12,24]
for f in forecasts:
    df[f'Patv_forecast_{round(f/6)}hour'] = df.groupby('TurbID')['Patv'].shift(-f)

# drop na values created from lag and forecast variables
df = df.dropna()
print(df.isna().sum())

# create month and hour variables
df['Hour'] = df['Timestamp'].dt.hour
df['Month'] = df['Timestamp'].dt.month
df['Day'] = df['Timestamp'].dt.day

# configure the final X matrix and y vectors
non_features = ['TurbID', 'Timestamp', 'Patv_forecast_1hour', 'Patv_forecast_2hour', 'Patv_forecast_4hour', 'index', 'level_0']
X = df.loc[:, ~df.columns.isin(non_features)]
y_1h = df['Patv_forecast_1hour']
y_2h = df['Patv_forecast_2hour']
y_4h = df['Patv_forecast_4hour']

# create timestamp index just in case
timestamp = df[['TurbID', 'Timestamp']]

# find the cutoff date for 70% of data
cutoff_time_front = df['Timestamp'].quantile(0.5)
cutoff_time_back = df['Timestamp'].quantile(0.6)
train_mask = df['Timestamp'] <= cutoff_time_front
test_mask = (df['Timestamp'] > cutoff_time_front) & (df['Timestamp'] <= cutoff_time_back)

# set up train and test datasets
X_train, y_1h_train, y_2h_train, y_4h_train  = X[train_mask], y_1h[train_mask], y_2h[train_mask], y_4h[train_mask]
X_test, y_1h_test, y_2h_test, y_4h_test  = X[test_mask], y_1h[test_mask], y_2h[test_mask], y_4h[test_mask]

print(X_train.shape)
print(y_1h_train.shape)
print(X_test.shape)
print(y_1h_test.shape)

##################### Variable Relationships #####################
mi_1h = mutual_info_regression(X_train, y_1h_train)
mi_1h_series = pd.Series(mi_1h, index=X_train.columns)
mi_2h = mutual_info_regression(X_train, y_2h_train)
mi_2h_series = pd.Series(mi_2h, index=X_train.columns)
mi_4h = mutual_info_regression(X_train, y_4h_train)
mi_4h_series = pd.Series(mi_4h, index=X_train.columns)

# Determine which lag features to include
mi_df = pd.concat([mi_1h_series, mi_2h_series, mi_4h_series], axis=1).sort_values(0, ascending=False)
mi_df.to_excel('mutual_info.xlsx')

# limit to just the lag features
lag_columns = [col for col in df.columns if 'lag' in col]
mi_df_lag = mi_df[mi_df.index.str.contains('lag', na=False)]
print(mi_df_lag.shape)

# visualize the Lag Features Mutual Information
plt.figure(figsize=(12,6))
plt.plot(mi_df_lag[0], label='1 Hour Forecast')
plt.plot(mi_df_lag[1], label='2 Hour Forecast')
plt.plot(mi_df_lag[2], label='4 Hour Forecast')
plt.xlabel('Lag Features')
plt.ylabel('Mutual Information')
plt.title('Lag Feature Mutual Information by Active Power Forecast')
plt.tick_params(axis='x', labelrotation=65, labelsize=9)
plt.legend()
plt.grid(color = 'gray', linestyle = '--', alpha = 0.2)
plt.tight_layout()
plt.show()

# remove lag features
features_mask_24 = [col for col in X.columns if 'lag24' in col] # remove 4 hour lags
features_mask_Pab1_lag = [col for col in X.columns if 'Pab1_lag' in col] # remove Pab1 lags
features_mask_Pab2_lag = [col for col in X.columns if 'Pab2_lag' in col] # remove Pab2 lags
features_mask_Pab3_lag = [col for col in X.columns if 'Pab3_lag' in col] # remove Pab3 lags
features_mask_Ndir_lag = [col for col in X.columns if 'Ndir_lag' in col] # remove Ndir lags
features_mask_Wdir_lag = [col for col in X.columns if 'Wdir_lag' in col] # remove Wdir lags
features_mask_Etmp = [col for col in X.columns if 'Etmp' in col] # remove Etmp Columns
features_mask_Itmp = [col for col in X.columns if 'Itmp' in col] # remove ITMP Columns
remove_features = features_mask_24 + features_mask_Pab1_lag + features_mask_Pab2_lag + features_mask_Pab3_lag + features_mask_Ndir_lag + features_mask_Wdir_lag + features_mask_Etmp + features_mask_Itmp
X = X.loc[:, ~X.columns.isin(remove_features)]
X = X.drop(columns=['Month'], axis=1)

####################### Explore Additional Relationships #######################
sample_idx = X_train.sample(frac=0.02, random_state=123).index
X_sample = X_train.loc[sample_idx]
y_1h_sample = y_1h_train.loc[sample_idx]
y_2h_sample = y_2h_train.loc[sample_idx]
y_4h_sample = y_4h_train.loc[sample_idx]

# Windspeed
fig, axes = plt.subplots(1,3,figsize=(10,4))
axes[0].scatter(x=X_sample['Wspd'], y=y_1h_sample, s=.2, color='blue')
axes[0].set_xlabel('Windspeed')
axes[0].set_ylabel('1-Hour Active Power')
axes[0].set_title('Windspeed vs. 1-Hour AP')

axes[1].scatter(x=X_sample['Wspd'], y=y_2h_sample, s=.2, color='green')
axes[1].set_xlabel('Windspeed')
axes[1].set_ylabel('2-Hour Active Power')
axes[1].set_title('Windspeed vs. 2-Hour AP')

axes[2].scatter(x=X_sample['Wspd'], y=y_4h_sample, s=.2, color='red')
axes[2].set_xlabel('Windspeed')
axes[2].set_ylabel('4-Hour Active Power')
axes[2].set_title('Windspeed vs. 4-Hour AP')
plt.tight_layout()
plt.show()

# Active Power
fig, axes = plt.subplots(1,3,figsize=(10,4))
axes[0].scatter(x=X_sample['Patv'], y=y_1h_sample, s=.2, color='blue')
axes[0].set_xlabel('Current Active Power')
axes[0].set_ylabel('1-Hour Active Power')
axes[0].set_title('Active Power vs. 1-Hour AP')

axes[1].scatter(x=X_sample['Patv'], y=y_2h_sample, s=.2, color='green')
axes[1].set_xlabel('Current Active Power')
axes[1].set_ylabel('2-Hour Active Power')
axes[1].set_title('Active Power vs. 2-Hour AP')

axes[2].scatter(x=X_sample['Patv'], y=y_4h_sample, s=.2, color='red')
axes[2].set_xlabel('Current Active Power')
axes[2].set_ylabel('4-Hour Active Power')
axes[2].set_title('Active Power vs. 4-Hour AP')
plt.tight_layout()
plt.show()

# set up results from training data
y_preds = {}
test_results_1h = {}
test_results_2h = {}
test_results_4h = {}
feature_importance_1h = {}
feature_importance_2h = {}
feature_importance_4h = {}

############## Pre-processors ##############
tscv = TimeSeriesSplit(n_splits=5)

numeric_transformer = Pipeline(steps=[
    ('scaler', StandardScaler())
])

preprocessor = ColumnTransformer(transformers=[
    ('num', numeric_transformer,  list(X.columns))
])

############## Model Pipelines ###############
pipe_ridge = Pipeline(steps=[
    ('pre', preprocessor),
    ('model', SGDRegressor(loss='squared_error', penalty='l2'))
])

pipe_knn = Pipeline(steps=[
    ("preprocess", preprocessor),
    ("pca", PCA(n_components=.9, random_state=123)), # runs PCA first
    ("model", KNeighborsRegressor())
])

pipe_rf = Pipeline(steps=[
    ('model', LGBMRegressor(boosting_type='rf', subsample=.8, colsample_bytree=0.8, n_estimators=300))
])

pipe_gb = Pipeline(steps=[
    ('model', HistGradientBoostingRegressor())
])

# set up hyperparameters
param_grids = {
    "Ridge Regression": {
        "model__alpha": [0.1, 1.0, 10]
    },
    "KNN": {
        "model__n_neighbors": [3, 5, 7, 9, 11, 13, 15]
    },
    "Random Forest": {
        'model__learning_rate': [0.01, 0.05, 0.1],
        'model__num_leaves': [31, 64, 127]
    },
    "Gradient Boosting": {
        'model__learning_rate': [0.01, 0.05, 0.1],
        'model__max_leaf_nodes': [15, 31, 63, 127],
    }
}

# configure final pipelines
pipelines = {
    "Ridge Regression": pipe_ridge,
    "KNN": pipe_knn,
    "Random Forest": pipe_rf,
    "Gradient Boosting": pipe_gb
}

# set up metrics
def rmse(y_true, y_pred):
    return math.sqrt(mean_squared_error(y_true, y_pred))

def mape(y_true, y_pred):
    # avoid divide by zero; compute only where y_true != 0
    mask = y_true != 0
    return (np.abs((y_true[mask] - y_pred[mask]) / y_true[mask]).mean())*100

# loop through pipelines
for name, pipe in pipelines.items():
    print(f"Running {name}")
    # fit the model and make predictions
    grid = GridSearchCV(pipe, param_grids[name], cv=tscv, scoring="neg_root_mean_squared_error", n_jobs=-1)
    grid.fit(X_train, y_1h_train)
    y_pred = grid.best_estimator_.predict(X_test)

    # capture y_preds
    y_preds[f'{name}_1h'] = y_pred

    # capture RMSE, MAE, MP on predictions
    rm = rmse(y_1h_test, y_pred)
    ma = mean_absolute_error(y_1h_test, y_pred)
    mp = mape(y_1h_test.to_numpy(), y_pred)
    test_results_1h[name] = {'rmse': rm, 'mae': ma, 'mape': mp}

    # capture feature importance
    if name == 'Ridge Regression':
        sgd_step = grid.best_estimator_.named_steps['model']
        coef = sgd_step.coef_
        feature_importance_1h[name] = {'Feature': X.columns, 'Coefficient': coef}
    elif name == 'Random Forest':
        best_model = grid.best_estimator_
        feature_importance_1h[name] = {'Feature': X.columns, 'Importance': best_model.named_steps['model'].feature_importances_}
    elif name == 'Gradient Boosting':
        print(f'Running Permutation Importance')
        result = permutation_importance(estimator=grid.best_estimator_, X=X_test, y=y_1h_test, n_repeats=10, random_state=42, n_jobs=-1, scoring='neg_root_mean_squared_error' )
        feature_importance_1h[name] = {'Feature': X.columns, 'Importance': result.importances_mean} 


    print(f"{name} rmse: {rm}")
    print("Best params:", grid.best_params_)
    print('-' * 60)

################## 2-Hour Forecasts ##################
# loop through pipelines
for name, pipe, in pipelines.items():
    print(f"Running {name}")
    # fit the model and make predictions
    grid = GridSearchCV(pipe, param_grids[name], cv=tscv, scoring="neg_root_mean_squared_error", n_jobs=-1)
    grid.fit(X_train, y_2h_train)
    y_pred = grid.best_estimator_.predict(X_test)

     # capture y_preds
    y_preds[f'{name}_2h'] = y_pred

    # capture RMSE, MAE, MP on predictions
    rm_2 = rmse(y_2h_test, y_pred)
    ma_2 = mean_absolute_error(y_2h_test, y_pred)
    mp_2 = mape(y_2h_test.to_numpy(), y_pred)
    test_results_2h[name] = {'rmse': rm_2, 'mae': ma_2, 'mape': mp_2}

    # capture feature importance
    if name == 'Ridge Regression':
        sgd_step = grid.best_estimator_.named_steps['model']
        coef = sgd_step.coef_
        feature_importance_2h[name] = {'Feature': X.columns, 'Coefficient': coef}
    elif name == 'Random Forest':
        importances = grid.best_estimator_.named_steps['model'].feature_importances_
        feature_importance_2h[name] = {'Feature': X.columns, 'Importance': importances}
    elif name == 'Gradient Boosting':
        print(f'Running Permutation Importance')
        result = permutation_importance(estimator=grid.best_estimator_, X=X_test, y=y_2h_test, n_repeats=10, random_state=42, n_jobs=-1, scoring='neg_root_mean_squared_error' )
        feature_importance_2h[name] = {'Feature': X.columns, 'Importance': result.importances_mean} 


    print(f"{name} rmse: {rm_2}")
    print("Best params:", grid.best_params_)
    print('-' * 60)

################## 4-Hour Forecasts ##################
# loop through pipelines
for name, pipe, in pipelines.items():
    print(f"Running {name}")
    # fit the model and make predictions
    grid = GridSearchCV(pipe, param_grids[name], cv=tscv, scoring="neg_root_mean_squared_error", n_jobs=-1)
    grid.fit(X_train, y_4h_train)
    y_pred = grid.best_estimator_.predict(X_test)

     # capture y_preds
    y_preds[f'{name}_4h'] = y_pred

    # capture RMSE, MAE, MP on predictions
    rm_4 = rmse(y_4h_test, y_pred)
    ma_4 = mean_absolute_error(y_4h_test, y_pred)
    mp_4 = mape(y_4h_test.to_numpy(), y_pred)
    test_results_4h[name] = {'rmse': rm_4, 'mae': ma_4, 'mape': mp_4}

    # capture feature importance
    if name == 'Ridge Regression':
        sgd_step = grid.best_estimator_.named_steps['model']
        coef = sgd_step.coef_
        feature_importance_4h[name] = {'Feature': X.columns, 'Coefficient': coef}
    elif name == 'Random Forest':
        importances = grid.best_estimator_.named_steps['model'].feature_importances_
        feature_importance_4h[name] = {'Feature': X.columns, 'Importance': importances}
    elif name == 'Gradient Boosting':
        print(f'Running Permutation Importance')
        result = permutation_importance(estimator=grid.best_estimator_, X=X_test, y=y_4h_test, n_repeats=10, random_state=42, n_jobs=-1, scoring='neg_root_mean_squared_error' )
        feature_importance_4h[name] = {'Feature': X.columns, 'Importance': result.importances_mean} 


    print(f"{name} rmse: {rm_4}")
    print("Best params:", grid.best_params_)
    print('-' * 60)

################ Plot Ridge Regression Coefficients ################
# take a look at the ridge regression coefficients
c_1h = pd.DataFrame(feature_importance_1h['Ridge Regression']).sort_values('Coefficient', key=abs, ascending=False)
c_2h = pd.DataFrame(feature_importance_2h['Ridge Regression']).sort_values('Coefficient', key=abs, ascending=False)
c_4h = pd.DataFrame(feature_importance_4h['Ridge Regression']).sort_values('Coefficient', key=abs, ascending=False)

r_merged = pd.merge(c_1h, c_2h, on='Feature', how='inner', suffixes=('_1h', '_2h'))
r_merged_final = pd.merge(r_merged, c_4h, on='Feature', how='inner')
r_merged_final = r_merged_final.rename(columns={'Coefficient_1h':'1-Hour Coefficients', 'Coefficient_2h':'2-Hour Coefficients', 'Coefficient':'4-Hour Coefficients'})
display(r_merged_final)

# set up plots
fig, axes = plt.subplots(1,3,figsize=(10,4), sharex=True,)
sns.barplot(x='Coefficient', y='Feature', data=c_1h.head(10), ax=axes[0])
axes[0].set_xlabel('')
axes[0].set_ylabel('')
axes[0].set_title('1-hour Forecast')

sns.barplot(x='Coefficient', y='Feature', data=c_2h.head(10), ax=axes[1])
axes[1].set_xlabel('')
axes[1].set_ylabel('')
axes[1].set_title('2-hour Forecast')

sns.barplot(x='Coefficient', y='Feature', data=c_4h.head(10), ax=axes[2])
axes[2].set_xlabel('')
axes[2].set_ylabel('')
axes[2].set_title('4-hour Forecast')

fig.supxlabel('Standardized Coefficients')
fig.supylabel('Features')
fig.suptitle('Ridge Regression Top Model Coefficients by Forecast')
plt.tight_layout()
plt.show()

################ Plot Gradient Boosting Feature Importance ################
gb_features_1h = pd.DataFrame(feature_importance_1h['Gradient Boosting']).sort_values('Importance', ascending=False)
gb_features_2h = pd.DataFrame(feature_importance_2h['Gradient Boosting']).sort_values('Importance', ascending=False)
gb_features_4h = pd.DataFrame(feature_importance_4h['Gradient Boosting']).sort_values('Importance', ascending=False)
fi_1h = gb_features_1h.head(10)  # top 10 features
fi_2h = gb_features_2h.head(10)  # top 10 features
fi_4h = gb_features_4h.head(10)  # top 10 features

gb_merged = pd.merge(gb_features_1h, gb_features_2h, on='Feature', how='inner', suffixes=('_1h', '_2h'))
gb_merged_final = pd.merge(gb_merged, gb_features_4h, on='Feature', how='inner')
gb_merged_final = gb_merged_final.rename(columns={'Importance_1h':'1-Hour Features', 'Importance_2h':'2-Hour Features', 'Importance':'4-Hour Features'})
display(gb_merged_final)


# plot the feature importances
fig, axes = plt.subplots(1,3,figsize=(10,4), sharex=True)
sns.barplot(x='Importance', y='Feature', data=fi_1h, ax=axes[0])
axes[0].set_xlabel('')
axes[0].set_ylabel('')
axes[0].set_title('1-hour Forecast')

sns.barplot(x='Importance', y='Feature', data=fi_2h, ax=axes[1])
axes[1].set_xlabel('')
axes[1].set_ylabel('')
axes[1].set_title('2-hour Forecast')

sns.barplot(x='Importance', y='Feature', data=fi_4h, ax=axes[2])
axes[2].set_xlabel('')
axes[2].set_ylabel('')
axes[2].set_title('4-hour Forecast')

fig.supxlabel('Importance Scores')
fig.supylabel('Features')
fig.suptitle('Top Gradient Boosting Feature Importances by Forecast')
plt.tight_layout()
plt.show()

################ Plot Random Forest Feature Importances ################
# take a look at the random forest importances
rf_1h = pd.DataFrame(feature_importance_1h['Random Forest']).sort_values('Importance', key=abs, ascending=False)
rf_2h = pd.DataFrame(feature_importance_2h['Random Forest']).sort_values('Importance', key=abs, ascending=False)
rf_4h = pd.DataFrame(feature_importance_4h['Random Forest']).sort_values('Importance', key=abs, ascending=False)

rf_merged = pd.merge(rf_1h, rf_2h, on='Feature', how='inner', suffixes=('_1h', '_2h'))
rf_merged_final = pd.merge(rf_merged, rf_4h, on='Feature', how='inner')
rf_merged_final = r_merged_final.rename(columns={'Importance_1h':'1-Hour Features', 'Importance_2h':'2-Hour Features', 'Importance':'4-Hour Features'})
display(rf_merged_final)

# set up plots
fig, axes = plt.subplots(1,3,figsize=(10,4), sharex=True)
sns.barplot(x='Importance', y='Feature', data=rf_1h.head(10), ax=axes[0])
axes[0].set_xlabel('')
axes[0].set_ylabel('')
axes[0].set_title('1-hour Forecast')

sns.barplot(x='Importance', y='Feature', data=rf_2h.head(10), ax=axes[1])
axes[1].set_xlabel('')
axes[1].set_ylabel('')
axes[1].set_title('2-hour Forecast')

sns.barplot(x='Importance', y='Feature', data=rf_4h.head(10), ax=axes[2])
axes[2].set_xlabel('')
axes[2].set_ylabel('')
axes[2].set_title('4-hour Forecast')

fig.supxlabel('Importance Scores')
fig.supylabel('Featured')
fig.suptitle('Top Random Forest Feature Importances by Forecast')
plt.tight_layout()
plt.show()

################ Plot Final Metric Scores Decay ################
df_metrics_1 = pd.DataFrame(test_results_1h).T
df_metrics_2 = pd.DataFrame(test_results_2h).T
df_metrics_4 = pd.DataFrame(test_results_4h).T
combined_metrics = pd.concat([df_metrics_1,df_metrics_2,df_metrics_4], keys = ['1-Hour','2-Hour','4-Hour'])
combined_final = combined_metrics.reset_index().rename(columns={'level_0': 'Hour Forecast', 'level_1': 'Model'})
df_melted = combined_final.melt(
    id_vars=['Hour Forecast', 'Model'],
    var_name='Metric',
    value_name='Value'
)
display(combined_final)

# plot graphs for each of the metrics
fig, axes = plt.subplots(1,3,figsize=(12,6))
df_1 = df_melted[df_melted['Metric'] == 'rmse']
sns.lineplot(x='Hour Forecast', y='Value', hue='Model', data=df_1, ax=axes[0])
axes[0].set_xlabel('')
axes[0].set_ylabel('')
axes[0].set_title('RMSE Values')

df_2 = df_melted[df_melted['Metric'] == 'mae']
sns.lineplot(x='Hour Forecast', y='Value', hue='Model', data=df_2, ax=axes[1])
axes[1].set_xlabel('')
axes[1].set_ylabel('')
axes[1].set_title('MAE Values')

df_3 = df_melted[df_melted['Metric'] == 'mape']
sns.lineplot(x='Hour Forecast', y='Value', hue='Model', data=df_3, ax=axes[2])
axes[2].set_xlabel('')
axes[2].set_ylabel('')
axes[2].set_title('MAPE Values')

fig.supxlabel('Hour Forecast')
fig.supylabel('Metric Value')
fig.suptitle('Test Model Perfomance Metrics Forecast Decay')
plt.tight_layout()
plt.show()