import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, RandomizedSearchCV, cross_val_score
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.inspection import permutation_importance

from xgboost import XGBRegressor

sns.set_style('darkgrid')

import warnings
warnings.filterwarnings('ignore')

# ---------------------------
# Load data
# ---------------------------
df = pd.read_csv('data.csv')

# 🔴 FIX: force numeric where possible (prevents 'Seattle' error)
for col in df.columns:
    try:
        df[col] = pd.to_numeric(df[col])
    except:
        pass

# ---------------------------
# Basic cleaning
# ---------------------------
df.drop(columns=['date', 'country', 'street'], inplace=True, errors='ignore')

# Remove invalid rows
df = df[df['price'] != 0]

# Fix zeros
df.loc[df['bedrooms'] == 0, 'bedrooms'] = np.nan
df.loc[df['bathrooms'] == 0, 'bathrooms'] = np.nan

# ---------------------------
# 📊 GRAPH 1: Price distribution
# ---------------------------
plt.figure(figsize=(8,5))
sns.histplot(df['price'], bins=50)
plt.title('Price Distribution')
plt.xlabel('Price')
plt.ylabel('Count')
plt.show()

# ---------------------------
# 📦 GRAPH 2: Boxplot
# ---------------------------
plt.figure(figsize=(6,4))
sns.boxplot(x=df['price'])
plt.title('Price Boxplot')
plt.show()

# Feature engineering
df['Age'] = 2026 - df['yr_built']
df.drop(columns=['yr_built'], inplace=True)

df['is_renovated'] = df['yr_renovated'].apply(lambda x: 1 if x > 0 else 0)
df.drop(columns=['yr_renovated'], inplace=True)

# ---------------------------
# Split
# ---------------------------
X = df.drop(columns=['price'])
y = np.log1p(df['price'])  # safer log

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, shuffle=True
)

# Fix index alignment
y_train = y_train.reset_index(drop=True)
y_test = y_test.reset_index(drop=True)

# ---------------------------
# Column types
# ---------------------------
# 🔴 FIX: robust dtype detection
num_col = X_train.select_dtypes(include=np.number).columns.tolist()
cat_col = X_train.select_dtypes(exclude=np.number).columns.tolist()

print("NUM COLS:", num_col)
print("CAT COLS:", cat_col)

# ---------------------------
# Imputation
# ---------------------------
imputer_num = SimpleImputer(strategy='median')
X_train[num_col] = imputer_num.fit_transform(X_train[num_col])
X_test[num_col] = imputer_num.transform(X_test[num_col])

imputer_cat = SimpleImputer(strategy='most_frequent')
X_train[cat_col] = imputer_cat.fit_transform(X_train[cat_col])
X_test[cat_col] = imputer_cat.transform(X_test[cat_col])

# ---------------------------
# Encoding
# ---------------------------
one_hot = OneHotEncoder(sparse_output=False, handle_unknown='ignore')

X_train_cat = one_hot.fit_transform(X_train[cat_col])
X_test_cat = one_hot.transform(X_test[cat_col])

X_train_cat = pd.DataFrame(
    X_train_cat,
    columns=one_hot.get_feature_names_out(),
    index=X_train.index
)

X_test_cat = pd.DataFrame(
    X_test_cat,
    columns=one_hot.get_feature_names_out(),
    index=X_test.index
)

# Combine
X_train_full = pd.concat([X_train[num_col], X_train_cat], axis=1)
X_test_full = pd.concat([X_test[num_col], X_test_cat], axis=1)

X_train_full = X_train_full.reset_index(drop=True)
X_test_full = X_test_full.reset_index(drop=True)

# ---------------------------
# Initial model
# ---------------------------
model_selc = XGBRegressor(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    objective='reg:squarederror',
    random_state=42,
    n_jobs=-1
)

model_selc.fit(X_train_full, y_train)

# ---------------------------
# Feature importance
# ---------------------------
perm = permutation_importance(
    model_selc,
    X_train_full,
    y_train,
    n_repeats=5,
    random_state=42,
    scoring='neg_mean_squared_error'
)

perm_importance = pd.Series(perm.importances_mean, index=X_train_full.columns)

selector = perm_importance[perm_importance > perm_importance.mean()]

X_train_full = X_train_full[selector.index]
X_test_full = X_test_full[selector.index]

# ---------------------------
# Hyperparameter tuning
# ---------------------------
xgb_tun = XGBRegressor(random_state=42, n_jobs=-1)

param_grid = {
    'n_estimators': [200, 400, 600],
    'learning_rate': [0.01, 0.03, 0.05, 0.1],
    'max_depth': [3, 5, 7, 9],
    'min_child_weight': [1, 3, 5, 7],
    'subsample': [0.6, 0.8, 1.0],
    'colsample_bytree': [0.6, 0.8, 1.0],
    'gamma': [0, 0.1, 0.3, 0.5]
}

random_search = RandomizedSearchCV(
    xgb_tun,
    param_grid,
    scoring='neg_mean_squared_error',
    cv=5,
    n_iter=20,
    random_state=42,
    n_jobs=-1
)

random_search.fit(X_train_full, y_train)

print('Best params:', random_search.best_params_)
print('Best CV MSE:', -random_search.best_score_)

# ---------------------------
# Final model
# ---------------------------
XGB_model = random_search.best_estimator_
XGB_model.fit(X_train_full, y_train)

# ---------------------------
# Cross-validation
# ---------------------------
scores = cross_val_score(
    XGB_model,
    X_train_full,
    y_train,
    scoring='neg_mean_squared_error',
    cv=5
)

scores = -scores

print('CV MSE:', scores.mean())
print('CV RMSE:', np.sqrt(scores.mean()))

# ---------------------------
# Train performance
# ---------------------------
y_pred_train = XGB_model.predict(X_train_full)

print('Train R2:', r2_score(y_train, y_pred_train))

# ---------------------------
# Test performance
# ---------------------------
y_test_pred = XGB_model.predict(X_test_full)

MSE = mean_squared_error(y_test, y_test_pred)
RMSE = np.sqrt(MSE)
R2 = r2_score(y_test, y_test_pred)

print('Test MSE:', MSE)
print('Test RMSE:', RMSE)
print('Test R2:', R2)

# ---------------------------
# 📈 GRAPH 3: Actual vs Predicted
# ---------------------------
plt.figure(figsize=(6,6))
plt.scatter(y_test, y_test_pred, alpha=0.5)
plt.xlabel('Actual (log price)')
plt.ylabel('Predicted (log price)')
plt.title('Actual vs Predicted')
plt.plot([y_test.min(), y_test.max()],
         [y_test.min(), y_test.max()],
         color='red')
plt.show()