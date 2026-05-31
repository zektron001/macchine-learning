import pandas as pd
import numpy as np
import pickle
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("../data/teams.csv")
df = df[["team", "country", "year", "athletes", "age", "prev_medals", "medals"]]
df = df.dropna()

df["athletes_per_event"] = df["athletes"] / df["athletes"].max()
df["momentum"] = df["prev_medals"] / (df["prev_medals"].max() + 1)

features = ["athletes", "age", "prev_medals", "athletes_per_event", "momentum"]
target = "medals"

train = df[df["year"] < 2012].copy()
test  = df[df["year"] >= 2012].copy()

X_train, y_train = train[features], train[target]
X_test,  y_test  = test[features],  test[target]

# --- Ridge ---
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

ridge_cv = GridSearchCV(Ridge(), {"alpha": [0.01, 0.1, 1, 10, 50, 100, 500]},
                        cv=5, scoring="neg_mean_absolute_error")
ridge_cv.fit(X_train_s, y_train)
ridge_preds = ridge_cv.best_estimator_.predict(X_test_s).clip(min=0)
ridge_mae = mean_absolute_error(y_test, ridge_preds)
ridge_r2  = r2_score(y_test, ridge_preds)

# --- Random Forest ---
rf_cv = GridSearchCV(
    RandomForestRegressor(random_state=42),
    {"n_estimators": [100, 300], "max_depth": [None, 5, 10], "min_samples_leaf": [1, 3, 5]},
    cv=5, scoring="neg_mean_absolute_error", n_jobs=-1
)
rf_cv.fit(X_train, y_train)
rf_preds = rf_cv.best_estimator_.predict(X_test).clip(min=0)
rf_mae = mean_absolute_error(y_test, rf_preds)
rf_r2  = r2_score(y_test, rf_preds)

print(f"Ridge  — MAE: {ridge_mae:.3f}  R²: {ridge_r2:.3f}")
print(f"RF     — MAE: {rf_mae:.3f}  R²: {rf_r2:.3f}")

# Pick best by R2, break tie with MAE
if rf_r2 >= ridge_r2:
    best_model  = rf_cv.best_estimator_
    best_scaler = None
    best_name   = "Random Forest"
    best_mae, best_r2 = rf_mae, rf_r2
else:
    best_model  = ridge_cv.best_estimator_
    best_scaler = scaler
    best_name   = "Ridge"
    best_mae, best_r2 = ridge_mae, ridge_r2

print(f"\nSelected: {best_name}  (MAE={best_mae:.3f}, R²={best_r2:.3f})")

with open("model.pkl", "wb") as f:
    pickle.dump({
        "model":    best_model,
        "scaler":   best_scaler,
        "features": features,
        "name":     best_name,
        "mae":      round(best_mae, 3),
        "r2":       round(best_r2, 3),
        "athletes_max":     df["athletes"].max(),
        "prev_medals_max":  df["prev_medals"].max(),
    }, f)

print("Saved model.pkl")
