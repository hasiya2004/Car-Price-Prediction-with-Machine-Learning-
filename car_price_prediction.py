"""
CodeAlpha Task 3: Car Price Prediction with Machine Learning
Dataset: vijayaadithyanvg/car-price-predictionused-cars (Kaggle)

Pipeline:
1. Download dataset via kagglehub
2. Explore & clean data
3. Feature engineering (car age, brand extraction, encoding)
4. Train/test split + scaling
5. Train multiple regression models
6. Evaluate & compare models
7. Visualize results (feature importance, predicted vs actual)
"""

import os
import kagglehub
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# -----------------------------------------------------------------
# 1. DOWNLOAD DATASET
# -----------------------------------------------------------------
path = kagglehub.dataset_download("vijayaadithyanvg/car-price-predictionused-cars")
print("Path to dataset files:", path)

csv_file = [f for f in os.listdir(path) if f.endswith(".csv")][0]
df = pd.read_csv(os.path.join(path, csv_file))

print("\nShape:", df.shape)
print(df.head())
print(df.info())

# -----------------------------------------------------------------
# 2. BASIC CLEANING
# -----------------------------------------------------------------
df.columns = [c.strip().replace(" ", "_") for c in df.columns]

# This dataset typically has columns like:
# Car_Name, Year, Selling_Price, Present_Price, Kms_Driven,
# Fuel_Type, Seller_Type, Transmission, Owner
print("\nColumns:", df.columns.tolist())

df = df.drop_duplicates()
df = df.dropna()

# -----------------------------------------------------------------
# 3. FEATURE ENGINEERING
# -----------------------------------------------------------------
CURRENT_YEAR = 2026

if "Year" in df.columns:
    df["Car_Age"] = CURRENT_YEAR - df["Year"]
    df = df.drop(columns=["Year"])

# Extract brand (brand goodwill proxy) from Car_Name, e.g. "ritz" -> "ritz",
# "city" -> "city". If Car_Name has multiple words, take the first as brand.
if "Car_Name" in df.columns:
    df["Brand"] = df["Car_Name"].apply(lambda x: str(x).split(" ")[0].lower())
    df = df.drop(columns=["Car_Name"])

    # Brand goodwill: average selling price per brand, used as a numeric feature
    brand_goodwill = df.groupby("Brand")["Selling_Price"].mean()
    df["Brand_Goodwill"] = df["Brand"].map(brand_goodwill)

# Encode categorical columns
# Note: this dataset uses "Selling_type" (Dealer/Individual), not "Seller_Type"
categorical_cols = [c for c in ["Fuel_Type", "Selling_type", "Seller_Type", "Transmission", "Brand"]
                     if c in df.columns]
df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

# Target
TARGET = "Selling_Price"
X = df.drop(columns=[TARGET])
y = df[TARGET]

print("\nFinal feature set:", X.columns.tolist())

# -----------------------------------------------------------------
# 4. TRAIN/TEST SPLIT + SCALING
# -----------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# -----------------------------------------------------------------
# 5. TRAIN MODELS
# -----------------------------------------------------------------
models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(random_state=42),
    "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42),
}

results = []

for name, model in models.items():
    # Tree-based models don't need scaling, but it doesn't hurt them here
    model.fit(X_train_scaled, y_train)
    preds = model.predict(X_test_scaled)

    r2 = r2_score(y_test, preds)
    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    cv_score = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring="r2").mean()

    results.append({
        "Model": name,
        "R2 Score": round(r2, 4),
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "CV R2 (mean)": round(cv_score, 4),
    })

results_df = pd.DataFrame(results).sort_values("R2 Score", ascending=False)
print("\nModel comparison:")
print(results_df.to_string(index=False))

# -----------------------------------------------------------------
# 6. PICK BEST MODEL & INSPECT FEATURE IMPORTANCE
# -----------------------------------------------------------------
best_model_name = results_df.iloc[0]["Model"]
best_model = models[best_model_name]
print(f"\nBest model: {best_model_name}")

best_preds = best_model.predict(X_test_scaled)

if hasattr(best_model, "feature_importances_"):
    importances = pd.Series(best_model.feature_importances_, index=X.columns)
    importances = importances.sort_values(ascending=False).head(15)

    plt.figure(figsize=(9, 6))
    importances.plot(kind="barh")
    plt.title(f"Top Feature Importances — {best_model_name}")
    plt.xlabel("Importance")
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig("feature_importance.png")
    plt.show()

# -----------------------------------------------------------------
# 7. PREDICTED VS ACTUAL PLOT
# -----------------------------------------------------------------
plt.figure(figsize=(7, 7))
plt.scatter(y_test, best_preds, alpha=0.6, edgecolor="k")
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--", lw=2)
plt.xlabel("Actual Selling Price")
plt.ylabel("Predicted Selling Price")
plt.title(f"Actual vs Predicted — {best_model_name}")
plt.tight_layout()
plt.savefig("actual_vs_predicted.png")
plt.show()

# -----------------------------------------------------------------
# 8. MODEL COMPARISON BAR CHART
# -----------------------------------------------------------------
plt.figure(figsize=(8, 5))
sns.barplot(data=results_df, x="Model", y="R2 Score")
plt.title("Model Comparison — R2 Score")
plt.ylim(0, 1)
plt.tight_layout()
plt.savefig("model_comparison.png")
plt.show()

print("\nDone. Plots saved: feature_importance.png, actual_vs_predicted.png, model_comparison.png")