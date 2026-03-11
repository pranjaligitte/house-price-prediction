"""
================================================
  END-TO-END ML PROJECT: House Price Prediction
================================================
Steps covered:
  1. Generate / Load Data
  2. Exploratory Data Analysis (EDA)
  3. Data Preprocessing
  4. Model Training (multiple models)
  5. Evaluation & Comparison
  6. Prediction on new data
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline

# ─────────────────────────────────────────────
# STEP 1: CREATE A REALISTIC SYNTHETIC DATASET
# ─────────────────────────────────────────────
print("=" * 55)
print("  STEP 1: Loading Data")
print("=" * 55)

np.random.seed(42)
n = 1000

neighborhoods = np.random.choice(["Downtown", "Suburbs", "Rural"], n, p=[0.3, 0.5, 0.2])
sqft         = np.random.randint(500, 4500, n)
bedrooms     = np.random.randint(1, 6, n)
bathrooms    = np.random.randint(1, 4, n)
age          = np.random.randint(0, 60, n)
garage       = np.random.choice([0, 1], n, p=[0.3, 0.7])
pool         = np.random.choice([0, 1], n, p=[0.8, 0.2])

neighborhood_bonus = {"Downtown": 50000, "Suburbs": 20000, "Rural": 0}
base_price = (
    sqft * 120
    + bedrooms * 8000
    + bathrooms * 12000
    - age * 1500
    + garage * 25000
    + pool * 40000
    + np.array([neighborhood_bonus[nb] for nb in neighborhoods])
    + np.random.normal(0, 20000, n)
)
price = np.clip(base_price, 50000, 1_200_000).astype(int)

df = pd.DataFrame({
    "sqft":         sqft,
    "bedrooms":     bedrooms,
    "bathrooms":    bathrooms,
    "age":          age,
    "garage":       garage,
    "pool":         pool,
    "neighborhood": neighborhoods,
    "price":        price,
})

print(f"  Dataset shape : {df.shape}")
print(f"  Price range   : ${df['price'].min():,}  -  ${df['price'].max():,}")
print(f"  Mean price    : ${df['price'].mean():,.0f}\n")

# ─────────────────────────────────────────────
# STEP 2: EXPLORATORY DATA ANALYSIS (EDA)
# ─────────────────────────────────────────────
print("=" * 55)
print("  STEP 2: Exploratory Data Analysis")
print("=" * 55)
print(df.describe().to_string())

spine_color = "#2e3250"

def style_ax(ax, title):
    ax.set_facecolor("#1a1d27")
    ax.set_title(title, color="white", fontsize=11, fontweight="bold", pad=8)
    ax.tick_params(colors="#aab0cc")
    ax.xaxis.label.set_color("#aab0cc")
    ax.yaxis.label.set_color("#aab0cc")
    for spine in ax.spines.values():
        spine.set_edgecolor(spine_color)

fig = plt.figure(figsize=(18, 14))
fig.patch.set_facecolor("#0f1117")
gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

# 1. Price distribution
ax1 = fig.add_subplot(gs[0, 0])
ax1.hist(df["price"] / 1000, bins=40, color="#7c6af7", edgecolor="#0f1117", linewidth=0.4)
style_ax(ax1, "Price Distribution")
ax1.set_xlabel("Price ($K)")
ax1.set_ylabel("Count")

# 2. Sqft vs Price
ax2 = fig.add_subplot(gs[0, 1])
ax2.scatter(df["sqft"], df["price"] / 1000, alpha=0.4, s=12,
            c=df["price"], cmap="plasma")
style_ax(ax2, "Sqft vs Price")
ax2.set_xlabel("Square Feet")
ax2.set_ylabel("Price ($K)")

# 3. Neighborhood price boxplot
ax3 = fig.add_subplot(gs[0, 2])
colors_box = ["#7c6af7", "#f77c6a", "#6af7c0"]
unique_neighs = sorted(df["neighborhood"].unique())
for i, neigh in enumerate(unique_neighs):
    grp = df[df["neighborhood"] == neigh]["price"] / 1000
    bp = ax3.boxplot(grp, positions=[i], widths=0.5, patch_artist=True,
                     medianprops=dict(color="white", linewidth=2),
                     whiskerprops=dict(color="#aab0cc"),
                     capprops=dict(color="#aab0cc"),
                     flierprops=dict(marker="o", color=colors_box[i], alpha=0.3, markersize=3))
    bp["boxes"][0].set_facecolor(colors_box[i])
    bp["boxes"][0].set_alpha(0.75)
ax3.set_xticks(range(len(unique_neighs)))
ax3.set_xticklabels(unique_neighs)
style_ax(ax3, "Price by Neighborhood")
ax3.set_ylabel("Price ($K)")

# 4. Bedrooms vs Price
ax4 = fig.add_subplot(gs[1, 0])
bed_means = df.groupby("bedrooms")["price"].mean() / 1000
ax4.bar(bed_means.index, bed_means.values, color="#6af7c0", edgecolor="#0f1117", linewidth=0.4)
style_ax(ax4, "Avg Price by Bedrooms")
ax4.set_xlabel("Bedrooms")
ax4.set_ylabel("Avg Price ($K)")

# 5. Age vs Price
ax5 = fig.add_subplot(gs[1, 1])
ax5.scatter(df["age"], df["price"] / 1000, alpha=0.3, s=10, color="#f7d06a")
style_ax(ax5, "Age vs Price")
ax5.set_xlabel("House Age (years)")
ax5.set_ylabel("Price ($K)")

# 6. Correlation heatmap
ax6 = fig.add_subplot(gs[1, 2])
num_df = df.drop(columns=["neighborhood"])
corr = num_df.corr()
sns.heatmap(corr, ax=ax6, cmap="coolwarm", annot=True, fmt=".2f",
            annot_kws={"size": 8, "color": "white"}, linewidths=0.5,
            linecolor="#0f1117", cbar_kws={"shrink": 0.8})
style_ax(ax6, "Feature Correlations")

# 7. Garage effect
ax7 = fig.add_subplot(gs[2, 0])
for val, label, color in [(0, "No Garage", "#f77c6a"), (1, "Garage", "#6af7c0")]:
    ax7.hist(df[df["garage"] == val]["price"] / 1000, bins=30,
             alpha=0.65, label=label, color=color, edgecolor="#0f1117", linewidth=0.3)
style_ax(ax7, "Garage Impact on Price")
ax7.set_xlabel("Price ($K)")
ax7.legend(labelcolor="white", framealpha=0.2)

# 8. Pool effect
ax8 = fig.add_subplot(gs[2, 1])
for val, label, color in [(0, "No Pool", "#f77c6a"), (1, "Pool", "#7c6af7")]:
    ax8.hist(df[df["pool"] == val]["price"] / 1000, bins=30,
             alpha=0.65, label=label, color=color, edgecolor="#0f1117", linewidth=0.3)
style_ax(ax8, "Pool Impact on Price")
ax8.set_xlabel("Price ($K)")
ax8.legend(labelcolor="white", framealpha=0.2)

# 9. Bathrooms vs Price
ax9 = fig.add_subplot(gs[2, 2])
bath_means = df.groupby("bathrooms")["price"].mean() / 1000
ax9.bar(bath_means.index, bath_means.values, color="#f77c6a", edgecolor="#0f1117", linewidth=0.4)
style_ax(ax9, "Avg Price by Bathrooms")
ax9.set_xlabel("Bathrooms")
ax9.set_ylabel("Avg Price ($K)")

fig.suptitle("House Price Prediction - EDA Dashboard",
             color="white", fontsize=16, fontweight="bold", y=0.98)

plt.savefig("01_eda_dashboard.png", dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close()
print("\n  [Saved] 01_eda_dashboard.png\n")

# ─────────────────────────────────────────────
# STEP 3: PREPROCESSING
# ─────────────────────────────────────────────
print("=" * 55)
print("  STEP 3: Data Preprocessing")
print("=" * 55)

le = LabelEncoder()
df["neighborhood_enc"] = le.fit_transform(df["neighborhood"])

features = ["sqft", "bedrooms", "bathrooms", "age", "garage", "pool", "neighborhood_enc"]
X = df[features]
y = df["price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

print(f"  Train size : {X_train.shape[0]} samples")
print(f"  Test size  : {X_test.shape[0]} samples")
print(f"  Features   : {features}\n")

# ─────────────────────────────────────────────
# STEP 4: TRAIN MULTIPLE MODELS
# ─────────────────────────────────────────────
print("=" * 55)
print("  STEP 4: Training Models")
print("=" * 55)

models = {
    "Linear Regression":  LinearRegression(),
    "Ridge Regression":   Ridge(alpha=10),
    "Random Forest":      RandomForestRegressor(n_estimators=100, random_state=42),
    "Gradient Boosting":  GradientBoostingRegressor(n_estimators=100, random_state=42),
}

results = {}
for name, model in models.items():
    pipe = Pipeline([("scaler", StandardScaler()), ("model", model)])
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)

    mae  = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2   = r2_score(y_test, y_pred)
    cv   = cross_val_score(pipe, X, y, cv=5, scoring="r2").mean()

    results[name] = {"MAE": mae, "RMSE": rmse, "R2": r2, "CV_R2": cv,
                     "model": pipe, "predictions": y_pred}

    print(f"  {name:<26}  MAE=${mae:>9,.0f}  RMSE=${rmse:>9,.0f}  R2={r2:.4f}  CV-R2={cv:.4f}")

print()

# ─────────────────────────────────────────────
# STEP 5: EVALUATION VISUALISATION
# ─────────────────────────────────────────────
print("=" * 55)
print("  STEP 5: Evaluation")
print("=" * 55)

best_name = max(results, key=lambda k: results[k]["R2"])
best      = results[best_name]
print(f"  Best model : {best_name}  (R2 = {best['R2']:.4f})\n")

fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.patch.set_facecolor("#0f1117")
palette = ["#7c6af7", "#f77c6a", "#6af7c0", "#f7d06a"]

# 1. Model comparison
ax = axes[0, 0]
ax.set_facecolor("#1a1d27")
names  = list(results.keys())
r2vals = [results[n]["R2"] for n in names]
short  = ["Lin. Reg.", "Ridge", "Rnd Forest", "Grad. Boost"]
bars   = ax.bar(short, r2vals, color=palette, edgecolor="#0f1117", linewidth=0.4)
ax.set_ylim(0, 1.08)
ax.set_title("Model Comparison - R2 Score", color="white", fontweight="bold")
ax.tick_params(colors="#aab0cc")
for spine in ax.spines.values():
    spine.set_edgecolor(spine_color)
for bar, val in zip(bars, r2vals):
    ax.text(bar.get_x() + bar.get_width() / 2, val + 0.01,
            f"{val:.3f}", ha="center", color="white", fontsize=10, fontweight="bold")
ax.set_ylabel("R2", color="#aab0cc")

# 2. Actual vs Predicted
ax = axes[0, 1]
ax.set_facecolor("#1a1d27")
ax.scatter(y_test / 1000, best["predictions"] / 1000,
           alpha=0.4, s=14, color="#7c6af7")
lims = [50, 1200]
ax.plot(lims, lims, "--", color="#f7d06a", linewidth=1.5, label="Perfect fit")
ax.set_title(f"{best_name} - Actual vs Predicted", color="white", fontweight="bold")
ax.set_xlabel("Actual Price ($K)", color="#aab0cc")
ax.set_ylabel("Predicted Price ($K)", color="#aab0cc")
ax.tick_params(colors="#aab0cc")
ax.legend(labelcolor="white", framealpha=0.2)
for spine in ax.spines.values():
    spine.set_edgecolor(spine_color)

# 3. Residuals
ax = axes[1, 0]
ax.set_facecolor("#1a1d27")
residuals = (y_test.values - best["predictions"]) / 1000
ax.scatter(best["predictions"] / 1000, residuals, alpha=0.4, s=14, color="#6af7c0")
ax.axhline(0, color="#f77c6a", linewidth=1.5, linestyle="--")
ax.set_title("Residuals Plot", color="white", fontweight="bold")
ax.set_xlabel("Predicted Price ($K)", color="#aab0cc")
ax.set_ylabel("Residual ($K)", color="#aab0cc")
ax.tick_params(colors="#aab0cc")
for spine in ax.spines.values():
    spine.set_edgecolor(spine_color)

# 4. Feature importance
ax = axes[1, 1]
ax.set_facecolor("#1a1d27")
rf_pipe      = results["Random Forest"]["model"]
importances  = rf_pipe.named_steps["model"].feature_importances_
feat_names   = ["Sqft", "Beds", "Baths", "Age", "Garage", "Pool", "Neighborhood"]
sorted_idx   = np.argsort(importances)
ax.barh([feat_names[i] for i in sorted_idx], importances[sorted_idx],
        color="#f77c6a", edgecolor="#0f1117", linewidth=0.4)
ax.set_title("Feature Importance (Random Forest)", color="white", fontweight="bold")
ax.tick_params(colors="#aab0cc")
ax.set_xlabel("Importance", color="#aab0cc")
for spine in ax.spines.values():
    spine.set_edgecolor(spine_color)

fig.suptitle("Model Evaluation Dashboard",
             color="white", fontsize=16, fontweight="bold", y=0.99)
plt.tight_layout()
plt.savefig("02_model_evaluation.png", dpi=150,
            bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close()

# ─────────────────────────────────────────────
# STEP 6: PREDICT ON NEW HOUSES
# ─────────────────────────────────────────────
print("=" * 55)
print("  STEP 6: Predict on New Houses")
print("=" * 55)

new_houses = pd.DataFrame({
    "sqft":             [2200, 900,  3500],
    "bedrooms":         [3,    1,    5   ],
    "bathrooms":        [2,    1,    3   ],
    "age":              [10,   40,   2   ],
    "garage":           [1,    0,    1   ],
    "pool":             [0,    0,    1   ],
    "neighborhood_enc": [le.transform(["Suburbs"])[0],
                         le.transform(["Rural"])[0],
                         le.transform(["Downtown"])[0]],
})

predictions = best["model"].predict(new_houses)

print(f"\n  Using best model: {best_name}\n")
labels = ["House A (Suburbs, 2200 sqft)", "House B (Rural, 900 sqft)",
          "House C (Downtown, 3500 sqft)"]
for label, pred in zip(labels, predictions):
    print(f"  {label:<38}  ->  ${pred:>10,.0f}")

print("\n" + "=" * 55)
print("  Project Complete!")
print("=" * 55)
