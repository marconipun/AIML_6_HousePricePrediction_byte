
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# Load the housing dataset
housing = fetch_california_housing(as_frame=True)
X = housing.data
y = housing.target

# Keep 20% of the data for testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"Training records: {len(X_train)}")
print(f"Testing records: {len(X_test)}")

# Train the model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict house values
predictions = model.predict(X_test)

# The dataset stores prices in units of $100,000
actual = y_test.to_numpy() * 100000
predicted = predictions * 100000

mae = mean_absolute_error(actual, predicted)
rmse = np.sqrt(mean_squared_error(actual, predicted))
r2 = r2_score(actual, predicted)

print(f"\nMAE: ${mae:,.2f}")
print(f"RMSE: ${rmse:,.2f}")
print(f"R2 Score: {r2:.4f}")

# Create folders for the outputs
Path("models").mkdir(exist_ok=True)
Path("plots").mkdir(exist_ok=True)
Path("reports").mkdir(exist_ok=True)

# Save the trained model
joblib.dump(model, "models/linear_regression.joblib")

# Compare actual and predicted values
results = pd.DataFrame({
    "Actual": actual,
    "Predicted": predicted
})
results["Residual"] = results["Actual"] - results["Predicted"]

print("\nFirst five predictions:")
print(results.head().round(2))

results.head(10).to_csv("reports/sample_predictions.csv", index=False)

# Save the evaluation results
with open("reports/metrics.txt", "w", encoding="utf-8") as file:
    file.write(f"Training records: {len(X_train)}\n")
    file.write(f"Testing records: {len(X_test)}\n")
    file.write(f"MAE: ${mae:,.2f}\n")
    file.write(f"RMSE: ${rmse:,.2f}\n")
    file.write(f"R2 Score: {r2:.4f}\n")

# Residual plot
plt.figure(figsize=(8, 5))
plt.scatter(predicted, results["Residual"], alpha=0.3, s=15)
plt.axhline(0, color="red", linestyle="--")
plt.xlabel("Predicted House Value ($)")
plt.ylabel("Residual ($)")
plt.title("Residual Plot")
plt.tight_layout()
plt.savefig("plots/residual_plot.png")
plt.close()

# Actual vs predicted plot
plt.figure(figsize=(8, 5))
plt.scatter(actual, predicted, alpha=0.3, s=15)

min_val = min(actual.min(), predicted.min())
max_val = max(actual.max(), predicted.max())

plt.plot(
    [min_val, max_val],
    [min_val, max_val],
    color="red",
    linestyle="--"
)

plt.xlabel("Actual House Value ($)")
plt.ylabel("Predicted House Value ($)")
plt.title("Actual vs Predicted")
plt.tight_layout()
plt.savefig("plots/actual_vs_predicted.png")
plt.close()

# Save the coefficients for each feature
coefficients = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": model.coef_
})
coefficients.to_csv("reports/model_coefficients.csv", index=False)

print("\nModel and evaluation files saved successfully.")
