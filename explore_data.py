import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.datasets import fetch_california_housing

# Load the California Housing dataset
housing = fetch_california_housing(as_frame=True)

# Convert the dataset into a Pandas DataFrame
df = housing.frame

# Display the first five rows
print(df.head())

# Display the dataset dimensions
print("Dataset shape:", df.shape)

# Display column names
print("\nColumn names:")
print(df.columns.tolist())

# Inspect data types and non-null counts
print("\nDataset information:")
df.info()

# Check for missing values
print("\nMissing values:")
print(df.isnull().sum())

# Generate descriptive statistics
print("\nStatistical summary:")
print(df.describe().round(2))


# Calculate correlations with house value
correlations = df.corr(numeric_only=True)["MedHouseVal"]

# Sort from highest to lowest
print("\nCorrelations with house value:")
print(correlations.sort_values(ascending=False))


# Create a folder for our graphs
Path("plots").mkdir(exist_ok=True)

# Plot 1: Distribution of house values
plt.figure(figsize=(8, 5))
plt.hist(df["MedHouseVal"], bins=40)
plt.xlabel("Median House Value ($100,000 units)")
plt.ylabel("Number of Areas")
plt.title("Distribution of Median House Values")
plt.tight_layout()
plt.savefig("plots/house_value_distribution.png")
plt.close()

# Plot 2: Income vs house values
plt.figure(figsize=(8, 5))
plt.scatter(
    df["MedInc"],
    df["MedHouseVal"],
    alpha=0.2,
    s=10
)
plt.xlabel("Median Income ($10,000 units)")
plt.ylabel("Median House Value ($100,000 units)")
plt.title("Income vs Median House Value")
plt.tight_layout()
plt.savefig("plots/income_vs_price.png")
plt.close()

print("\nGraphs saved in the plots folder!")
