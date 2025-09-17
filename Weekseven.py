# ==========================================
# Analyzing Data with Pandas & Visualizing with Matplotlib
# Dataset: Iris Dataset
# ==========================================

# Task 1: Load and Explore the Dataset
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# Load dataset
iris = load_iris(as_frame=True)
df = iris.frame  # Pandas DataFrame
df['species'] = df['target'].map(dict(enumerate(iris.target_names)))

print("=== First 5 rows of dataset ===")
print(df.head())

print("\n=== Dataset Info ===")
print(df.info())

print("\n=== Checking missing values ===")
print(df.isnull().sum())

# (No missing values in this dataset, but let's show cleaning step for practice)
df = df.dropna()

# Task 2: Basic Data Analysis
print("\n=== Descriptive Statistics ===")
print(df.describe())

print("\n=== Mean petal length per species ===")
print(df.groupby("species")["petal length (cm)"].mean())

# Observations
print("\nObservations:")
print("• Setosa has the smallest petal length on average.")
print("• Virginica has the largest petal length on average.")
print("• Versicolor lies in between, making it a transitional class.")

# Task 3: Data Visualization
plt.style.use("seaborn-v0_8")

# Line Chart: sepal length over index (pretend as time-series)
plt.figure(figsize=(8,5))
plt.plot(df.index, df["sepal length (cm)"], label="Sepal Length", color="blue")
plt.title("Line Chart: Sepal Length over Index")
plt.xlabel("Index")
plt.ylabel("Sepal Length (cm)")
plt.legend()
plt.show()

# Bar Chart: average petal length by species
plt.figure(figsize=(6,4))
df.groupby("species")["petal length (cm)"].mean().plot(kind="bar", color=["green","orange","purple"])
plt.title("Bar Chart: Average Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Average Petal Length (cm)")
plt.show()

# Histogram: distribution of sepal width
plt.figure(figsize=(6,4))
plt.hist(df["sepal width (cm)"], bins=15, color="skyblue", edgecolor="black")
plt.title("Histogram: Sepal Width Distribution")
plt.xlabel("Sepal Width (cm)")
plt.ylabel("Frequency")
plt.show()

# Scatter Plot: sepal length vs petal length
plt.figure(figsize=(7,5))
sns.scatterplot(x="sepal length (cm)", y="petal length (cm)", hue="species", data=df, palette="deep")
plt.title("Scatter Plot: Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title="Species")
plt.show()
