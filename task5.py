
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load Breast Cancer Dataset
from sklearn.datasets import load_breast_cancer

cancer = load_breast_cancer()

# Convert dataset into Pandas DataFrame
df = pd.DataFrame(cancer.data, columns=cancer.feature_names)

# Add target column
df["target"] = cancer.target

# Display first five rows
print("FIRST FIVE ROWS:")
print(df.head())

# Dataset shape
print("\nDATASET SHAPE:")
print(df.shape)

# Dataset information
print("\nDATASET INFORMATION:")
df.info()

# Check missing values
print("\nMISSING VALUES:")
print(df.isnull().sum())

# Target information
print("\nTARGET CLASSES:")
print(cancer.target_names)

# Save dataset as CSV
df.to_csv("breast_cancer.csv", index=False)

print("\nDataset saved successfully!")

# Separate Features and Target

X = df.drop("target", axis=1)
y = df["target"]

print("\nFEATURES:")
print(X.head())

print("\nTARGET:")
print(y.head())

print("\nFEATURE SHAPE:", X.shape)
print("TARGET SHAPE:", y.shape)


# Split dataset into training and testing sets

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTRAINING AND TESTING DATA")
print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)

# Step 1: Import Decision Tree Classifier
from sklearn.tree import DecisionTreeClassifier

# Step 2: Create the model
dt_model = DecisionTreeClassifier(random_state=42)

# Step 3: Train the model
dt_model.fit(X_train, y_train)

# Step 4: Make predictions
y_pred_dt = dt_model.predict(X_test)

# Step 5: Calculate accuracy
from sklearn.metrics import accuracy_score

dt_accuracy = accuracy_score(y_test, y_pred_dt)

print("\nDECISION TREE CLASSIFIER")
print("Accuracy:", dt_accuracy)
print("Accuracy Percentage:", dt_accuracy * 100)

print("\nFirst 10 Actual Values:")
print(y_test.head(10).values)

print("\nFirst 10 Predicted Values:")
print(y_pred_dt[:10])

# Analyze Overfitting and Control Tree Depth

print("\nOVERFITTING ANALYSIS")

# Accuracy of unrestricted Decision Tree
train_accuracy = dt_model.score(X_train, y_train)
test_accuracy = dt_model.score(X_test, y_test)

print("Unrestricted Tree Training Accuracy:", train_accuracy)
print("Unrestricted Tree Testing Accuracy:", test_accuracy)

# Train Decision Trees with different depths
depths = [2, 3, 4, 5, 6, 8, 10]

for depth in depths:
    model = DecisionTreeClassifier(
        max_depth=depth,
        random_state=42
    )

    model.fit(X_train, y_train)

    train_score = model.score(X_train, y_train)
    test_score = model.score(X_test, y_test)

    print("\nMaximum Depth:", depth)
    print("Training Accuracy:", train_score)
    print("Testing Accuracy:", test_score)

# RANDOM FOREST CLASSIFIER

rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Train Random Forest
rf_model.fit(X_train, y_train)

# Make predictions
y_pred_rf = rf_model.predict(X_test)

# Calculate accuracy
rf_accuracy = accuracy_score(y_test, y_pred_rf)

print("\nRANDOM FOREST CLASSIFIER")
print("Accuracy:", rf_accuracy)
print("Accuracy Percentage:", rf_accuracy * 100)

# Compare Decision Tree and Random Forest
print("\nMODEL ACCURACY COMPARISON")
print("Decision Tree:", dt_accuracy * 100, "%")
print("Random Forest:", rf_accuracy * 100, "%")

# FEATURE IMPORTANCE

import os

os.makedirs("plots", exist_ok=True)

importance = rf_model.feature_importances_

feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": importance
})

# Sort features by importance
feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nFEATURE IMPORTANCE:")
print(feature_importance.head(10))

# Plot top 10 important features
plt.figure(figsize=(10, 6))

sns.barplot(
    data=feature_importance.head(10),
    x="Importance",
    y="Feature"
)

plt.title("Top 10 Important Features - Random Forest")
plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.tight_layout()

plt.savefig("plots/feature_importance.png")
plt.show()

# CROSS VALIDATION

from sklearn.model_selection import cross_val_score

# Decision Tree Cross Validation
dt_cv_scores = cross_val_score(
    DecisionTreeClassifier(max_depth=3, random_state=42),
    X,
    y,
    cv=5,
    scoring="accuracy"
)

print("\nDECISION TREE CROSS VALIDATION")
print("Fold Scores:", dt_cv_scores)
print("Mean Accuracy:", dt_cv_scores.mean() * 100)


# Random Forest Cross Validation
rf_cv_scores = cross_val_score(
    RandomForestClassifier(n_estimators=100, random_state=42),
    X,
    y,
    cv=5,
    scoring="accuracy"
)

print("\nRANDOM FOREST CROSS VALIDATION")
print("Fold Scores:", rf_cv_scores)
print("Mean Accuracy:", rf_cv_scores.mean() * 100)

# DECISION TREE VISUALIZATION

from sklearn.tree import plot_tree

os.makedirs("plots", exist_ok=True)

# Create a controlled-depth tree
visual_tree = DecisionTreeClassifier(
    max_depth=3,
    random_state=42
)

visual_tree.fit(X_train, y_train)

plt.figure(figsize=(24, 12))

plot_tree(
    visual_tree,
    feature_names=X.columns,
    class_names=["Malignant", "Benign"],
    filled=True,
    rounded=True,
    fontsize=8
)

plt.title("Decision Tree Visualization")
plt.savefig("plots/decision_tree.png", dpi=300, bbox_inches="tight")
plt.show()

print("Decision Tree graph saved successfully!")
