import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# Load Iris dataset
data = pd.read_csv("iris.csv")

# If the dataset has no proper column names
if "species" not in data.columns:
    data = pd.read_csv(
        "iris.csv",
        header=None,
        names=[
            "sepal_length",
            "sepal_width",
            "petal_length",
            "petal_width",
            "species"
        ]
    )

print("Dataset Shape:", data.shape)

print("\nFirst 5 rows:")
print(data.head())


# Features and target
X = data.drop("species", axis=1)
y = data["species"]


# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# Decision Tree
model = DecisionTreeClassifier(
    criterion="gini",
    random_state=42
)


# Train
model.fit(X_train, y_train)


# Prediction
y_pred = model.predict(X_test)


# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nDecision Tree Accuracy:",
      round(accuracy * 100, 2), "%")


# Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))


# Confusion Matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))


# Tree Visualization
plt.figure(figsize=(15, 8))

plot_tree(
    model,
    feature_names=X.columns,
    class_names=model.classes_,
    filled=True
)

plt.title("Decision Tree Classifier")

plt.tight_layout()

plt.savefig(
    "decision_tree.png",
    dpi=300,
    bbox_inches="tight"
)

plt.tight_layout()

plt.savefig(
    "decision_tree.png",
    dpi=300,
    bbox_inches="tight"
)

print("\nDecision tree image saved as decision_tree.png")