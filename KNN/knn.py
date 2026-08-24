import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load dataset
data = pd.read_csv("wine.csv")

print("Dataset Shape:", data.shape)
print("\nFirst 5 rows:")
print(data.head())

# Features and target
X = data.drop(["target", "target_name"], axis=1)
y = data["target"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Feature scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# KNN model
model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nKNN Accuracy:", round(accuracy * 100, 2), "%")

# Classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Confusion matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Accuracy graph
plt.figure(figsize=(7, 5))
plt.bar(["KNN"], [accuracy * 100])
plt.ylabel("Accuracy (%)")
plt.title("K-Nearest Neighbors Accuracy")
plt.ylim(0, 100)
plt.tight_layout()
plt.savefig("knn_result.png", dpi=300, bbox_inches="tight")

print("\nResult image saved as knn_result.png")
