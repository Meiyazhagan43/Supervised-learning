import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load Titanic dataset
data = pd.read_csv("titanic.csv")

print("Dataset Shape:", data.shape)

print("\nFirst 5 rows:")
print(data.head())

# Features and target
X = data.drop("survived", axis=1)
y = data["survived"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Naive Bayes model
model = GaussianNB()

# Train
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nNaive Bayes Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Accuracy graph
plt.figure(figsize=(7, 5))
plt.bar(["Naive Bayes"], [accuracy * 100])
plt.ylabel("Accuracy (%)")
plt.title("Naive Bayes - Titanic Dataset")
plt.ylim(0, 100)
plt.tight_layout()

plt.savefig("naive_bayes_result.png", dpi=300, bbox_inches="tight")

print("\nResult image saved as naive_bayes_result.png")
