👨‍💻 Author
Niranjans-006
Computer Science Engineering Student


# 🤖 Supervised Learning Algorithms

A practical collection of **Supervised Machine Learning algorithms** implemented using **Python, Pandas, NumPy, Matplotlib, and Scikit-learn**.

This repository demonstrates how different classification and regression algorithms can be implemented, trained, evaluated, and visualized using real-world and structured datasets.

---

## 📌 Models Covered

| No. | Algorithm | Type | Evaluation Metrics |
|---|---|---|---|
| 01 | Decision Tree | Classification | Accuracy, Precision, Recall, F1-Score |
| 02 | K-Nearest Neighbors (KNN) | Classification | Accuracy, Precision, Recall, F1-Score |
| 03 | Linear Regression | Regression | MAE, MSE, RMSE, R² |
| 04 | Logistic Regression | Classification | Accuracy, Precision, Recall, F1-Score |
| 05 | Lasso Regression | Regression | MAE, MSE, RMSE, R² |
| 06 | Naive Bayes | Classification | Accuracy, Precision, Recall, F1-Score |
| 07 | Random Forest | Classification | Accuracy, Precision, Recall, F1-Score |
| 08 | Ridge Regression | Regression | MAE, MSE, RMSE, R² |
| 09 | Support Vector Machine (SVM) | Classification | Accuracy, Precision, Recall, F1-Score |

---

## 📂 Project Structure

```text
SUPERVISED-LEARNING/
│
├── 01_decision_tree/
│   ├── decision_tree.py
│   ├── iris.csv
│   └── decision_tree.png
│
├── 02_knn/
│   ├── knn.py
│   ├── wine.csv
│   └── knn_result.png
│
├── 03_linear_regression/
│   ├── linear_regression.py
│   ├── diabetes.csv
│   └── linear_regression_result.png
│
├── 04_logistic_regression/
│   ├── logistic_regression.py
│   ├── breast_cancer.csv
│   └── logistic_regression_result.png
│
├── 05_lasso_regression/
│   ├── lasso_regression.py
│   ├── diabetes_lasso.csv
│   └── lasso_regression_result.png
│
├── 06_naive_bayes/
│   ├── naive_bayes.py
│   ├── titanic.csv
│   └── naive_bayes_result.png
│
├── 07_random_forest/
│   ├── random_forest.py
│   ├── customer_classification.csv
│   └── random_forest_result.png
│
├── 08_ridge_regression/
│   ├── ridge_regression.py
│   ├── house_price.csv
│   └── ridge_regression_result.png
│
├── 09_svm/
│   ├── svm.py
│   ├── customer_churn.csv
│   └── svm_result.png
│
├── README.md
└── .gitignore


🧰 Technologies Used
Python
Pandas – Data manipulation and analysis
NumPy – Numerical operations
Matplotlib – Data visualization
Scikit-learn – Machine Learning algorithms and evaluation
🔄 Machine Learning Workflow

Each project follows a standard machine learning pipeline:

Load the dataset
Explore the dataset
Perform data preprocessing
Separate features and target
Split the dataset into training and testing data
Apply feature scaling when required
Train the machine learning model
Generate predictions
Evaluate model performance
Visualize the results
📊 Classification Algorithms

The classification projects use the following evaluation metrics:

Accuracy
Precision
Recall
F1-Score
Confusion Matrix
Classification Report

Classification algorithms included:

Decision Tree
KNN
Logistic Regression
Naive Bayes
Random Forest
Support Vector Machine
📈 Regression Algorithms

The regression projects are evaluated using:

Mean Absolute Error (MAE)
Mean Squared Error (MSE)
Root Mean Squared Error (RMSE)
R² Score

Regression algorithms included:

Linear Regression
Lasso Regression
Ridge Regression
📁 Datasets

Different datasets are used to demonstrate the algorithms, including:

Iris Dataset
Wine Dataset
Diabetes Dataset
Breast Cancer Dataset
Titanic Dataset
Customer Classification Dataset
House Price Dataset
Customer Churn Dataset

Each dataset is stored inside its corresponding project folder.

▶️ How to Run
1. Clone the repository
  git clone https://github.com/Niranjans-006/supervised-learning-algorithms.git

2. Navigate to the project
  cd supervised-learning-algorithms

3. Create a virtual environment
  python -m venv .venv

4. Activate the virtual environment
  Windows PowerShell:
   .venv\Scripts\Activate.ps1

5. Install dependencies
  pip install pandas numpy matplotlib scikit-learn

6. Run any project
Example:
 cd 01_decision_tree
 python decision_tree.py

Another example:
 cd ../07_random_forest
 python random_forest.py

📌 Results

Each project generates a result visualization such as:

Decision tree visualization
Accuracy graphs
Actual vs predicted graphs
Model performance visualizations

These result images are saved inside their respective project folders.

