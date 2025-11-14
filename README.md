# Titanic Survival Prediction

This project uses the Titanic passenger dataset to build a machine learning classifier that predicts whether a passenger survived the Titanic disaster. The notebook demonstrates a complete end-to-end ML workflow including data cleaning, preprocessing, model building, hyperparameter tuning, and model evaluation.

## 📌 Project Overview

In this practice lab, you:
- Explored the Titanic dataset (numerical + categorical features)
- Built preprocessing pipelines for both feature types
- Implemented a Random Forest Classifier
- Tuned hyperparameters using GridSearchCV with cross-validation
- Modified the pipeline to use Logistic Regression
- Compared performance between the two models
- Evaluated accuracy, precision, recall, F1-score, and confusion matrices

This project is part of the **IBM Machine Learning Professional Certificate**.

## 🧰 Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn (Pipeline, ColumnTransformer, RandomForest, LogisticRegression, GridSearchCV)
- Matplotlib / Seaborn
- Jupyter Notebook

## 📊 Machine Learning Workflow

### 1. Data Preprocessing
- Automatic detection of numeric and categorical features
- Scaling of numeric features using `StandardScaler`
- One-hot encoding of categorical features
- ColumnTransformer to combine both transformations

### 2. Model Training
Two main models were trained:

#### 🔹 Random Forest Classifier
- Tuned using hyperparameter grid search
- Evaluated with stratified 5-fold cross-validation

#### 🔹 Logistic Regression
- Swapped into the same pipeline
- Tuned with penalties, solvers, and class weights

### 3. Evaluation
Each model was evaluated using:
- Accuracy
- Precision, Recall, F1 Score
- Confusion Matrix
- True Positive Rate for survival prediction

### 4. Model Comparison
- Accuracy between Random Forest and Logistic Regression was **very similar**
- True positive rate was also **nearly the same**
- Random Forest performed slightly better overall due to its ability to model nonlinear relationships

## 📂 Repository Structure
