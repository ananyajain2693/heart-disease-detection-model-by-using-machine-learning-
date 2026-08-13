# heart-disease-detection-model-by-using-machine-learning-
Heart Disease Prediction using Machine Learning — A KNN-based classification project that analyzes patient health data and predicts the presence of heart disease.
# ❤️ Heart Disease Prediction using Machine Learning

> **An end-to-end Machine Learning project that predicts the likelihood of heart disease using clinical features and classification algorithms.**

[![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)](https://www.python.org/)
[![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?logo=pandas)](https://pandas.pydata.org/)
[![Scikit--Learn](https://img.shields.io/badge/Scikit--Learn-Machine%20Learning-F7931E?logo=scikit-learn)](https://scikit-learn.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange?logo=jupyter)](https://jupyter.org/)

## 📌 Overview

This project develops a **Heart Disease Prediction model** using Machine Learning techniques.

The workflow covers the complete ML pipeline:

**Data → Exploratory Data Analysis → Preprocessing → Feature Encoding → Scaling → Model Training → Model Comparison → Evaluation → Model Export**

The project evaluates multiple classification algorithms and identifies **K-Nearest Neighbors (KNN)** as the best-performing model among the tested approaches.

> ⚠️ **Disclaimer:** This project is intended for educational and research purposes only. It is not a medical diagnostic system and should not be used as a substitute for professional medical advice.

---

## 🎯 Project Objective

The primary objective is to build a machine learning model capable of predicting whether a patient is likely to have heart disease based on available clinical attributes.

The target variable is:

* `HeartDisease`

  * `0` → No heart disease
  * `1` → Heart disease

---

## 📊 Dataset

The dataset contains **918 records and 12 columns**.

### Features

| Feature          | Description                      |
| ---------------- | -------------------------------- |
| `Age`            | Age of the patient               |
| `Sex`            | Gender                           |
| `ChestPainType`  | Type of chest pain               |
| `RestingBP`      | Resting blood pressure           |
| `Cholesterol`    | Cholesterol level                |
| `FastingBS`      | Fasting blood sugar indicator    |
| `RestingECG`     | Resting electrocardiogram result |
| `MaxHR`          | Maximum heart rate achieved      |
| `ExerciseAngina` | Exercise-induced angina          |
| `Oldpeak`        | ST depression                    |
| `ST_Slope`       | Slope of the ST segment          |
| `HeartDisease`   | Target variable                  |

The dataset contains both numerical and categorical variables, which are processed before model training.

---

## 🔎 Exploratory Data Analysis

The project begins with exploratory data analysis using:

* Pandas
* NumPy
* Matplotlib
* Seaborn

The dataset structure, dimensions, data types, distributions, and feature relationships are explored before building the models.

The dataset has:

* **918 observations**
* **12 columns**
* **7 numerical columns**
* **5 object/categorical columns**
* No missing values in the inspected dataset

---

## ⚙️ Data Preprocessing

The preprocessing pipeline includes:

1. Loading the dataset
2. Exploring the data
3. Encoding categorical variables
4. Separating features and target
5. Splitting data into training and testing sets
6. Applying `StandardScaler`
7. Training classification models

The train/test split uses:

* **80% training data**
* **20% testing data**
* `stratify=y`
* `random_state=42`

Feature scaling is performed using `StandardScaler` before model training.

---

## 🤖 Machine Learning Models

Five classification algorithms were evaluated:

* Logistic Regression
* K-Nearest Neighbors (KNN)
* Naive Bayes
* Decision Tree
* Support Vector Machine (SVM with RBF Kernel)

Each model was trained on the scaled training data and evaluated using:

* Accuracy
* F1 Score

---

## 🏆 Model Performance

| Model               |   Accuracy |   F1 Score |
| ------------------- | ---------: | ---------: |
| 🥇 **KNN**          | **88.59%** | **89.86%** |
| Logistic Regression |     87.50% |     88.78% |
| Naive Bayes         |     86.96% |     87.88% |
| SVM (RBF Kernel)    |     86.41% |     88.04% |
| Decision Tree       |     74.46% |     75.13% |

Based on the recorded evaluation results, **KNN achieved the highest accuracy and F1 score** among the tested models.

---

## 🥇 Final Model — KNN

The **K-Nearest Neighbors (KNN)** classifier was selected as the final model.

### Performance

**Accuracy:** `88.59%`

**F1 Score:** `89.86%`

The trained KNN model was exported using `joblib`, along with the fitted scaler and feature-column information, allowing the preprocessing and model to be reused later.

---

## 📁 Project Structure

```text
heart-disease-prediction-ml/
│
├── 📓 HeartdiseaseFinal.ipynb
├── 📊 heart.csv
│
├── 🤖 knn_heart_model.pkl
├── ⚙️ heart_scaler.pkl
├── 📋 heart_columns.pkl
│
└── 📄 README.md
```

### File Description

| File                      | Purpose                                                    |
| ------------------------- | ---------------------------------------------------------- |
| `HeartdiseaseFinal.ipynb` | Complete EDA, preprocessing, model training and evaluation |
| `heart.csv`               | Heart disease dataset                                      |
| `knn_heart_model.pkl`     | Trained KNN model                                          |
| `heart_scaler.pkl`        | Fitted feature scaler                                      |
| `heart_columns.pkl`       | Feature-column information used by the model               |
| `README.md`               | Project documentation                                      |

---

## 🛠️ Technologies Used

* **Python**
* **NumPy**
* **Pandas**
* **Matplotlib**
* **Seaborn**
* **Scikit-learn**
* **Joblib**
* **Jupyter Notebook / Google Colab**

---

## 🚀 How to Run

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/heart-disease-prediction-ml.git
cd heart-disease-prediction-ml
```

### 2. Install dependencies

```bash
pip install numpy pandas matplotlib seaborn scikit-learn joblib jupyter
```

### 3. Launch the notebook

```bash
jupyter notebook HeartdiseaseFinal.ipynb
```

Or open the notebook using **Google Colab**.

---

## 🔬 Machine Learning Workflow

```text
                 ┌──────────────────┐
                 │   Heart Dataset  │
                 └────────┬─────────┘
                          ↓
                 ┌──────────────────┐
                 │       EDA        │
                 └────────┬─────────┘
                          ↓
                 ┌──────────────────┐
                 │ Data Preprocess  │
                 │ & Encoding       │
                 └────────┬─────────┘
                          ↓
                 ┌──────────────────┐
                 │ Train / Test     │
                 │ Split            │
                 └────────┬─────────┘
                          ↓
                 ┌──────────────────┐
                 │ StandardScaler   │
                 └────────┬─────────┘
                          ↓
        ┌─────────────────┼─────────────────┐
        ↓                 ↓                 ↓
   Logistic           KNN             Naive Bayes
   Regression
        │                 │                 │
        └─────────────────┼─────────────────┘
                          ↓
                   Decision Tree
                          ↓
                       SVM
                          ↓
                 ┌──────────────────┐
                 │ Model Evaluation │
                 └────────┬─────────┘
                          ↓
                 🏆 Best Model: KNN
```

---

## 📈 Key Takeaways

* The project demonstrates a complete supervised Machine Learning workflow.
* Multiple classification algorithms were compared rather than relying on a single model.
* Feature scaling was applied before training the models.
* KNN produced the strongest recorded performance among the evaluated models.
* The final trained model, scaler, and feature information were saved for future reuse.

---

## 🔮 Future Improvements

Potential improvements for future versions include:

* Hyperparameter tuning for KNN
* Cross-validation
* ROC-AUC analysis
* Confusion matrix visualization
* Feature importance/interpretability analysis
* Pipeline-based preprocessing
* Model deployment using Streamlit or Flask
* REST API for predictions
* Docker-based deployment
* Automated model testing and CI/CD

---

## 👨‍💻 Author

**Your Name**

If you found this project useful, consider giving the repository a ⭐.

---

## 📜 License

This project is intended for educational and research purposes. Add an appropriate open-source license such as **MIT** if you want others to reuse and modify the project.
