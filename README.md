# SMS Spam Classifier

## Overview

This project builds a machine learning system that automatically classifies SMS messages as **Spam** or **Ham (legitimate message)**.
The system uses Natural Language Processing (NLP) techniques and multiple machine learning algorithms to detect spam patterns in text messages.

The goal of this project is to design a **robust spam detection pipeline**, evaluate multiple models, and deploy a prediction system that can classify new SMS messages efficiently.

---

# Objective

The objective of this project is to:

* Build a machine learning model capable of detecting SMS spam messages.
* Apply natural language processing techniques to transform text data into numerical features.
* Compare multiple machine learning algorithms to determine the best performing model.
* Handle class imbalance using SMOTE.
* Tune model hyperparameters using Optuna.
* Provide a production-ready inference pipeline that can classify messages via command line.

---

# Dataset

The dataset contains SMS messages labeled as:

* **Spam** – unsolicited or promotional messages
* **Ham** – legitimate personal or transactional messages

Typical dataset characteristics:

* Total messages: ~5500
* Ham messages: ~4800
* Spam messages: ~700
* Problem type: Binary classification

Due to the imbalance between spam and ham messages, the project uses **SMOTE (Synthetic Minority Oversampling Technique)** to balance the training data.

---

# Project Structure

```
sms-spam-classifier
│
├── data
│   ├── raw
│   └── processed
│
├── notebooks
│   ├── 01_data_cleaning.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_naive_bayes.ipynb
│   ├── 04_svd_model.ipynb
│   └── 05_xgboost_model.ipynb
│
├── src
│   ├── preprocess.py
│   ├── train_nb.py
│   ├── train_svd.py
│   ├── train_xgboost.py
│   ├── predict.py
│   └── utils.py
│
├── models
│
├── outputs
│   └── figures
│
├── requirements.txt
└── README.md
```

---

# Data Preprocessing

The following preprocessing steps were applied:

1. Convert text to lowercase
2. Remove punctuation and non-alphabetic characters
3. Remove stopwords
4. Apply stemming using Porter Stemmer
5. Transform text using **TF-IDF vectorization**

This converts raw text messages into numerical features suitable for machine learning algorithms.

---

# Exploratory Data Analysis

Exploratory analysis was performed to understand dataset characteristics:

Key analyses included:

* Class distribution (Spam vs Ham)
* Message length distribution
* Word frequency analysis
* Word clouds for spam and ham messages

EDA visualizations are stored in:

```
outputs/figures
```

---

# Handling Class Imbalance

The dataset contains significantly fewer spam messages compared to ham messages.

To address this issue, the project uses:

**SMOTE (Synthetic Minority Oversampling Technique)**

SMOTE generates synthetic samples of the minority class to improve model learning.

---

# Models Implemented

Multiple machine learning models were trained and evaluated:

### 1. Naive Bayes

Multinomial Naive Bayes is a strong baseline model commonly used for text classification.

Advantages:

* Fast training
* Works well with word frequency features
* Effective for NLP problems

---

### 2. SVD-Based Model

A latent factor model using **Singular Value Decomposition (SVD)** was implemented using the Surprise library.

Key aspects:

* Matrix factorization
* Hyperparameter tuning using Optuna
* Ranking evaluation using Precision@K and Recall@K

---

### 3. XGBoost

Gradient boosted decision trees were trained using XGBoost.

Advantages:

* Handles complex patterns
* Strong performance on tabular features
* Robust to feature interactions

Hyperparameters were tuned using **Optuna** to optimize performance.

---

# Model Evaluation

Models were evaluated using multiple performance metrics.

## Classification Metrics

* Accuracy
* Precision
* Recall
* F1 Score
* Confusion Matrix
* ROC-AUC

These metrics evaluate the classification performance of the models.

---

## Ranking Metrics (SVD Model)

For the SVD model, ranking-based metrics were used:

* Precision@K
* Recall@K

These metrics evaluate the model's ability to retrieve relevant items in top predictions.

---

# Model Comparison

The models were compared based on their evaluation metrics.

| Model       | Key Strength                    |
| ----------- | ------------------------------- |
| Naive Bayes | Strong baseline for NLP         |
| SVD         | Latent semantic representation  |
| XGBoost     | Best classification performance |

After comparing the results, **XGBoost achieved the best overall performance** in terms of classification accuracy and F1-score.

Therefore, the **XGBoost model was selected as the final model for deployment**.

---

# Running the Project

## 1. Clone the Repository

```
git clone https://github.com/yourusername/sms-spam-classifier.git
cd sms-spam-classifier
```

---

## 2. Install Dependencies

```
pip install -r requirements.txt
```

---

## 3. Train Models (Optional)

Run the training scripts:

```
python src/train_nb.py
python src/train_svd.py
python src/train_xgboost.py
```

---

## 4. Predict Spam Messages

The project includes a CLI prediction tool.

Run:

```
python src/predict.py "Free lottery money claim now"
```

Example output:

```
Message: Free lottery money claim now
Prediction: Spam
```

---

## Example Predictions

```
python src/predict.py "Congratulations! You have won a free prize"

Prediction: Spam
```

```
python src/predict.py "Hey are we meeting tomorrow?"

Prediction: Ham
```

---

# Technologies Used

* Python
* Scikit-learn
* XGBoost
* Optuna
* NLTK
* Surprise
* Pandas
* NumPy
* Matplotlib
* Seaborn

---

# Key Features

* End-to-end NLP pipeline
* Multiple ML models
* Hyperparameter tuning
* Class imbalance handling
* CLI prediction interface
* Modular project structure

---

# Future Improvements

Possible enhancements include:

* Deep learning models such as LSTM or BERT
* REST API deployment using FastAPI
* Docker containerization
* Real-time spam detection service

---

# Author

Lakshya Jain
Machine Learning & Data Science Enthusiast

---
