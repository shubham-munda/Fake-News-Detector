# Fake-News-Detector
News article authenticity classifier using TF-IDF and Logistic Regression. Trains on a curated dataset to predict whether a news article is Real or Fake, with preprocessing, model training, and interactive prediction scripts.

**News Article Authenticity Classifier using TF-IDF and Logistic Regression**  

This project classifies news articles as **Real** or **Fake** using classical machine learning techniques. It demonstrates a complete pipeline including data preprocessing, feature extraction, model training, evaluation, and prediction on new articles.

---

## Features
- Text preprocessing: lowercase, URL removal, lemmatization, stopword filtering.
- TF-IDF feature extraction with unigram and bigram support.
- Logistic Regression classifier with balanced class handling.
- Evaluation metrics: accuracy, classification report, confusion matrix, confidence scores.
- Interactive prediction script for testing new articles.

---

## Project Structure
```
Fake-News-Detector/
├─ Data/ # Place your CSV datasets here
├─ Model/
│ ├─ logistic_model.pkl
│ ├─ tfidf_vectorizer.pkl
│ └─ train_logistic_model.py
├─ Preprocessing/
│ ├─ data_leakage_check.py
│ └─ data_cleaning.py
├─ Prediction/
│ └─ predict_news.py
├─ README.md
├─ requirements.txt
├─ .gitignore
└─ LICENSE
```
