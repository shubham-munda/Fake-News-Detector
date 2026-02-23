import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

df = pd.read_csv("Data/Cleaned_Data.csv")

if "Unnamed: 0" in df.columns:
    df = df.drop(columns=["Unnamed: 0"])

x = df["cleaned_text"]
y = df["label"]

x_train,x_test,y_train,y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state = 42
)

x_train = x_train.fillna("")
x_test = x_test.fillna("")

vectorizer = TfidfVectorizer(max_features=5000)

x_train_tfidf = vectorizer.fit_transform(x_train)
x_test_tfidf = vectorizer.transform(x_test)

print("Training Data Shape : ",x_train_tfidf.shape)
print("Testing Data Shape : ",x_test_tfidf.shape)

model = LogisticRegression(max_iter=1000)
model.fit(x_train_tfidf,y_train)

y_pred = model.predict(x_test_tfidf)

print("\nAccuracy: ",accuracy_score(y_test,y_pred))
print("\nClassification Report: \n", classification_report(y_test, y_pred))
print("\nConfusion Matrix : \n",confusion_matrix(y_test, y_pred)) 

import joblib

joblib.dump(model,"logistic_model.pkl")
joblib.dump(vectorizer,"tfidf_vectorizer.pkl")