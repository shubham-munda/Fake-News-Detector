import joblib 
import pandas as pd 
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

model = joblib.load("Model/logistic_model.pkl")
vectorizer = joblib.load("Model/tfidf_vectorizer.pkl")

def data_processing(text):

    text = text.lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '',text)
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'\s+', ' ',text).strip()
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)

    words = text.split()
    clean_words = []
    for word in words:
        if word not in stop_words and len(word) > 2:
            base_word = lemmatizer.lemmatize(word)
            clean_words.append(base_word)

    cleaned_text = " ".join(clean_words)

    return predict_news(cleaned_text)

def predict_news(text):
    vect = vectorizer.transform([text])
    proba = model.predict_proba(vect)[0]
    
    print("Confidence Fake:", round(proba[0],3))
    print("Confidence Real:", round(proba[1],3))
    
    return "Real" if proba[1] > 0.5 else "Fake"

while True:
    news = input("Enter News text (or 'exit' to quit): ")
    if news.lower() == "exit":
        break
    print("Prediction :  ",data_processing(news))