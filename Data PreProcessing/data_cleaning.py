import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download("stopwords")
nltk.download("wordnet")
nltk.download("omw-1.4")

true = pd.read_csv("Data/True.csv")
fake = pd.read_csv("Data/Fake.csv")

true = true.drop_duplicates()
fake = fake.drop_duplicates()

true["label"] = 1
fake["label"] = 0

df = pd.concat([true,fake], ignore_index=True)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

df["content"] = df["title"] + " " + df["text"]
df = df[["content","label"]]

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = text.lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '',text)
    text = re.sub(r'<.*?>', '',text)
    text = re.sub(r'\s+', ' ',text).strip()
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)

    words = text.split()
    clean_words = []
    for word in words:
        if word not in stop_words and len(word)>2:
            clean_word = lemmatizer.lemmatize(word)
            clean_words.append(clean_word)

    cleaned_text = " ".join(clean_words)
    return cleaned_text

df["cleaned_text"] = df["content"].apply(clean_text)
df = df[["cleaned_text","label"]]
df.to_csv("Data/Cleaned_Data.csv",index=False)
print(df[["cleaned_text","label"]].head()) 