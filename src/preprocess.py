import re
import pandas as pd
import nltk

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

nltk.download("stopwords")

stop_words = set(stopwords.words("english"))
stemmer = PorterStemmer()


def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z]", " ", text)

    words = text.split()

    words = [stemmer.stem(word) for word in words if word not in stop_words]

    return " ".join(words)


def load_dataset(path):

    df = pd.read_csv(path)

    if "message" not in df.columns:
        df["message"] = df["message"].apply(clean_text)

    return df


def split_features(df):

    X = df["message"]
    y = df["label"]

    return X, y