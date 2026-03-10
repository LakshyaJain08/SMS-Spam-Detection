import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

from imblearn.over_sampling import SMOTE

from utils import save_model, print_metrics


def train_naive_bayes():

    df = pd.read_csv("../data/processed/sms_cleaned.csv")

    X = df["message"]
    y = df["label"]

    vectorizer = TfidfVectorizer(max_features=5000)

    X_vec = vectorizer.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_vec, y, test_size=0.2, random_state=42
    )

    smote = SMOTE(random_state=42)

    X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

    model = MultinomialNB()

    model.fit(X_train_resampled, y_train_resampled)

    preds = model.predict(X_test)

    print_metrics(y_test, preds)

    save_model(model, "../models/naive_bayes.pkl")
    save_model(vectorizer, "../models/tfidf_vectorizer.pkl")


if __name__ == "__main__":

    train_naive_bayes()