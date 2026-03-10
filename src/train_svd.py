import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from imblearn.over_sampling import SMOTE

from utils import save_model, print_metrics


def train_svd_model():

    df = pd.read_csv("../data/processed/sms_cleaned.csv")

    X = df["message"]
    y = df["label"]

    vectorizer = TfidfVectorizer(max_features=5000)

    X_vec = vectorizer.fit_transform(X)

    svd = TruncatedSVD(n_components=300, random_state=42)

    X_svd = svd.fit_transform(X_vec)

    X_train, X_test, y_train, y_test = train_test_split(
        X_svd, y, test_size=0.2, random_state=42
    )

    smote = SMOTE(random_state=42)

    X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

    model = LogisticRegression(max_iter=300)

    model.fit(X_train_resampled, y_train_resampled)

    preds = model.predict(X_test)

    print_metrics(y_test, preds)

    save_model(model, "../models/svd_model.pkl")
    save_model(svd, "../models/svd_transformer.pkl")
    save_model(vectorizer, "../models/tfidf_vectorizer.pkl")


if __name__ == "__main__":

    train_svd_model()