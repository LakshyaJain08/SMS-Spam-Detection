import pandas as pd
import optuna

from xgboost import XGBClassifier

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, cross_val_score

from imblearn.over_sampling import SMOTE

from utils import save_model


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


def objective(trial):

    params = {

        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3),
        "n_estimators": trial.suggest_int("n_estimators", 100, 500),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "use_label_encoder": False,
        "eval_metric": "logloss",
    }

    model = XGBClassifier(**params)

    score = cross_val_score(
        model,
        X_train_resampled,
        y_train_resampled,
        cv=3,
        scoring="f1"
    ).mean()

    return score


def train_xgboost():

    study = optuna.create_study(direction="maximize")

    study.optimize(objective, n_trials=20)

    best_params = study.best_params

    model = XGBClassifier(
        **best_params,
        use_label_encoder=False,
        eval_metric="logloss"
    )

    model.fit(X_train_resampled, y_train_resampled)

    save_model(model, "../models/xgboost_model.pkl")
    save_model(vectorizer, "../models/tfidf_vectorizer.pkl")


if __name__ == "__main__":

    train_xgboost()