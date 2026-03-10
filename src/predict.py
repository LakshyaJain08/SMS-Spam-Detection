import re
import sys
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

from utils import load_model


# Load trained model and vectorizer
vectorizer = load_model("../models/tfidf_vectorizer.pkl")
model = load_model("../models/xgboost_model.pkl")


# Initialize NLP tools
stop_words = set(stopwords.words("english"))
stemmer = PorterStemmer()


def preprocess_text(text):
    """
    Clean and preprocess input message
    """

    text = text.lower()

    text = re.sub(r"[^a-zA-Z]", " ", text)

    words = text.split()

    words = [stemmer.stem(word) for word in words if word not in stop_words]

    return " ".join(words)


def predict_message(message):
    """
    Predict whether a message is Spam or Ham
    """

    cleaned_message = preprocess_text(message)

    message_vec = vectorizer.transform([cleaned_message])

    prediction = model.predict(message_vec)[0]

    probability = model.predict_proba(message_vec)[0][1]

    if probability > 0.3:
        return "Spam", probability
    else:
        return "Ham", probability


# CLI usage
if __name__ == "__main__":

    if len(sys.argv) < 2:
        print("Usage: python predict.py \"your message here\"")
        sys.exit()

    # Allow multi-word messages
    message = " ".join(sys.argv[1:])

    label, prob = predict_message(message)

    print("\nMessage:", message)
    print("Prediction:", label)
    print("Spam Probability:", round(prob, 3))