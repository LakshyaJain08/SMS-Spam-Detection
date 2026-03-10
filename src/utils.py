import joblib


def save_model(model, path):

    joblib.dump(model, path)


def load_model(path):

    return joblib.load(path)


def print_metrics(y_true, y_pred):

    from sklearn.metrics import classification_report, confusion_matrix

    print("Confusion Matrix")
    print(confusion_matrix(y_true, y_pred))

    print("\nClassification Report")
    print(classification_report(y_true, y_pred))