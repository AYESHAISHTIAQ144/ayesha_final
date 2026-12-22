import json, joblib, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from nlp_utils import preprocess, LABELS

def load(path):
    df = pd.read_csv(path)
    return (df["Title"] + " " + df["Description"]).map(preprocess), df["Class Index"]

X_train, y_train = load("train.csv")
X_test, y_test = load("test.csv")

model = Pipeline([
    ("tfidf", TfidfVectorizer(max_features=30000, ngram_range=(1, 2))),
    ("clf", LogisticRegression(C=4, max_iter=200)),
]).fit(X_train, y_train)

pred = model.predict(X_test)
names = list(LABELS.values())
metrics = {
    "accuracy": accuracy_score(y_test, pred),
    "report": classification_report(y_test, pred, target_names=names, output_dict=True),
    "confusion": confusion_matrix(y_test, pred).tolist(),
}
print("Accuracy:", metrics["accuracy"])
print(classification_report(y_test, pred, target_names=names))
print(confusion_matrix(y_test, pred))
joblib.dump(model, "model.joblib", compress=3)
json.dump(metrics, open("metrics.json", "w"))
