"""Lab Final Tasks 1-5. Run: python lab_tasks.py"""
import json, joblib, pandas as pd, spacy
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from nlp_utils import clean, tokens, preprocess, LABELS

samples = [
    "Apple unveils a new computer chip at its headquarters in California.",
    "Pakistan won the cricket match against Australia in Lahore on Sunday.",
    "Oil prices rose as Wall Street investors worried about the economy.",
]

print("\n=== TASK 1: PREPROCESSING ===")
for s in samples:
    print("\nOriginal:", s, "\nCleaned:", clean(s), "\nTokens:", tokens(s), "\nFinal:", preprocess(s))

docs = [preprocess(s) for s in samples]
for name, vec in [("BoW", CountVectorizer()), ("TF-IDF", TfidfVectorizer())]:
    print(f"\n=== TASK 2: {name} ===")
    m = vec.fit_transform(docs)
    print(pd.DataFrame(m.toarray(), columns=vec.get_feature_names_out()).T.round(3).to_string())

print("\n=== TASK 3: POS and NER ===")
nlp = spacy.load("en_core_web_sm")
for s in samples:
    d = nlp(s)
    print("\n" + s)
    print("POS:", [(t.text, t.pos_) for t in d])
    print("NER:", [(e.text, e.label_) for e in d.ents])

print("\n=== TASK 4: CLASSIFICATION ===")
model = joblib.load("model.joblib")
for s, p in zip(samples, model.predict(docs)):
    print(LABELS[p], "<-", s)

print("\n=== TASK 5: EVALUATION ===")
m = json.load(open("metrics.json"))
print("Accuracy:", round(m["accuracy"], 4))
print(pd.DataFrame(m["report"]).T.round(3))
print(pd.DataFrame(m["confusion"], index=LABELS.values(), columns=LABELS.values()))

while (s := input("\nNew text (Enter = exit): ").strip()):
    print("Prediction:", LABELS[model.predict([preprocess(s)])[0]])
