import json, joblib, pandas as pd, spacy, streamlit as st
from nlp_utils import preprocess, tokens, LABELS

st.set_page_config(page_title="News Classifier", page_icon="📰")

@st.cache_resource
def load():
    return joblib.load("model.joblib"), spacy.load("en_core_web_sm"), json.load(open("metrics.json"))

model, nlp, metrics = load()
names = list(LABELS.values())
st.title("📰 Multiclass News Classifier")
text = st.text_area("Enter English news text", "Apple unveils a new iPhone chip in California.")
t1, t2, t3 = st.tabs(["Prediction", "Linguistic Analysis", "Evaluation"])

with t1:
    if st.button("Classify", type="primary"):
        x = preprocess(text)
        if model["tfidf"].transform([x]).nnz == 0:
            st.warning("No known words found. Please enter a longer English news text.")
        else:
            prob = model.predict_proba([x])[0]
            st.success(f"Category: {LABELS[model.classes_[prob.argmax()]]} ({prob.max():.1%})")
            st.bar_chart(pd.Series(prob, index=names))
            st.write("Tokens:", tokens(text))
            st.write("Preprocessed:", x)

with t2:
    doc = nlp(text)
    st.subheader("POS Tags")
    st.dataframe(pd.DataFrame([(t.text, t.pos_, t.tag_) for t in doc], columns=["Token", "POS", "Tag"]))
    st.subheader("Named Entities")
    st.dataframe(pd.DataFrame([(e.text, e.label_) for e in doc.ents], columns=["Entity", "Label"]))

with t3:
    st.metric("Test Accuracy", f"{metrics['accuracy']:.2%}")
    st.dataframe(pd.DataFrame(metrics["report"]).T)
    st.write("Confusion Matrix (rows = actual, columns = predicted)")
    st.dataframe(pd.DataFrame(metrics["confusion"], index=names, columns=names))
