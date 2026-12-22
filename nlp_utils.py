import re, string
from functools import lru_cache
import spacy
from spacy.lang.en.stop_words import STOP_WORDS
from nltk.stem import PorterStemmer

LABELS = {1: "World", 2: "Sports", 3: "Business", 4: "Sci/Tech"}
tokenizer = spacy.blank("en").tokenizer
stem = lru_cache(maxsize=200000)(PorterStemmer().stem)

def clean(text):
    text = text.lower()                                               # lowercasing
    text = re.sub(r"https?://\S+|<.*?>|&\w+;|#\d+;|\\", " ", text)    # regex
    text = text.translate(str.maketrans(string.punctuation, " " * len(string.punctuation)))
    return re.sub(r"[^a-z\s]", " ", text)

def tokens(text):
    return [t.text for t in tokenizer(clean(text)) if not t.is_space]

def preprocess(text):
    return " ".join(stem(w) for w in tokens(text) if w not in STOP_WORDS and len(w) > 1)
