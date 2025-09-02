
from string import punctuation
import re
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer, PorterStemmer
import nltk

for pkg in ["stopwords","wordnet","omw-1.4","punkt"]:
    try:
        nltk.data.find(f"corpora/{pkg}")
    except LookupError:
        nltk.download(pkg, quiet=True)

STOP = set(stopwords.words("english"))
LEMM = WordNetLemmatizer()
STEM = PorterStemmer()

def clean_text(text: str) -> str:
    if not isinstance(text,str):
        text = "" if text is None else str(text)
    text = text.strip().lower()
    tokens = re.findall(r"[a-zA-Z]+", text)
    filtered = []
    for tok in tokens:
        if tok in STOP or len(tok)<=1: continue
        tok = STEM.stem(tok)
        tok = LEMM.lemmatize(tok)
        filtered.append(tok)
    return " ".join(filtered)

def load_dataset(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if 'content' not in df.columns:
        raise ValueError("CSV must have a 'content' column")
    return df
