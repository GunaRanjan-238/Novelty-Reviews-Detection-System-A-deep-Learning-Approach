
import numpy as np
from sentence_transformers import SentenceTransformer

DEFAULT_MODEL = "nli-distilroberta-base-v2"

class Embedder:
    def __init__(self, model_name: str = DEFAULT_MODEL):
        self.model = SentenceTransformer(model_name)
    def encode_texts(self, texts):
        return self.model.encode(texts, convert_to_numpy=True, show_progress_bar=True)
