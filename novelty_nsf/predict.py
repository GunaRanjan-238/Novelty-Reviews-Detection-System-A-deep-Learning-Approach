
import argparse, os, numpy as np, pandas as pd, tensorflow as tf
from novelty_nsf.data import load_dataset, clean_text
from novelty_nsf.embed import Embedder
from novelty_nsf.utils import reshape_for_sequence

LABEL_NAMES=["Novelty Seeking","Non-Novelty Seeking"]

def load_best_model():
    for p in ["models/extension.keras","models/bigru.keras","models/lstm.keras"]:
        if os.path.exists(p): return tf.keras.models.load_model(p)
    raise FileNotFoundError("No model found, train first.")

def predict_texts(texts, model_name="nli-distilroberta-base-v2"):
    emb=Embedder(model_name)
    X=emb.encode_texts([clean_text(t) for t in texts])
    X3=reshape_for_sequence(X,32)
    model=load_best_model(); probs=model.predict(X3)
    idx=probs.argmax(1)
    return [(t,LABEL_NAMES[i],float(probs[j,i])) for j,(t,i) in enumerate(zip(texts,idx))]

def main(args):
    if args.text:
        for t,l,p in predict_texts([args.text],args.model_name):
            print(f"{l} (p={p:.3f}) :: {t}")
    else:
        df=load_dataset(args.csv)
        rows=predict_texts(df['content'].tolist(),args.model_name)
        out=pd.DataFrame(rows,columns=["content","pred_label","pred_prob"])
        out.to_csv(args.out,index=False); print("Wrote",args.out)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--text")
    p.add_argument("--csv")
    p.add_argument("--out",default="predictions.csv")
    p.add_argument("--model_name",default="nli-distilroberta-base-v2")
    a=p.parse_args()
    if not a.text and not a.csv: p.error("Provide --text or --csv")
    main(a)
