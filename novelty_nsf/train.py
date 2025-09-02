
import os, argparse, pickle, numpy as np, tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from novelty_nsf.data import load_dataset, clean_text
from novelty_nsf.embed import Embedder
from novelty_nsf.utils import set_seed, ensure_dir, reshape_for_sequence
from novelty_nsf.models import build_lstm, build_bigru, build_cnn_bigru
from novelty_nsf.metrics import eval_and_report

LABEL_NAMES = ["Novelty Seeking","Non-Novelty Seeking"]

def main(args):
    set_seed(42); ensure_dir("models")
    df = load_dataset(args.data_csv)
    if 'label' not in df.columns: raise ValueError("Need 'label' column")
    texts = [clean_text(t) for t in df['content'].astype(str).tolist()]
    y = df['label'].to_numpy().reshape(-1,1)
    enc = OneHotEncoder(sparse_output=False); Y = enc.fit_transform(y)
    bert_cache,label_cache="models/bert_embeddings.npy","models/labels.npy"
    if os.path.exists(bert_cache) and os.path.exists(label_cache) and not args.recompute:
        X=np.load(bert_cache); Y=np.load(label_cache)
    else:
        emb = Embedder(args.model_name); X=emb.encode_texts(texts)
        np.save(bert_cache,X); np.save(label_cache,Y)
    X3=reshape_for_sequence(X,32)
    Xtr,Xte,ytr,yte=train_test_split(X3,Y,test_size=0.2,random_state=42,stratify=Y)
    input_shape=(Xtr.shape[1],Xtr.shape[2]); num_classes=Y.shape[1]
    lstm_path="models/lstm.keras"
    if not os.path.exists(lstm_path) or args.recompute:
        lstm=build_lstm(input_shape,num_classes)
        hist=lstm.fit(Xtr,ytr,validation_data=(Xte,yte),epochs=args.epochs,batch_size=args.batch_size,verbose=1)
        lstm.save(lstm_path); pickle.dump(hist.history,open("models/lstm_history.pkl","wb"))
    else: lstm=tf.keras.models.load_model(lstm_path)
    pred=lstm.predict(Xte); eval_and_report("BERT-LSTM", yte.argmax(1), pred.argmax(1), LABEL_NAMES)
    bigru_path="models/bigru.keras"
    if not os.path.exists(bigru_path) or args.recompute:
        bigru=build_bigru(input_shape,num_classes)
        hist=bigru.fit(Xtr,ytr,validation_data=(Xte,yte),epochs=args.epochs,batch_size=args.batch_size,verbose=1)
        bigru.save(bigru_path); pickle.dump(hist.history,open("models/bigru_history.pkl","wb"))
    else: bigru=tf.keras.models.load_model(bigru_path)
    pred=bigru.predict(Xte); eval_and_report("BERT-BiGRU", yte.argmax(1), pred.argmax(1), LABEL_NAMES)
    ext_path="models/extension.keras"
    if not os.path.exists(ext_path) or args.recompute:
        ext=build_cnn_bigru(input_shape,num_classes)
        hist=ext.fit(Xtr,ytr,validation_data=(Xte,yte),epochs=args.epochs,batch_size=args.batch_size,verbose=1)
        ext.save(ext_path); pickle.dump(hist.history,open("models/extension_history.pkl","wb"))
    else: ext=tf.keras.models.load_model(ext_path)
    pred=ext.predict(Xte); eval_and_report("BERT-CNN-BiGRU", yte.argmax(1), pred.argmax(1), LABEL_NAMES)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data_csv",default="data/processed.csv")
    p.add_argument("--model_name",default="nli-distilroberta-base-v2")
    p.add_argument("--epochs",type=int,default=10)
    p.add_argument("--batch_size",type=int,default=16)
    p.add_argument("--recompute",action="store_true")
    main(p.parse_args())
