
import numpy as np, matplotlib.pyplot as plt
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score, confusion_matrix

def eval_and_report(name, y_true, y_pred, label_names=None):
    p = precision_score(y_true,y_pred,average='macro')*100
    r = recall_score(y_true,y_pred,average='macro')*100
    f = f1_score(y_true,y_pred,average='macro')*100
    a = accuracy_score(y_true,y_pred)*100
    print(f"\n{name} Accuracy  : {a:.2f}")
    print(f"{name} Precision : {p:.2f}")
    print(f"{name} Recall    : {r:.2f}")
    print(f"{name} F1 Score  : {f:.2f}")
    cm = confusion_matrix(y_true,y_pred)
    fig = plt.figure(figsize=(5,5))
    plt.imshow(cm, interpolation='nearest')
    plt.title(f"{name} Confusion Matrix")
    plt.colorbar()
    ticks = np.arange(cm.shape[0])
    if label_names is None: label_names = [str(i) for i in range(cm.shape[0])]
    plt.xticks(ticks,label_names,rotation=45)
    plt.yticks(ticks,label_names)
    plt.ylabel("True"); plt.xlabel("Predicted")
    plt.tight_layout(); plt.show()
    return {"accuracy":a,"precision":p,"recall":r,"f1":f}
