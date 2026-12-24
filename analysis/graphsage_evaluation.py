"""Original evaluation functions from amr_unitig_pipeline.py."""
import pandas as pd
import numpy as np
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    confusion_matrix, f1_score, precision_recall_curve, roc_auc_score, roc_curve,
)


def classification_metrics(y,prob):
    pred=(np.asarray(prob)>=.5).astype(int)
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return {"accuracy":float(accuracy_score(y,pred)),
        "balanced_accuracy":float(balanced_accuracy_score(y,pred)),
        "auroc":float(roc_auc_score(y,prob)) if len(np.unique(y))==2 else None,
        "auprc":float(average_precision_score(y,prob)) if len(np.unique(y))==2 else None,
        "f1":float(f1_score(y,pred,zero_division=0)),
        "sensitivity":float(tp/(tp+fn)) if tp+fn else None,
        "specificity":float(tn/(tn+fp)) if tn+fp else None,
        "tn":int(tn),"fp":int(fp),"fn":int(fn),"tp":int(tp),
        "n":len(y),"positive_prevalence":float(np.mean(y))}


def bootstrap_metrics(y,prob,groups,repeats,seed):
    rng=np.random.default_rng(seed);rows=[]
    units=np.unique(groups) if groups is not None else np.arange(len(y))
    for _ in range(repeats):
        draw=rng.choice(units,len(units),replace=True)
        idx=np.concatenate([np.flatnonzero(groups==g) for g in draw]) if groups is not None else draw.astype(int)
        if len(np.unique(y[idx]))<2:continue
        m=classification_metrics(y[idx],prob[idx])
        rows.append([m[k] for k in ["auroc","auprc","balanced_accuracy","f1"]])
    if len(rows)<20:return {"status":"too_few_valid_bootstrap_samples","valid_replicates":len(rows)}
    a=np.asarray(rows)
    return {"method":"cluster bootstrap" if groups is not None else "sample bootstrap",
        "conditional_on_fitted_models":True,"valid_replicates":len(rows),
        "intervals":{k:np.quantile(a[:,i],[.025,.975]).tolist()
            for i,k in enumerate(["auroc","auprc","balanced_accuracy","f1"])}}


def make_plots(out,predictions,y_test):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for name,prob in predictions.items():
        fpr,tpr,_=roc_curve(y_test,prob);precision,recall,_=precision_recall_curve(y_test,prob)
        axes[0].plot(fpr,tpr,label=name);axes[1].plot(recall,precision,label=name)
    axes[0].plot([0,1],[0,1],"k--",alpha=.4)
    axes[0].set(xlabel="False positive rate",ylabel="True positive rate",title="Held-out ROC")
    axes[1].axhline(y_test.mean(),color="gray",linestyle="--")
    axes[1].set(xlabel="Recall",ylabel="Precision",title="Held-out precision-recall")
    for ax in axes:ax.legend()
    fig.tight_layout();fig.savefig(out/"test_curves.png",dpi=160);plt.close(fig)
    histories=list(out.glob("*_history.csv"))
    fig,ax=plt.subplots(figsize=(8,4))
    for path in histories:
        h=pd.read_csv(path);ax.plot(h.epoch,h.val_loss,label=path.stem.replace("_history",""))
    ax.set(xlabel="Epoch",ylabel="Validation BCE",title="Validation learning curves");ax.legend(fontsize=7)
    fig.tight_layout();fig.savefig(out/"learning_curves.png",dpi=160);plt.close(fig)
