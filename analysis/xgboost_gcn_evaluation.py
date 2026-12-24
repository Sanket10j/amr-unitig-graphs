"""Original evaluation functions from amr_research_pipeline.py."""
import json
from pathlib import Path
from sklearn.metrics import brier_score_loss, log_loss, classification_report
import numpy as np
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    confusion_matrix, f1_score, precision_recall_curve, roc_auc_score, roc_curve,
)


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False, default=str), encoding="utf8")


def metrics(y,prob):
    pred=np.asarray(prob)>=0.5
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return {"n":len(y),"positive":int(np.sum(y)),"accuracy":float(accuracy_score(y,pred)),
        "balanced_accuracy":float(balanced_accuracy_score(y,pred)),
        "auroc":float(roc_auc_score(y,prob)),"auprc":float(average_precision_score(y,prob)),
        "f1":float(f1_score(y,pred,zero_division=0)),"sensitivity":float(tp/(tp+fn)),
        "specificity":float(tn/(tn+fp)),"brier":float(brier_score_loss(y,prob)),
        "log_loss":float(log_loss(y,np.clip(prob,1e-7,1-1e-7),labels=[0,1])),
        "tn":int(tn),"fp":int(fp),"fn":int(fn),"tp":int(tp),"threshold":0.5}


def bootstrap_intervals(y,prob,groups,repetitions,seed):
    rng=np.random.default_rng(seed);estimates=[];n=len(y)
    unique=np.unique(groups) if groups is not None else None
    for _ in range(repetitions):
        if unique is None:idx=rng.integers(0,n,n)
        else:idx=np.concatenate([np.flatnonzero(groups==g) for g in rng.choice(unique,len(unique),replace=True)])
        if len(np.unique(y[idx]))<2:continue
        estimates.append(metrics(y[idx],prob[idx]))
    fields=["accuracy","balanced_accuracy","auroc","auprc","f1","sensitivity","specificity","brier"]
    intervals={}
    for key in fields:
        vals=[m[key] for m in estimates]
        intervals[key]=[float(v) for v in np.percentile(vals,[2.5,97.5])] if vals else [None,None]
    return {"method":"cluster bootstrap" if groups is not None else "sample bootstrap",
        "valid_draws":len(estimates),"requested_draws":repetitions,
        "clusters":int(len(unique)) if unique is not None else None,"confidence":0.95,
        "scope":"conditional on fitted models; not all model/feature-selection uncertainty",
        "intervals":intervals}


def save_figure(fig,path):
    fig.savefig(str(path)+".png",dpi=220,bbox_inches="tight",facecolor="white")
    fig.savefig(str(path)+".svg",bbox_inches="tight",facecolor="white")
    import matplotlib.pyplot as plt
    plt.close(fig)


def plot_style():
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size":10,"axes.titlesize":12,"axes.labelsize":10,
        "axes.spines.top":False,"axes.spines.right":False,"figure.dpi":110,
        "savefig.dpi":220,"font.family":"DejaVu Sans","pdf.fonttype":42})


def evaluation_figures(y,prob,split,out):
    import matplotlib.pyplot as plt
    from sklearn.calibration import calibration_curve
    plot_style();blue="#247BA0";orange="#D95F02"
    fig,ax=plt.subplots(1,3,figsize=(14,4),constrained_layout=True)
    fpr,tpr,_=roc_curve(y,prob);prec,rec,_=precision_recall_curve(y,prob)
    ax[0].plot(fpr,tpr,color=blue,lw=2,label=f"AUROC = {roc_auc_score(y,prob):.3f}")
    ax[0].plot([0,1],[0,1],"--",color="0.7");ax[0].set(xlabel="False-positive rate",ylabel="True-positive rate",title="ROC");ax[0].legend()
    ax[1].plot(rec,prec,color=orange,lw=2,label=f"AP = {average_precision_score(y,prob):.3f}")
    ax[1].axhline(np.mean(y),ls="--",color="0.6",label="Positive prevalence")
    ax[1].set(xlabel="Recall",ylabel="Precision",title="Precision–recall",ylim=(0,1.05));ax[1].legend()
    cm=confusion_matrix(y,prob>=.5,labels=[0,1]);ax[2].imshow(cm,cmap="Blues")
    for i in range(2):
        for j in range(2):ax[2].text(j,i,str(cm[i,j]),ha="center",va="center",fontsize=17,color="white" if cm[i,j]>cm.max()/2 else "black")
    ax[2].set(xticks=[0,1],yticks=[0,1],xticklabels=["0","1"],yticklabels=["0","1"],
        xlabel="Predicted label",ylabel="Observed label",title="Confusion matrix · threshold 0.5")
    fig.suptitle(f"{split.title()} · predefined seed ensemble · n={len(y)}")
    save_figure(fig,out/f"{split}_discrimination")
    fig,ax=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    fraction,mean=calibration_curve(y,prob,n_bins=5,strategy="quantile")
    ax[0].plot(mean,fraction,"o-",color=blue);ax[0].plot([0,1],[0,1],"--",color="0.6")
    ax[0].set(xlabel="Mean predicted probability",ylabel="Observed positive fraction",
        title=f"Reliability · Brier={brier_score_loss(y,prob):.3f}",xlim=(0,1),ylim=(0,1))
    for value,color in [(0,blue),(1,orange)]:
        ax[1].hist(prob[y==value],bins=np.linspace(0,1,11),alpha=.6,label=f"Observed {value}",color=color)
    ax[1].axvline(.5,color="0.3",ls="--");ax[1].set(xlabel="Predicted probability",ylabel="Genomes",title="Probability distribution")
    ax[1].legend();fig.suptitle(f"{split.title()} · descriptive calibration, no post-hoc fitting")
    save_figure(fig,out/f"{split}_calibration")


def save_evaluation(c,table,indices,prob,out,split):
    subset=table.iloc[indices].copy();subset["probability"]=prob;subset["prediction"]=(prob>=.5).astype(int)
    subset.to_csv(out/f"{split}_ensemble_predictions.tsv",sep="\t",index=False)
    y=subset.label.to_numpy()
    result=metrics(y,prob);write_json(out/f"{split}_metrics.json",result)
    write_json(out/f"{split}_classification_report.json",classification_report(y,prob>=.5,output_dict=True,zero_division=0))
    groups=subset.group.to_numpy() if "group" in subset else None
    write_json(out/f"{split}_intervals.json",bootstrap_intervals(y,prob,groups,c.bootstrap_replicates,c.split_seed))
    evaluation_figures(y,prob,split,out)
    return result
