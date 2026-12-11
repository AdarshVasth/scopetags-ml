"""Train-only TF-IDF multilabel model with validation-only decision thresholds."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import f1_score, hamming_loss, accuracy_score, precision_recall_fscore_support
from dataset import LABELS

GRID=np.round(np.arange(.2,.81,.05),2)


def check_texts(texts):
    if isinstance(texts,str):raise ValueError('Supply a sequence of texts')
    texts=list(texts)
    if not 1<=len(texts)<=1000 or any(not isinstance(t,str) or not t.strip() or len(t)>2000 for t in texts):
        raise ValueError('Use 1–1000 nonblank texts, each at most 2000 characters')
    return texts


def check_labels(labels,n):
    y=np.asarray(labels)
    if y.shape!=(n,4) or not np.isin(y,[0,1]).all():raise ValueError('Expected one binary column per label')
    return y.astype(int)


def select_thresholds(y,probabilities):
    p=np.asarray(probabilities,dtype=float);y=check_labels(y,len(p))
    if p.shape!=y.shape or not len(y) or not np.isfinite(p).all() or ((p<0)|(p>1)).any():raise ValueError('Invalid label probabilities')
    thresholds=[]
    for j in range(4):
        scores=[f1_score(y[:,j],p[:,j]>=t,zero_division=0) for t in GRID]
        # Highest F1; ties prefer proximity to .5, then the larger threshold.
        winner=max(range(len(GRID)),key=lambda i:(scores[i],-abs(float(GRID[i])-.5),float(GRID[i])))
        thresholds.append(GRID[winner])
    return np.array(thresholds)


@dataclass
class ScopeTags:
    vectorizer: TfidfVectorizer
    classifier: OneVsRestClassifier
    thresholds: np.ndarray
    prevalence: np.ndarray

    def predict(self,texts):
        x=self.vectorizer.transform(check_texts(texts))
        p=self.classifier.predict_proba(x)
        return p,(p>=self.thresholds).astype(int),np.diff(x.indptr)>0


def fit(train_texts,train_labels,validation_texts,validation_labels):
    train=check_texts(train_texts);validation=check_texts(validation_texts)
    if set(train)&set(validation):raise ValueError('Training and validation texts must be disjoint')
    y=check_labels(train_labels,len(train));v=check_labels(validation_labels,len(validation))
    if any(len(np.unique(y[:,j]))!=2 or len(np.unique(v[:,j]))!=2 for j in range(4)):
        raise ValueError('Every label needs positive and negative training and validation examples')
    vectorizer=TfidfVectorizer(ngram_range=(1,2),min_df=1,sublinear_tf=True)
    x=vectorizer.fit_transform(train)
    classifier=OneVsRestClassifier(LogisticRegression(alpha=.125,max_iter=1000,solver='lbfgs')).fit(x,y)
    p=classifier.predict_proba(vectorizer.transform(validation))
    return ScopeTags(vectorizer,classifier,select_thresholds(v,p),y.mean(axis=0))


def train_dataset(data):
    tr=data[data.split=='train'];va=data[data.split=='validation']
    return fit(tr.text,tr[LABELS],va.text,va[LABELS])


def evaluate(model,data):
    test=data[data.split=='test'];y=check_labels(test[LABELS],len(test))
    p,pred,known=model.predict(test.text)
    baseline=np.tile((model.prevalence>=.5).astype(int),(len(test),1))
    rows=[]
    for name,guess in [('TF-IDF multilabel',pred),('Training prevalence',baseline)]:
        rows.append({'method':name,'micro_f1':float(f1_score(y,guess,average='micro',zero_division=0)),
                     'macro_f1':float(f1_score(y,guess,average='macro',zero_division=0)),
                     'subset_accuracy':float(accuracy_score(y,guess)), 'hamming_loss':float(hamming_loss(y,guess))})
    precision,recall,f1,support=precision_recall_fscore_support(y,pred,average=None,zero_division=0)
    per_label=pd.DataFrame({'label':LABELS,'precision':precision,'recall':recall,'f1':f1,'support':support,'threshold':model.thresholds})
    audit=test[['example_id','text']].copy()
    for j,label in enumerate(LABELS):
        audit[f'true_{label}']=y[:,j];audit[f'pred_{label}']=pred[:,j];audit[f'score_{label}']=p[:,j]
    return pd.DataFrame(rows),per_label,audit
