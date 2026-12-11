import numpy as np
import pandas as pd
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.multiclass import OneVsRestClassifier
from dataset import make_dataset,LABELS
from model import train_dataset,fit,select_thresholds,evaluate,GRID,check_texts

@pytest.fixture(scope='module')
def experiment():
    data=make_dataset()
    return data,train_dataset(data)


def test_dataset_split_groups_and_combinations():
    d=make_dataset()
    assert d.split.value_counts().to_dict()=={'train':160,'validation':48,'test':32}
    assert d.example_id.is_unique and d.text.is_unique
    for left,right in [('train','validation'),('train','test'),('validation','test')]:
        assert set(d[d.split==left].style_group).isdisjoint(d[d.split==right].style_group)
    for _,group in d.groupby('split'):
        assert len(group[LABELS].drop_duplicates())==16
        assert ((group[LABELS]==0)|(group[LABELS]==1)).all().all()
    pd.testing.assert_frame_equal(d,make_dataset())


def test_threshold_f1_and_tie_policy():
    y=np.array([[1]*4,[1]*4,[0]*4,[0]*4])
    p=np.array([[.7]*4,[.6]*4,[.4]*4,[.1]*4])
    np.testing.assert_allclose(select_thresholds(y,p),[.5]*4)
    # Independent brute-force confusion counts, not sklearn's F1 implementation.
    y=np.array([[1,0,1,0],[0,1,0,1],[1,1,0,0],[0,0,1,1]])
    p=np.array([[.25,.2,.8,.4],[.1,.35,.3,.9],[.4,.7,.2,.1],[.2,.1,.45,.6]])
    actual=select_thresholds(y,p)
    for j,t in enumerate(actual):
        scores=[]
        for cut in GRID:
            guess=p[:,j]>=cut;tp=np.sum(guess & (y[:,j]==1));fp=np.sum(guess & (y[:,j]==0));fn=np.sum(~guess & (y[:,j]==1))
            score=2*tp/(2*tp+fp+fn) if (2*tp+fp+fn) else 0
            scores.append((score,-abs(float(cut)-.5),float(cut)))
        assert t==max(scores)[2]
    with pytest.raises(ValueError):select_thresholds(y,np.full((4,4),np.nan))


def test_only_training_fit_and_validation_thresholds(monkeypatch):
    d=make_dataset();tr=d[d.split=='train'];va=d[d.split=='validation']
    vector_calls=[];classifier_calls=[]
    vf,cf=TfidfVectorizer.fit_transform,OneVsRestClassifier.fit
    def vector_spy(self,texts,*args,**kwargs):
        vector_calls.append(list(texts));return vf(self,texts,*args,**kwargs)
    def classifier_spy(self,x,y,*args,**kwargs):
        classifier_calls.append(np.asarray(y).copy());return cf(self,x,y,*args,**kwargs)
    monkeypatch.setattr(TfidfVectorizer,'fit_transform',vector_spy)
    monkeypatch.setattr(OneVsRestClassifier,'fit',classifier_spy)
    m=train_dataset(d)
    assert vector_calls==[list(tr.text)] and len(classifier_calls)==1
    np.testing.assert_array_equal(classifier_calls[0],tr[LABELS].to_numpy())
    vp=m.classifier.predict_proba(m.vectorizer.transform(va.text))
    np.testing.assert_array_equal(m.thresholds,select_thresholds(va[LABELS],vp))
    evaluate(m,d)
    assert len(vector_calls)==len(classifier_calls)==1
    assert 'weekend' not in m.vectorizer.vocabulary_ # test-only context


def test_probabilities_multiple_tags_and_unseen_vocabulary(experiment):
    _,m=experiment
    p,pred,known=m.predict(['Fix React components and integrate REST API fetch JSON responses.', 'zxqvplmn rtyuio'])
    assert p.shape==(2,4) and np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
    assert pred[0,0]==pred[0,2]==1 and known.tolist()==[True,False]
    assert all(est.n_iter_[0]<1000 for est in m.classifier.estimators_)
    # Multilabel probabilities are marginal estimates; they need not sum to one.
    assert not np.allclose(p.sum(axis=1),1)


def test_metrics_from_exported_predictions(experiment):
    d,m=experiment;summary,per,audit=evaluate(m,d)
    true=audit[[f'true_{label}' for label in LABELS]].to_numpy()
    pred=audit[[f'pred_{label}' for label in LABELS]].to_numpy()
    row=summary.set_index('method').loc['TF-IDF multilabel']
    assert row.hamming_loss==np.mean(true!=pred)
    assert row.subset_accuracy==np.mean(np.all(true==pred,axis=1))
    tp=np.sum((true==1)&(pred==1));fp=np.sum((true==0)&(pred==1));fn=np.sum((true==1)&(pred==0))
    assert row.micro_f1==pytest.approx(2*tp/(2*tp+fp+fn))
    assert row.macro_f1==pytest.approx(per.f1.mean())
    assert len(audit)==32 and per.support.tolist()==[16]*4
    baseline=summary.set_index('method').loc['Training prevalence']
    assert baseline.hamming_loss==.5 and baseline.subset_accuracy==1/16


def test_reproducibility_and_ids_do_not_enter_features(experiment):
    d,m=experiment;other=d.copy();other.example_id='changed'
    repeat=train_dataset(other)
    np.testing.assert_allclose(m.predict(['React component fix'])[0],repeat.predict(['React component fix'])[0])
    tr=d[d.split=='train'];va=d[d.split=='validation']
    with pytest.raises(ValueError):fit(tr.text,tr[LABELS],tr.text.iloc[:16],tr[LABELS].iloc[:16])
    with pytest.raises(ValueError):fit(tr.text,np.zeros((160,4)),va.text,va[LABELS])


@pytest.mark.parametrize('texts',[[],[''],['   '],['x'*2001],[None],'single string'])
def test_input_validation(texts):
    with pytest.raises(ValueError):check_texts(texts)
