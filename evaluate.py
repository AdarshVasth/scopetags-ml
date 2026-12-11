import json
from pathlib import Path
from dataset import make_dataset,LABELS
from model import train_dataset,evaluate

if __name__=='__main__':
    out=Path(__file__).resolve().parent/'data';out.mkdir(exist_ok=True)
    data=make_dataset();model=train_dataset(data)
    summary,per_label,audit=evaluate(model,data)
    data.to_csv(out/'briefs.csv',index=False)
    audit.to_csv(out/'test_audit.csv',index=False,float_format='%.10f')
    per_label.to_csv(out/'per_label.csv',index=False,float_format='%.10f')
    result={'split_counts':{str(k):int(v) for k,v in data.split.value_counts().items()},
            'thresholds':dict(zip(LABELS,model.thresholds.tolist())),
            'vocabulary_size':len(model.vectorizer.vocabulary_),'results':summary.to_dict('records')}
    (out/'metrics.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
