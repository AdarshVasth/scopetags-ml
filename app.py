import pandas as pd
import streamlit as st
from dataset import LABELS,make_dataset
from model import train_dataset,evaluate

st.set_page_config(page_title='ScopeTags ML',layout='wide')
st.title('ScopeTags ML')
st.write('Explore a small multilabel model for freelance web briefs. One brief can have several tags—or none.')
st.caption('Original template-generated examples; local TF-IDF and logistic classifiers. No client postings, API keys or paid inference.')

@st.cache_resource
def experiment():
    data=make_dataset();model=train_dataset(data)
    return model,evaluate(model,data)

model,(summary,per_label,audit)=experiment()
text=st.text_area('Brief to tag','Fix the React state bug and connect the REST API with fetch.',max_chars=2000,height=130)
if text.strip():
    p,decisions,known=model.predict([text])
    if known[0]:
        chosen=[label for label,flag in zip(LABELS,decisions[0]) if flag]
        st.success('Predicted tags: '+(', '.join(chosen) if chosen else 'none above the selected thresholds'))
        table=pd.DataFrame({'label':LABELS,'model_score':p[0],'validation_threshold':model.thresholds,'selected':decisions[0].astype(bool)})
        st.dataframe(table)
        st.bar_chart(table.set_index('label')[['model_score','validation_threshold']])
        st.download_button('Download this tag result',table.to_csv(index=False),'scope_tags.csv','text/csv')
    else:st.warning('No training vocabulary was recognized. No tags shown; this is not a supported input.')
else:st.info('Enter a brief to see predictions.')
st.caption('Scores are independent per-label estimates, not calibrated confidence; they need not sum to one. Recognized words do not prove that a brief is in scope.')
with st.expander('Evaluation and learning notes',expanded=True):
    st.dataframe(summary)
    st.dataframe(per_label)
    st.download_button('Download held-out audit',audit.to_csv(index=False),'test_audit.csv','text/csv')
    st.write('160 training, 48 validation and 32 test examples. Writing styles and phrase variants are separated by split. All 16 label combinations occur in each split. Thresholds are selected using validation F1; test labels are used only for evaluation.')
st.warning('An educational English keyword-based model, not a job eligibility or scope guarantee. Negation, indirect wording, unfamiliar stacks and real client briefs may be misread. Review tags yourself; no applications or messages are sent.')
