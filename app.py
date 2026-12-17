import streamlit as st
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
import pandas as pd
st.title('JA Health Analytics & AI Research')
st.subheader('Breast cancer classification — research demonstration')
st.warning('Educational prototype prepared December 2026. Not for diagnosis or clinical decisions. No patient inputs collected.')
d=load_breast_cancer(as_frame=True)
Xtr,Xte,ytr,yte=train_test_split(d.data,d.target,test_size=.25,random_state=42,stratify=d.target)
model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000)).fit(Xtr,ytr)
p=model.predict(Xte)
st.write('Public Wisconsin diagnostic dataset bundled with scikit-learn. Stratified 75/25 split; scaling fitted on training data only.')
st.dataframe(pd.DataFrame(classification_report(yte,p,target_names=d.target_names,output_dict=True)).T)
st.dataframe(pd.DataFrame(confusion_matrix(yte,p),index=d.target_names,columns=d.target_names))
st.caption('Single internal holdout only; no external validation, clinical utility or equivalence to the 2024 published study established.')
