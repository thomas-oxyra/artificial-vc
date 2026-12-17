import joblib
import streamlit as st
tfidf, modele = joblib.load("modele.joblib")
st.title("Le VC artificiel")
pitch = st.text_area("Pitche ta startup (en anglais)")
if pitch:
    vecteur = tfidf.transform([pitch])
    risque = modele.predict_proba(vecteur)[0, 1]
    st.metric("Score de risque", f"{risque * 100:.0f} /100")
    st.progress(float(risque))