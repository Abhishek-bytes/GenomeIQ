"""
app.py — Streamlit entry point.
Run:  streamlit run app.py
"""
import streamlit as st

st.set_page_config(
    page_title="Genetic Disorder Predictor",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS
with open("assets/style.css") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# Navigation
pg = st.navigation([
    st.Page("pages/01_home.py",    title="Predict",     icon="🏠"),
    st.Page("pages/02_results.py", title="Results",     icon="📊"),
    st.Page("pages/03_explain.py", title="Explanation", icon="🔍"),
    st.Page("pages/04_about.py",   title="About",       icon="📖"),
])
pg.run()
