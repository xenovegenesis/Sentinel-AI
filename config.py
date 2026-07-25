import streamlit as st
import os

def setup_page():
    st.set_page_config(
        page_title="Sentinel AI Studio",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded"
    )

def load_css():
    css_path = os.path.join("assets", "styles.css")
    if os.path.exists(css_path):
        with open(css_path, "r", encoding="utf-8") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
    else:
        st.warning("⚠️ Warning: `assets/styles.css` not found. Running with standard styles.")