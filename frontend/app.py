import os

import requests
import streamlit as st

API_BASE_URL = os.getenv("DATALENS_API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="DataLens AI")
st.title("DataLens AI")
st.write("Statistical dataset analysis backend is available for Phase 1.")

if st.button("Check backend health"):
    try:
        response = requests.get(f"{API_BASE_URL}/health", timeout=5)
        response.raise_for_status()
    except requests.RequestException as error:
        st.error(f"Could not reach the DataLens API: {error}")
    else:
        st.success(f"Backend status: {response.json().get('status', 'unknown')}")
