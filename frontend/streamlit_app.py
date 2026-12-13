"""Streamlit frontend for the e-commerce search capstone.

    streamlit run frontend/streamlit_app.py

Pages: shopper search demo (calls the FastAPI service), business impact + ROI calculator,
search-quality evaluation, zero-result / unmet-demand insights, system status.
"""
import os
import sys

import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

st.set_page_config(page_title="Smart Search · Capstone", page_icon="🔎", layout="wide")

pages = {
    "Shop": [st.Page("views/search.py", title="Search", icon="🔎", default=True)],
    "Dashboard": [
        st.Page("views/business.py", title="Business impact", icon="📈"),
        st.Page("views/evaluation.py", title="Search quality", icon="🎯"),
        st.Page("views/demand.py", title="Zero results & demand", icon="📦"),
        st.Page("views/system.py", title="System", icon="⚙️"),
    ],
}
nav = st.navigation(pages)
with st.sidebar:
    st.caption("Problem Statement 13: dynamic e-commerce search and zero-result query resolution. "
               "Catalog: 16,000 real products from the Amazon US 2023 dataset (ODC-By). Search and click "
               "logs are simulated, so dashboard KPIs are offline estimates, not live results.")
nav.run()
