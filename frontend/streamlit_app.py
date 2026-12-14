"""Streamlit frontend for the e-commerce search capstone.

    streamlit run frontend/streamlit_app.py

Pages: overview, search demo (calls the FastAPI service), money (business impact and ROI),
search quality, missed searches (zero results and unmet demand), and the system underneath.
"""
import os
import sys

import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import footer, inject_css  # noqa: E402

st.set_page_config(page_title="Smart Search · Capstone", page_icon=":material/search:", layout="wide")
inject_css()

nav = st.navigation([
    st.Page("views/overview.py", title="Overview", icon=":material/home:", default=True),
    st.Page("views/search.py", title="Try it", icon=":material/search:"),
    st.Page("views/business.py", title="Money", icon=":material/payments:"),
    st.Page("views/evaluation.py", title="Quality", icon=":material/target:"),
    st.Page("views/demand.py", title="Missed searches", icon=":material/search_off:"),
    st.Page("views/system.py", title="Under the hood", icon=":material/dns:"),
], position="top")
nav.run()
footer()
