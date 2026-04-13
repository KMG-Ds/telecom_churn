"""Entrypoint for running the Streamlit churn dashboard.

Run:
    streamlit run streamlit_app.py
"""

from telco_churn.dashboard.app import run_dashboard


if __name__ == "__main__":
    run_dashboard()
