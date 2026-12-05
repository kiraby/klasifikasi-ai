"""CSS gaya iOS untuk aplikasi."""

import streamlit as st

_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"], .main {
    font-family: 'Poppins', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif !important;
    background-color: #f8fafc;
    color: #0f172a;
}

.ios-header, .ios-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 16px;
    box-shadow: 0 1px 3px rgba(0,0,0,0.03);
}
.ios-header { padding: 12px 20px; margin-bottom: 14px; }
.ios-header h3 { margin: 0; font-size: 1.15rem; font-weight: 700; }
.ios-header span { font-size: 0.78rem; color: #64748b; }
.ios-card { padding: 16px; margin: 10px 0 12px 0; }
.ios-card .eyebrow {
    font-size: 0.75rem; text-transform: uppercase; color: #64748b; font-weight: 600;
}

.stButton>button {
    background-color: #0071e3 !important;
    color: #ffffff !important;
    border-radius: 12px !important;
    padding: 0.55rem 1.4rem !important;
    font-weight: 600 !important;
    font-size: 0.88rem !important;
    border: none !important;
    box-shadow: 0 3px 10px rgba(0, 113, 227, 0.22) !important;
    transition: all 0.15s ease !important;
    font-family: 'Poppins', sans-serif !important;
}
.stButton>button:hover {
    background-color: #005bb5 !important;
    box-shadow: 0 4px 14px rgba(0, 113, 227, 0.35) !important;
}

.badge {
    display: inline-block; margin-top: 4px; padding: 6px 14px;
    border-radius: 9999px; font-weight: 700; font-size: 1.15rem;
}
.badge-real   { background: #ecfdf5; color: #065f46; border: 1px solid #a7f3d0; }
.badge-ai     { background: #fef2f2; color: #991b1b; border: 1px solid #fecaca; }
.badge-ambigu { background: #fffbeb; color: #92400e; border: 1px solid #fde68a; }

.model-card {
    background: white; border: 1px solid #e2e8f0; border-radius: 12px; padding: 12px;
}
.model-card .title { font-weight: 700; font-size: 0.9rem; }
.model-card .meta  { font-size: 0.72rem; color: #64748b; }
.model-card .label { font-weight: 700; margin: 6px 0; }
.model-card .probs { font-size: 0.75rem; }
</style>
"""


def apply_styles() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)
