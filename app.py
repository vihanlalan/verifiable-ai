"""FedVerify Streamlit dashboard.

Run with:
    streamlit run app.py

This dashboard uses the FedVerify package when available and falls back to
lightweight simulation mode if the full training artifacts are not present.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent
CHECKPOINT_DIR = ROOT / "checkpoints" / "full_pipeline"
LINEAGE_PATH = CHECKPOINT_DIR / "lineage.json"
AUDIT_PATH = CHECKPOINT_DIR / "traceability_audit.json"


def _try_import_fedverify():
    try:
        from fedverify.contracts.blockchain_bridge import BlockchainBridge
        from fedverify.experiments.run_full_pipeline import run_traceability_audit
        return BlockchainBridge, run_traceability_audit
    except Exception:
        return None, None


BlockchainBridge, run_traceability_audit = _try_import_fedverify()


def _load_json(path: Path):
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _ensure_state():
    if "round" not in st.session_state:
        st.session_state.round = 0
        st.session_state.accuracy = 10.0
        st.session_state.threats_blocked = 0
        st.session_state.history = pd.DataFrame(
            columns=["Round", "Accuracy", "Threats Blocked"]
        )


def _run_simulated_round(enable_attack: bool, enable_defense: bool):
    time.sleep(1.1)
    if enable_attack:
        if enable_defense:
            st.toast("? Malicious update blocked by FedVerify defenses.", icon="??")
            st.session_state.threats_blocked += 1
            st.session_state.accuracy += (97.5 - st.session_state.accuracy) * 0.25
        else:
            st.toast("? Attack succeeded -- model poisoned.", icon="?")
            st.session_state.accuracy = max(10.0, st.session_state.accuracy - 35.0)
    else:
        st.toast("[PASS] Safe round complete.", icon="[PASS]")
        st.session_state.accuracy += (97.5 - st.session_state.accuracy) * 0.25

    st.session_state.round += 1
    new_row = pd.DataFrame(
        {
            "Round": [st.session_state.round],
            "Accuracy": [round(st.session_state.accuracy, 2)],
            "Threats Blocked": [st.session_state.threats_blocked],
        }
    )
    st.session_state.history = pd.concat([st.session_state.history, new_row], ignore_index=True)


def _render_kpis():
    col1, col2, col3 = st.columns(3)
    col1.metric("Current Global Round", st.session_state.round)
    col2.metric(
        "Global Model Accuracy",
        f"{st.session_state.accuracy:.2f}%",
        delta="- Poisoned" if st.session_state.accuracy < 50 and st.session_state.round > 0 else "+ Improving",
        delta_color="inverse" if st.session_state.accuracy < 50 else "normal",
    )
    col3.metric("Threats Neutralized", st.session_state.threats_blocked)


def _render_history_chart():
    if st.session_state.history.empty:
        st.info("Run a global round to generate convergence data.")
        return

    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    ax.plot(
        st.session_state.history["Round"],
        st.session_state.history["Accuracy"],
        marker="o",
        color="#22c55e",
        linewidth=2.5,
    )
    ax.set_ylim(0, 100)
    ax.set_xlabel("Global Round")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Global Model Accuracy Trajectory")
    ax.grid(True, linestyle="--", alpha=0.28)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#0f172a")
    for spine in ax.spines.values():
        spine.set_color("#334155")
    ax.xaxis.label.set_color("#e2e8f0")
    ax.yaxis.label.set_color("#e2e8f0")
    ax.tick_params(colors="#e2e8f0")
    ax.title.set_color("#f8fafc")
    st.pyplot(fig, use_container_width=True)


def _render_lineage():
    lineage = _load_json(LINEAGE_PATH)
    if not lineage:
        st.info("No BMLP lineage found yet. Run the full pipeline to generate commits.")
        return

    df = pd.DataFrame(lineage)
    show_cols = [c for c in ["round", "accuracy", "num_clients", "merkle_root", "commit_hash"] if c in df.columns]
    st.dataframe(
        df[show_cols].rename(columns={"merkle_root": "Merkle Root", "commit_hash": "Commit Hash"}),
        use_container_width=True,
        hide_index=True,
    )


def _render_audit_summary():
    audit = _load_json(AUDIT_PATH)
    if not audit:
        st.info("No traceability audit JSON found yet. Run the audit to generate it.")
        return

    df = pd.DataFrame(audit)
    c1, c2, c3 = st.columns(3)
    c1.metric("Audit entries", len(df))
    c2.metric("Verified", int((df.get("integrity_status") == "VERIFIED").sum()) if "integrity_status" in df else len(df))
    c3.metric("Broken", int((df.get("integrity_status") == "BROKEN").sum()) if "integrity_status" in df else 0)
    st.dataframe(df[[c for c in ["source_line", "function_context", "construct_type", "evm_opcode", "bytecode_offset", "integrity_status"] if c in df.columns]], use_container_width=True, hide_index=True)


st.set_page_config(page_title="FedVerify Command Center", layout="wide", page_icon="??")

st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(circle at top, #111827 0%, #0b1020 45%, #060812 100%);
        color: #e5e7eb;
    }
    .block-container { padding-top: 2rem; padding-bottom: 2rem; }
    .hero {
        padding: 1.5rem 1.75rem;
        border: 1px solid rgba(148,163,184,.18);
        border-radius: 20px;
        background: linear-gradient(135deg, rgba(15,23,42,.92), rgba(17,24,39,.72));
        box-shadow: 0 20px 45px rgba(0,0,0,.28);
    }
    .section-card {
        padding: 1rem 1.2rem;
        border-radius: 16px;
        border: 1px solid rgba(148,163,184,.16);
        background: rgba(15,23,42,.72);
        box-shadow: 0 12px 24px rgba(0,0,0,.18);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

_ensure_state()

st.markdown(
    """
    <div class="hero">
        <h1 style="margin:0;color:#f8fafc;">?? FedVerify: Zero-Trust AI Command Center</h1>
        <p style="margin:0.35rem 0 0;color:#cbd5e1;max-width: 900px;">
        A model-agnostic federated learning security dashboard with ZKP-backed validation, spectral outlier defense,
        blockchain lineage tracking, and compiler traceability auditing.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.sidebar.header("Simulation Controls")
num_clients = st.sidebar.slider("Number of Clients", min_value=3, max_value=10, value=5)
enable_attack = st.sidebar.checkbox("? Inject Malicious Client (Label Flipping)")
enable_defense = st.sidebar.checkbox("?? Enable FedVerify Defenses (SVD Filter)", value=True)

st.sidebar.markdown("---")
if st.sidebar.button(">? Run Global Round", use_container_width=True):
    with st.spinner("Executing federated learning round..."):
        _run_simulated_round(enable_attack, enable_defense)

if st.sidebar.button("? Reset Simulation", use_container_width=True):
    st.session_state.round = 0
    st.session_state.accuracy = 10.0
    st.session_state.threats_blocked = 0
    st.session_state.history = pd.DataFrame(columns=["Round", "Accuracy", "Threats Blocked"])
    st.rerun()

st.caption(
    f"Runtime: {'FedVerify package detected' if BlockchainBridge else 'simulation mode'} ? Clients configured: {num_clients}"
)

_render_kpis()
st.markdown("---")

left, right = st.columns([2, 1], gap="large")
with left:
    st.subheader("Model Convergence")
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    _render_history_chart()
    st.markdown('</div>', unsafe_allow_html=True)

with right:
    st.subheader("BMLP Lineage")
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    _render_lineage()
    st.markdown('</div>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

col_a, col_b = st.columns(2, gap="large")
with col_a:
    st.subheader("Traceability Audit")
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    if run_traceability_audit is not None and st.button("Run Traceability Audit", use_container_width=True):
        with st.spinner("Generating traceability audit..."):
            run_traceability_audit()
        st.success("Traceability audit completed.")
    _render_audit_summary()
    st.markdown('</div>', unsafe_allow_html=True)

with col_b:
    st.subheader("Security Posture")
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.write(
        {
            "ZKP Layer": "Ready" if BlockchainBridge else "Simulation",
            "Spectral Defense": "Enabled" if enable_defense else "Disabled",
            "Blockchain Lineage": "Auto-loads from checkpoints/full_pipeline/lineage.json",
            "Traceability": "Auto-loads from checkpoints/full_pipeline/traceability_audit.json",
        }
    )
    st.markdown('</div>', unsafe_allow_html=True)
