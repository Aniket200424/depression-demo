"""Streamlit frontend for depression screening demo."""
import os, time, json
import streamlit as st
import requests
import requests
THERAPY_URL = os.getenv("THERAPY_URL", "http://localhost:8030")
GATEWAY_URL = os.getenv("GATEWAY_URL", "http://localhost:8000")

st.set_page_config(page_title="Depression Screening Demo", page_icon="🧠", layout="wide")

# ── Custom CSS ────────────────────────────────────────────────
st.markdown("""
<style>
.risk-high     { background: #e74c3c; color: white; padding: 15px; border-radius: 10px; text-align: center; font-size: 24px; font-weight: bold; }
.risk-moderate { background: #f39c12; color: white; padding: 15px; border-radius: 10px; text-align: center; font-size: 24px; font-weight: bold; }
.risk-low      { background: #2ecc71; color: white; padding: 15px; border-radius: 10px; text-align: center; font-size: 24px; font-weight: bold; }
.model-card    { background: #f8f9fa; border: 1px solid #dee2e6; border-radius: 10px; padding: 20px; margin: 10px 0; }
.disclaimer    { background: #fff3cd; border: 1px solid #ffc107; border-radius: 8px; padding: 15px; margin: 20px 0; font-size: 13px; }
</style>
""", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────
st.title("🧠 Depression Screening — Multimodal AI Analysis")
st.caption("Research prototype — NOT a diagnostic tool")

# ── Sidebar ───────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")
    report_type = st.selectbox("Report Type", [
        ("summary",       "Clinical Summary"),
        ("explanation",    "Model Explanation"),
        ("questions",      "Follow-up Questions"),
        ("disagreement",   "Disagreement Analysis"),
    ], format_func=lambda x: x[1])

    st.divider()
    st.markdown("**Models Used:**")
    st.markdown("1. **D-Vlog TCN** — YouTube vlogs\n   - Audio: OpenSMILE (25 LLDs)\n   - Visual: dlib (68 landmarks)")
    st.markdown("2. **MDD ADFNet** — Clinical LMVD\n   - Audio: VGGish (128-dim)\n   - Visual: OpenFace (45 AU+pose+gaze)")
    st.divider()
    st.warning("⚠️ This is a research screening tool. Professional assessment is required for diagnosis.")

# ── Upload ────────────────────────────────────────────────────
uploaded = st.file_uploader("Upload a video for analysis", type=["mp4", "avi", "mov", "webm"])

if uploaded:
    col_vid, col_status = st.columns([1, 1])
    with col_vid:
        st.video(uploaded)

    with col_status:
        if st.button("🔍 Analyze Video", type="primary", use_container_width=True):
            with st.spinner("Processing... (this may take 30-60 seconds)"):
                try:
                    t0 = time.time()
                    resp = requests.post(
                        f"{GATEWAY_URL}/analyze",
                        files={"video": (uploaded.name, uploaded.getvalue(), "video/mp4")},
                        params={"report_type": report_type[0]},
                        timeout=600,
                    )
                    elapsed = time.time() - t0

                    if resp.status_code != 200:
                        st.error(f"Gateway error: {resp.status_code}")
                        st.json(resp.json())
                    else:
                        data = resp.json()
                        st.session_state["result"] = data
                        st.session_state["elapsed"] = elapsed

                except requests.exceptions.ConnectionError:
                    st.error("Cannot connect to gateway. Is docker-compose running?")
                except Exception as e:
                    st.error(f"Error: {e}")

# ── Display Results ───────────────────────────────────────────
if "result" in st.session_state:
    data = st.session_state["result"]
    elapsed = st.session_state.get("elapsed", 0)

    st.divider()
    st.subheader("Results")

    # ── Risk Assessment Banner ──
    dvlog = data.get("dvlog_result", {})
    mdd   = data.get("mdd_result", {})

    # Determine overall risk (highest of the two)
    risks = []
    for r in [dvlog, mdd]:
        if r and "error" not in r:
            risks.append(r.get("confidence", 0))
    overall_conf = max(risks) if risks else 0
    overall_risk = "High" if overall_conf >= 0.70 else ("Moderate" if overall_conf >= 0.50 else "Low")
    risk_class = f"risk-{overall_risk.lower()}"

    st.markdown(f'<div class="{risk_class}">Overall Risk: {overall_risk} ({overall_conf:.1%})</div>',
                unsafe_allow_html=True)

    # ── Model Cards (side by side) ──
    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="model-card">', unsafe_allow_html=True)
        st.markdown("**🎬 D-Vlog TCN Model**")
        st.caption("Trained on 961 YouTube vlogs")
        if dvlog and "error" not in dvlog:
            label = dvlog.get("label", "N/A")
            conf  = dvlog.get("confidence", 0)
            risk  = dvlog.get("risk_band", "N/A")
            st.metric("Prediction", label, f"{conf:.1%} confidence")
            st.progress(conf)
            st.caption(f"Risk: {risk} | Threshold: {dvlog.get('threshold_used', 'N/A')}")
            if dvlog.get("per_fold"):
                with st.expander("Per-fold breakdown"):
                    for f in dvlog["per_fold"]:
                        st.write(f"Fold {f['fold']}: {f['prob']:.4f} (thr={f['threshold']:.3f})")
        else:
            st.error(f"Error: {dvlog.get('error', 'N/A')}")
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="model-card">', unsafe_allow_html=True)
        st.markdown("**🏥 MDD ADFNet Model**")
        st.caption("Trained on LMVD clinical dataset")
        if mdd and "error" not in mdd:
            label = mdd.get("label", "N/A")
            conf  = mdd.get("confidence", 0)
            risk  = mdd.get("risk_band", "N/A")
            st.metric("Prediction", label, f"{conf:.1%} confidence")
            st.progress(conf)
            st.caption(f"Risk: {risk} | Threshold: {mdd.get('threshold_used', 'N/A')}")
        else:
            st.error(f"Error: {mdd.get('error', 'N/A')}")
        st.markdown('</div>', unsafe_allow_html=True)

    # ── Model Agreement ──
    agree = data.get("models_agree")
    if agree is True:
        st.success("✅ Both models agree on the assessment.")
    elif agree is False:
        st.warning("⚠️ Models disagree — flagged for review. See report below.")

    # ── AI Report ──
    st.divider()
    report = data.get("report", {})
    if report and "error" not in report:
        st.subheader(f"📋 AI Report: {report.get('report_type', 'Summary').title()}")
        st.markdown(report.get("content", "No report generated."))
    else:
        st.warning(f"Report error: {report.get('error', 'N/A')}")

    # ── Disclaimer ──
    st.markdown(f'<div class="disclaimer">⚠️ {data.get("disclaimer", "")}</div>',
                unsafe_allow_html=True)

    # ── Debug info ──
    with st.expander("🔧 Technical Details"):
        st.write(f"Processing time: {elapsed:.1f}s")
        if data.get("errors"):
            st.write("Extraction errors:", data["errors"])
        st.json(data)
# ── Haven Chat ────────────────────────────────────────────────
st.divider()
st.markdown("## 💜 Talk with Haven — AI Support Companion")
st.caption("AI companion • Not a therapist • Always empathetic")

# Crisis resources
with st.expander("🆘 Crisis Resources (always available)"):
    st.markdown("""
- 📞 **988 Suicide & Crisis Lifeline**: Call or text **988** (US, 24/7)
- 💬 **Crisis Text Line**: Text **HOME** to **741741**
- 🌍 **International**: https://www.iasp.info/resources/Crisis_Centres/
    """)

# Start session
if "haven_messages" not in st.session_state:
    st.session_state.haven_messages = []

if "haven_session_id" not in st.session_state:
    if st.button("💜 Start talking with Haven", type="secondary"):
        with st.spinner("Haven is preparing..."):
            try:
                dvlog_r = data.get("dvlog_result") if "result" in st.session_state else None
                mdd_r   = data.get("mdd_result")   if "result" in st.session_state else None
                resp = requests.post(
                    f"{THERAPY_URL}/start",
                    json={"dvlog_result": dvlog_r, "mdd_result": mdd_r},
                    timeout=30,
                )
                if resp.status_code == 200:
                    r = resp.json()
                    st.session_state.haven_session_id = r["session_id"]
                    st.session_state.haven_messages = [
                        {"role": "assistant", "content": r["message"]}
                    ]
                    st.rerun()
            except Exception as e:
                st.error(f"Haven unavailable: {e}")
else:
    # Show chat history
    for msg in st.session_state.haven_messages:
        with st.chat_message(msg["role"], avatar="💜" if msg["role"] == "assistant" else "👤"):
            st.markdown(msg["content"])

    # Chat input
    if user_input := st.chat_input("Talk to Haven..."):
        st.session_state.haven_messages.append({"role": "user", "content": user_input})
        with st.chat_message("user", avatar="👤"):
            st.markdown(user_input)
        with st.chat_message("assistant", avatar="💜"):
            with st.spinner("Haven is thinking..."):
                try:
                    resp = requests.post(
                        f"{THERAPY_URL}/chat",
                        json={"session_id": st.session_state.haven_session_id,
                              "message": user_input},
                        timeout=30,
                    )
                    reply = resp.json().get("reply", "I'm having trouble responding.")
                    is_crisis = resp.json().get("is_crisis", False)
                    if is_crisis:
                        st.error("🆘 Please call or text 988 immediately.")
                except Exception as e:
                    reply = f"Haven is temporarily unavailable: {e}"
            st.markdown(reply)
            st.session_state.haven_messages.append({"role": "assistant", "content": reply})

    if st.button("End conversation"):
        try:
            requests.delete(f"{THERAPY_URL}/session/{st.session_state.haven_session_id}", timeout=5)
        except: pass
        del st.session_state["haven_session_id"]
        del st.session_state["haven_messages"]
        st.rerun()

st.caption("💜 Haven is an AI companion, not a therapist.")