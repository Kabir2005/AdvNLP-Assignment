"""
Streamlit UI for the Hospital AI Agent.
Run: streamlit run app.py
"""

import streamlit as st
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from agent import run_pipeline, save_outputs

# ─── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Hospital AI Agent",
    page_icon="🏥",
    layout="wide",
)

# ─── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display&family=DM+Sans:wght@300;400;500&display=swap');

html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
h1, h2, h3 { font-family: 'DM Serif Display', serif; }

.main { background: #f8f6f2; }

.step-card {
    background: white;
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    margin-bottom: 1rem;
    border-left: 4px solid #c8a98a;
    box-shadow: 0 2px 8px rgba(0,0,0,0.06);
}
.step-card.tool { border-left-color: #7fa87f; }
.step-card.done { border-left-color: #4a9aba; }

.urgency-emergency { background: #fff0f0; border: 1px solid #e57373; border-radius:8px; padding:0.8rem; }
.urgency-urgent { background: #fff8e1; border: 1px solid #ffb74d; border-radius:8px; padding:0.8rem; }
.urgency-semi-urgent { background: #f3f7ff; border: 1px solid #64b5f6; border-radius:8px; padding:0.8rem; }
.urgency-non-urgent { background: #f0faf0; border: 1px solid #81c784; border-radius:8px; padding:0.8rem; }

.badge {
    display:inline-block; padding:3px 10px; border-radius:20px;
    font-size:0.78rem; font-weight:500; margin:2px;
}
.badge-red { background:#fee2e2; color:#991b1b; }
.badge-amber { background:#fef3c7; color:#92400e; }
.badge-blue { background:#dbeafe; color:#1e40af; }
.badge-green { background:#d1fae5; color:#065f46; }
</style>
""", unsafe_allow_html=True)


# ─── Header ────────────────────────────────────────────────────────────────────
st.markdown("# 🏥 Hospital AI Agent")
st.markdown("*A multi-step AI pipeline for symptom analysis, triage, and appointment planning.*")
st.divider()

# ─── Sidebar: API Key ──────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Configuration")
    api_key = st.text_input("Grok API Key (xAI)", type="password",
                             value=os.environ.get("XAI_API_KEY", ""),
                             help="Get your key at console.x.ai")
    if api_key:
        os.environ["XAI_API_KEY"] = api_key

    st.divider()
    st.markdown("### 🔗 Pipeline Steps")
    st.markdown("""
1. **LLM** — Symptom extraction
2. **Tool** — Wikipedia medical lookup  
3. **LLM** — Triage & routing
4. **LLM** — Appointment planning
5. **LLM** — Final report
    """)
    st.divider()
    st.caption("Built with Grok API (xAI) + Wikipedia API")


# ─── Patient Input Form ────────────────────────────────────────────────────────
col1, col2 = st.columns([1, 2])

with col1:
    st.markdown("### Patient Details")
    patient_name = st.text_input("Full Name", placeholder="e.g. Priya Sharma")
    age = st.number_input("Age", min_value=1, max_value=120, value=30)

with col2:
    st.markdown("### Symptom Description")
    symptoms = st.text_area(
        "Describe your symptoms in detail",
        placeholder="e.g. I've had chest tightness and shortness of breath for two days, especially when climbing stairs. I also feel dizzy sometimes.",
        height=130,
    )

# Sample cases
with st.expander("📋 Try a sample case"):
    samples = {
        "Chest pain": ("Rohan Mehta", 42, "Sharp chest pain on the left side, started this morning. Sweating and feeling nauseous. Pain sometimes radiates to my left arm."),
        "Migraine": ("Sara Ali", 28, "Severe throbbing headache on one side for 6 hours, sensitivity to light, nausea. Had similar episodes before."),
        "Fever + cough": ("Amit Kumar", 55, "High fever 103°F for 3 days, persistent dry cough, shortness of breath when walking, fatigue."),
    }
    selected = st.selectbox("Select sample", list(samples.keys()))
    if st.button("Load Sample"):
        s_name, s_age, s_sym = samples[selected]
        st.session_state["sample_name"] = s_name
        st.session_state["sample_age"] = s_age
        st.session_state["sample_sym"] = s_sym
        st.rerun()

if "sample_name" in st.session_state:
    patient_name = st.session_state.pop("sample_name")
    age = st.session_state.pop("sample_age")
    symptoms = st.session_state.pop("sample_sym")

st.divider()

# ─── Run Agent ────────────────────────────────────────────────────────────────
run_btn = st.button("🚀 Run Full Assessment Pipeline", type="primary", use_container_width=True)

if run_btn:
    if not api_key:
        st.error("Please enter your Grok API key in the sidebar.")
    elif not patient_name or not symptoms:
        st.warning("Please fill in patient name and symptoms.")
    else:
        # ── Run with live step updates ──────────────────────────────────────
        progress_container = st.container()

        with progress_container:
            st.markdown("### ⚙️ Pipeline Executing...")
            step_placeholders = {}
            for i in range(1, 6):
                step_placeholders[i] = st.empty()

        # Show pending states
        labels = {
            1: "🧠 Step 1: LLM — Symptom Extraction",
            2: "🔗 Step 2: Tool — Wikipedia Medical Lookup",
            3: "🏥 Step 3: LLM — Triage & Department Routing",
            4: "📅 Step 4: LLM — Appointment Planning",
            5: "📄 Step 5: LLM — Final Report Generation",
        }
        for i, label in labels.items():
            step_placeholders[i].markdown(f"<div class='step-card'>⏳ {label}</div>", unsafe_allow_html=True)

        from agent import (init_state, get_client,
                           step1_analyze_symptoms, step2_fetch_medical_info,
                           step3_triage, step4_appointment_planning, step5_generate_report)

        client = get_client()
        state = init_state(patient_name, int(age), symptoms)

        # Step 1
        step_placeholders[1].markdown(f"<div class='step-card'>🔄 {labels[1]}...</div>", unsafe_allow_html=True)
        state = step1_analyze_symptoms(client, state)
        step_placeholders[1].markdown(f"<div class='step-card done'>✅ {labels[1]}</div>", unsafe_allow_html=True)

        # Step 2
        step_placeholders[2].markdown(f"<div class='step-card tool'>🔄 {labels[2]}...</div>", unsafe_allow_html=True)
        state = step2_fetch_medical_info(state)
        step_placeholders[2].markdown(f"<div class='step-card done'>✅ {labels[2]}</div>", unsafe_allow_html=True)

        # Step 3
        step_placeholders[3].markdown(f"<div class='step-card'>🔄 {labels[3]}...</div>", unsafe_allow_html=True)
        state = step3_triage(client, state)
        step_placeholders[3].markdown(f"<div class='step-card done'>✅ {labels[3]}</div>", unsafe_allow_html=True)

        # Step 4
        step_placeholders[4].markdown(f"<div class='step-card'>🔄 {labels[4]}...</div>", unsafe_allow_html=True)
        state = step4_appointment_planning(client, state)
        step_placeholders[4].markdown(f"<div class='step-card done'>✅ {labels[4]}</div>", unsafe_allow_html=True)

        # Step 5
        step_placeholders[5].markdown(f"<div class='step-card'>🔄 {labels[5]}...</div>", unsafe_allow_html=True)
        state = step5_generate_report(client, state)
        step_placeholders[5].markdown(f"<div class='step-card done'>✅ {labels[5]}</div>", unsafe_allow_html=True)

        # Save
        json_path, md_path = save_outputs(state)
        st.session_state["state"] = state
        st.session_state["json_path"] = json_path
        st.session_state["md_path"] = md_path

        st.success("✅ Pipeline complete! Scroll down to see results.")

# ─── Results Display ──────────────────────────────────────────────────────────
if "state" in st.session_state:
    state = st.session_state["state"]
    st.divider()
    st.markdown("## 📊 Assessment Results")

    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "📋 Final Report", "🔍 Step 1", "🌐 Step 2 (Tool)",
        "🏥 Step 3", "📅 Step 4", "💾 Full State"
    ])

    with tab1:
        st.markdown(state.get("step5_final_report", "No report generated."))
        col_a, col_b = st.columns(2)
        with col_a:
            with open(st.session_state["md_path"]) as f:
                st.download_button("⬇️ Download Report (MD)", f.read(),
                                   file_name="patient_report.md", mime="text/markdown")
        with col_b:
            with open(st.session_state["json_path"]) as f:
                st.download_button("⬇️ Download Full State (JSON)", f.read(),
                                   file_name="agent_state.json", mime="application/json")

    with tab2:
        st.markdown("### Step 1: Symptom Analysis")
        st.caption("LLM call 1 — Grok extracts structured data from the raw symptom text.")
        a = state.get("step1_symptom_analysis", {})
        if a:
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Symptoms**")
                for s in a.get("symptoms", []):
                    st.markdown(f"• {s}")
                st.markdown(f"**Severity:** `{a.get('severity', 'unknown')}`")
                if a.get("duration_mentioned"):
                    st.markdown(f"**Duration:** {a['duration_mentioned']}")
            with c2:
                st.markdown("**Likely Conditions**")
                for c in a.get("likely_conditions", []):
                    st.markdown(f"• {c}")
                st.markdown("**Red Flags**")
                for r in a.get("red_flags", []):
                    st.markdown(f"🚩 {r}")
            st.markdown("**Body Systems Affected**")
            for sys in a.get("body_systems_affected", []):
                st.markdown(f"• {sys}")
        st.json(a)

    with tab3:
        st.markdown("### Step 2: Wikipedia Medical Lookup (Tool Call)")
        st.caption("External Wikipedia API — not an LLM call. Fetches real medical information.")
        med = state.get("step2_medical_info", {})
        for condition, info in med.items():
            with st.expander(f"📖 {condition}"):
                if "error" in info:
                    st.error(f"Tool error: {info['error']}")
                else:
                    st.markdown(f"**{info.get('title')}**")
                    st.write(info.get("summary", ""))
                    st.caption(f"Source: {info.get('source')}")

    with tab4:
        st.markdown("### Step 3: Triage & Department Routing")
        st.caption("LLM call 2 — Uses Step 1 + Step 2 outputs together.")
        t = state.get("step3_triage", {})
        if t:
            urgency = t.get("urgency", "unknown").lower().replace(" ", "-")
            css_class = f"urgency-{urgency}" if urgency in ["emergency", "urgent", "semi-urgent", "non-urgent"] else ""
            st.markdown(
                f"<div class='{css_class}'><b>Urgency:</b> {t.get('urgency', '').upper()}</div>",
                unsafe_allow_html=True
            )
            st.markdown(f"**Department:** {t.get('recommended_department')}")
            st.markdown(f"**Recommended Action:** {t.get('recommended_action')}")
            st.markdown(f"**Reasoning:** {t.get('triage_reasoning')}")
            if t.get("precautions"):
                st.markdown("**Precautions:**")
                for p in t["precautions"]:
                    st.markdown(f"• {p}")
        st.json(t)

    with tab5:
        st.markdown("### Step 4: Appointment Planning")
        st.caption("LLM call 3 — Uses Step 3 triage + Step 1 symptoms.")
        ap = state.get("step4_appointment", {})
        if ap:
            col1, col2 = st.columns(2)
            with col1:
                st.markdown(f"**Type:** {ap.get('appointment_type')}")
                st.markdown(f"**Timeframe:** {ap.get('suggested_timeframe')}")
                st.markdown("**Preparation:**")
                for p in ap.get("preparation_instructions", []):
                    st.markdown(f"• {p}")
            with col2:
                st.markdown("**Likely Tests:**")
                for t in ap.get("tests_likely_needed", []):
                    st.markdown(f"🔬 {t}")
                st.markdown("**Bring to appointment:**")
                for b in ap.get("bring_to_appointment", []):
                    st.markdown(f"• {b}")
            st.markdown("**Questions to Ask Your Doctor:**")
            for i, q in enumerate(ap.get("questions_for_doctor", []), 1):
                st.markdown(f"{i}. {q}")
        st.json(ap)

    with tab6:
        st.markdown("### Full Agent State (JSON)")
        st.caption("The shared state dictionary after all 5 steps.")
        st.json(state)

    if state.get("errors"):
        st.warning(f"⚠️ {len(state['errors'])} error(s) during run: {'; '.join(state['errors'])}")
