"""
Hospital AI Agent — Multi-Step LLM Pipeline
Uses Grok API for all LLM calls + Wikipedia API as external tool.
"""

import os
import json
import requests
from datetime import datetime
from openai import OpenAI

# ─── Grok client ───────────────────────────────────────────────────────────────
def get_client():
    api_key = os.environ.get("GROQ_API_KEY") or os.environ.get("XAI_API_KEY")
    if not api_key:
        raise ValueError("Set GROQ_API_KEY or XAI_API_KEY environment variable.")
    # Grok uses OpenAI-compatible client
    return OpenAI(
        api_key=api_key,
        base_url="https://api.x.ai/v1",
    )

MODEL = "grok-3-mini"

def llm_call(client, system_prompt: str, user_content: str) -> str:
    """Single Grok LLM call. Returns text response."""
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        temperature=0.3,
    )
    return response.choices[0].message.content.strip()


# ─── SHARED STATE ──────────────────────────────────────────────────────────────
def init_state(patient_name: str, age: int, symptoms_raw: str) -> dict:
    return {
        "patient_name": patient_name,
        "age": age,
        "symptoms_raw": symptoms_raw,
        "timestamp": datetime.now().isoformat(),
        # filled by each step:
        "step1_symptom_analysis": None,
        "step2_medical_info": None,
        "step3_triage": None,
        "step4_appointment": None,
        "step5_final_report": None,
        "errors": [],
    }


# ─── STEP 1: LLM — Symptom Extraction & Structuring ───────────────────────────
def step1_analyze_symptoms(client: OpenAI, state: dict) -> dict:
    """
    LLM call 1: Parse raw symptom text → structured JSON with
    extracted symptoms, severity, likely conditions, red flags.
    """
    print("\n[Step 1] Analyzing symptoms with LLM...")

    system = """You are a medical symptom analyzer. Your job is to extract and structure information from a patient's symptom description.

Respond ONLY with a valid JSON object — no markdown fences, no extra text. Use this exact schema:
{
  "symptoms": ["list", "of", "symptoms"],
  "severity": "mild | moderate | severe",
  "duration_mentioned": "string or null",
  "likely_conditions": ["top 2-3 possible conditions"],
  "red_flags": ["any alarming symptoms requiring immediate attention"],
  "body_systems_affected": ["e.g. cardiovascular, respiratory, neurological"]
}"""

    user = f"Patient age: {state['age']}\nSymptoms described: {state['symptoms_raw']}"

    raw = llm_call(client, system, user)

    try:
        analysis = json.loads(raw)
    except json.JSONDecodeError:
        # fallback: try to extract JSON from response
        import re
        match = re.search(r'\{.*\}', raw, re.DOTALL)
        analysis = json.loads(match.group()) if match else {"error": raw}

    state["step1_symptom_analysis"] = analysis
    print(f"   ✓ Symptoms extracted: {analysis.get('symptoms', [])}")
    print(f"   ✓ Severity: {analysis.get('severity')}")
    print(f"   ✓ Likely conditions: {analysis.get('likely_conditions', [])}")
    return state


# ─── STEP 2: TOOL CALL — Wikipedia Medical Info ────────────────────────────────
def step2_fetch_medical_info(state: dict) -> dict:
    """
    Tool call (Wikipedia API): Fetch real medical information for the
    top likely condition identified in Step 1.
    """
    print("\n[Step 2] Fetching medical info via Wikipedia API (tool call)...")

    analysis = state["step1_symptom_analysis"]
    conditions = analysis.get("likely_conditions", [])

    if not conditions:
        state["step2_medical_info"] = {"error": "No conditions to look up"}
        state["errors"].append("Step 2: no conditions from step 1")
        return state

    medical_info = {}
    for condition in conditions[:2]:  # fetch top 2
        try:
            # Wikipedia search API
            search_url = "https://en.wikipedia.org/api/rest_v1/page/summary/" + \
                         condition.replace(" ", "_")
            resp = requests.get(search_url, timeout=8, headers={"User-Agent": "HospitalAgent/1.0"})

            if resp.status_code == 200:
                data = resp.json()
                medical_info[condition] = {
                    "title": data.get("title"),
                    "summary": data.get("extract", "")[:600],  # cap at 600 chars
                    "source": data.get("content_urls", {}).get("desktop", {}).get("page", "Wikipedia"),
                }
            else:
                # fallback search
                search_resp = requests.get(
                    "https://en.wikipedia.org/w/api.php",
                    params={"action": "query", "list": "search", "srsearch": condition,
                            "format": "json", "srlimit": 1},
                    timeout=8,
                    headers={"User-Agent": "HospitalAgent/1.0"}
                )
                if search_resp.status_code == 200:
                    results = search_resp.json().get("query", {}).get("search", [])
                    if results:
                        medical_info[condition] = {
                            "title": results[0].get("title"),
                            "summary": results[0].get("snippet", "").replace("<span class=\"searchmatch\">", "").replace("</span>", "")[:600],
                            "source": "Wikipedia Search"
                        }
                    else:
                        medical_info[condition] = {"error": f"No Wikipedia article found for '{condition}'"}
                else:
                    medical_info[condition] = {"error": f"HTTP {resp.status_code}"}
        except requests.RequestException as e:
            medical_info[condition] = {"error": str(e)}
            state["errors"].append(f"Step 2 tool error for '{condition}': {e}")

    state["step2_medical_info"] = medical_info
    for cond, info in medical_info.items():
        if "error" not in info:
            print(f"   ✓ Fetched info on: {info.get('title')}")
        else:
            print(f"   ✗ Failed for {cond}: {info['error']}")
    return state


# ─── STEP 3: LLM — Triage & Department Routing ─────────────────────────────────
def step3_triage(client: OpenAI, state: dict) -> dict:
    """
    LLM call 2: Combine symptom analysis (Step 1) + medical info (Step 2)
    → triage decision, urgency level, and hospital department routing.
    """
    print("\n[Step 3] Performing triage and department routing...")

    system = """You are a hospital triage nurse. Given a patient's symptom analysis and medical reference information, determine the appropriate triage level and hospital department.

Respond ONLY with valid JSON — no markdown, no explanation outside the JSON:
{
  "urgency": "emergency | urgent | semi-urgent | non-urgent",
  "recommended_department": "department name",
  "alternative_departments": ["if applicable"],
  "triage_reasoning": "2-3 sentence clinical rationale",
  "recommended_action": "Go to ER immediately | Schedule appointment within 24h | Schedule routine appointment | Telemedicine consult",
  "precautions": ["list of things patient should do or avoid before seeing doctor"]
}"""

    symptom_data = json.dumps(state["step1_symptom_analysis"], indent=2)
    medical_data = json.dumps(state["step2_medical_info"], indent=2)

    user = f"""Patient age: {state['age']}
Original complaint: {state['symptoms_raw']}

--- Symptom Analysis (from Step 1) ---
{symptom_data}

--- Medical Reference Information (from Wikipedia, Step 2) ---
{medical_data}

Based on all this information, provide your triage assessment."""

    raw = llm_call(client, system, user)
    try:
        triage = json.loads(raw)
    except json.JSONDecodeError:
        import re
        match = re.search(r'\{.*\}', raw, re.DOTALL)
        triage = json.loads(match.group()) if match else {"raw_response": raw}

    state["step3_triage"] = triage
    print(f"   ✓ Urgency: {triage.get('urgency')}")
    print(f"   ✓ Department: {triage.get('recommended_department')}")
    print(f"   ✓ Action: {triage.get('recommended_action')}")
    return state


# ─── STEP 4: LLM — Appointment & Follow-up Planning ───────────────────────────
def step4_appointment_planning(client: OpenAI, state: dict) -> dict:
    """
    LLM call 3: Using triage output (Step 3) + patient info,
    generate appointment details and a list of questions for the doctor.
    """
    print("\n[Step 4] Generating appointment plan and doctor questions...")

    system = """You are a hospital patient coordinator. Given a triage assessment, prepare a structured appointment plan for the patient.

Respond ONLY with valid JSON:
{
  "appointment_type": "Emergency Walk-in | Same-day Urgent | Scheduled | Telemedicine",
  "suggested_timeframe": "e.g. Within 2 hours | Within 24 hours | Within 1 week",
  "preparation_instructions": ["list of things to do before appointment"],
  "questions_for_doctor": ["5 specific questions the patient should ask the doctor based on their symptoms"],
  "tests_likely_needed": ["probable diagnostic tests e.g. Blood test, ECG, X-ray"],
  "bring_to_appointment": ["ID, insurance card, medication list, etc."]
}"""

    triage_data = json.dumps(state["step3_triage"], indent=2)
    symptom_data = json.dumps(state["step1_symptom_analysis"], indent=2)

    user = f"""Patient: {state['patient_name']}, Age: {state['age']}
Original complaint: {state['symptoms_raw']}

--- Triage Assessment (Step 3) ---
{triage_data}

--- Symptom Profile (Step 1) ---
{symptom_data}

Generate a detailed appointment plan."""

    raw = llm_call(client, system, user)
    try:
        plan = json.loads(raw)
    except json.JSONDecodeError:
        import re
        match = re.search(r'\{.*\}', raw, re.DOTALL)
        plan = json.loads(match.group()) if match else {"raw_response": raw}

    state["step4_appointment"] = plan
    print(f"   ✓ Appointment type: {plan.get('appointment_type')}")
    print(f"   ✓ Timeframe: {plan.get('suggested_timeframe')}")
    return state


# ─── STEP 5: LLM — Final Patient Report ───────────────────────────────────────
def step5_generate_report(client: OpenAI, state: dict) -> dict:
    """
    LLM call 4: Synthesize ALL previous steps into a structured
    patient-facing report in clear Markdown.
    """
    print("\n[Step 5] Generating final structured patient report...")

    system = """You are a medical report writer at a hospital. Synthesize all the information gathered through the assessment pipeline into a clear, structured patient report. 

Write in plain English the patient can understand. Format as Markdown with clear sections. Be warm but professional. Do NOT diagnose — frame conditions as 'possibilities to discuss with your doctor'. Include all relevant details from the data provided."""

    all_data = {
        "patient": {"name": state["patient_name"], "age": state["age"]},
        "original_complaint": state["symptoms_raw"],
        "symptom_analysis": state["step1_symptom_analysis"],
        "medical_reference": state["step2_medical_info"],
        "triage_assessment": state["step3_triage"],
        "appointment_plan": state["step4_appointment"],
    }

    user = f"""Generate a complete patient assessment report from this data:

{json.dumps(all_data, indent=2)}

The report should have these sections:
1. Patient Summary
2. Symptom Assessment  
3. Medical Background (from reference sources)
4. Triage Decision & Urgency
5. Your Next Steps
6. Questions to Ask Your Doctor
7. Important Disclaimer

Make it readable, structured, and actionable."""

    report_md = llm_call(client, system, user)
    state["step5_final_report"] = report_md
    print("   ✓ Final report generated.")
    return state


# ─── PIPELINE RUNNER ───────────────────────────────────────────────────────────
def run_pipeline(patient_name: str, age: int, symptoms_raw: str) -> dict:
    """Run the full 5-step hospital agent pipeline."""
    client = get_client()
    state = init_state(patient_name, age, symptoms_raw)

    print(f"\n{'='*60}")
    print(f"  HOSPITAL AI AGENT — Patient: {patient_name}, Age: {age}")
    print(f"{'='*60}")

    state = step1_analyze_symptoms(client, state)
    state = step2_fetch_medical_info(state)
    state = step3_triage(client, state)
    state = step4_appointment_planning(client, state)
    state = step5_generate_report(client, state)

    print(f"\n{'='*60}")
    print("  Pipeline complete. Saving outputs...")
    print(f"{'='*60}\n")
    return state


# ─── SAVE OUTPUTS ─────────────────────────────────────────────────────────────
def save_outputs(state: dict, output_dir: str = "outputs"):
    os.makedirs(output_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    name_slug = state["patient_name"].replace(" ", "_")

    # Save full state as JSON
    json_path = os.path.join(output_dir, f"{name_slug}_{ts}_state.json")
    with open(json_path, "w") as f:
        json.dump(state, f, indent=2)

    # Save final report as Markdown
    md_path = os.path.join(output_dir, f"{name_slug}_{ts}_report.md")
    with open(md_path, "w") as f:
        f.write(state["step5_final_report"])

    print(f"Saved JSON state → {json_path}")
    print(f"Saved MD report  → {md_path}")
    return json_path, md_path


# ─── CLI ENTRYPOINT ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys

    # Quick self-test with hardcoded values if no args
    if len(sys.argv) == 1:
        name = "Priya Sharma"
        age = 34
        symptoms = "I've had chest tightness and shortness of breath for two days, especially when I climb stairs. I also feel slightly dizzy sometimes and my heart feels like it's racing occasionally."
    else:
        name = input("Patient name: ").strip()
        age = int(input("Patient age: ").strip())
        symptoms = input("Describe symptoms: ").strip()

    state = run_pipeline(name, age, symptoms)
    save_outputs(state)

    print("\n--- FINAL REPORT PREVIEW ---")
    print(state["step5_final_report"][:1000], "...\n")
