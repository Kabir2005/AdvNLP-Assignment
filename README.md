# 🏥 Hospital AI Agent

A **multi-step LLM agent** that takes a patient's symptoms and produces a structured triage report, using the **Grok API** (xAI) for all LLM calls and the **Wikipedia REST API** as an external tool.

---

## What It Does

The agent runs a 5-step pipeline where each step's output becomes the next step's input:

| Step | Type | Input | Output |
|------|------|-------|--------|
| 1 | **LLM** (Grok) | Raw symptoms text | Structured JSON: symptoms, severity, likely conditions, red flags |
| 2 | **Tool** (Wikipedia API) | Conditions from Step 1 | Real medical summaries for each condition |
| 3 | **LLM** (Grok) | Step 1 + Step 2 outputs | Triage decision, urgency level, department routing |
| 4 | **LLM** (Grok) | Step 3 triage + Step 1 symptoms | Appointment type, doctor questions, likely tests |
| 5 | **LLM** (Grok) | All previous steps | Final Markdown patient report |

**Shared state:** A Python dictionary accumulates results across all steps. Every step reads from and writes to `state`.

---

## Requirements

- Python 3.10+
- A **Grok API key** from [console.x.ai](https://console.x.ai)
- Internet access (for Wikipedia API tool call)

---

## Installation

```bash
# Clone or unzip the project
cd hospital_agent

# Install dependencies
pip install -r requirements.txt
```

---

## Running

### Option A: Streamlit UI (recommended for demo)
```bash
export XAI_API_KEY=your_grok_api_key_here
streamlit run app.py
```
Then open `http://localhost:8501` in your browser.

The UI lets you enter patient name, age, and symptoms — then runs the full pipeline with live step-by-step progress.

### Option B: Command Line
```bash
export XAI_API_KEY=your_grok_api_key_here
python agent.py
```

Without arguments, it runs a built-in test case. You can also modify the bottom of `agent.py` to enter interactive input.

---

## Inputs

| Field | Description |
|-------|-------------|
| Patient name | Free text string |
| Age | Integer (1–120) |
| Symptoms | Free-form text describing the patient's complaint |

---

## Outputs

Two files are written to the `outputs/` directory:

- `<name>_<timestamp>_state.json` — Full agent state (all intermediate results)  
- `<name>_<timestamp>_report.md` — Final patient-facing Markdown report

---

## Chain Structure (Code)

Each step is an **isolated function** with explicit inputs/outputs:

```python
state = init_state(name, age, symptoms)           # Initialize shared dict
state = step1_analyze_symptoms(client, state)     # LLM call 1
state = step2_fetch_medical_info(state)           # Tool call (Wikipedia)
state = step3_triage(client, state)               # LLM call 2
state = step4_appointment_planning(client, state) # LLM call 3
state = step5_generate_report(client, state)      # LLM call 4
```

Step 3 cannot run without Steps 1 and 2. Step 5 cannot run without Steps 1–4. The dependencies are explicit and traceable.

---

## Error Handling

- **Tool failure** (Step 2): If Wikipedia returns no result for a condition, the error is logged in `state["errors"]` and the pipeline continues. Step 3 still runs with partial medical info.
- **JSON parse errors**: Each LLM step has a regex fallback to extract JSON if the model adds extra text.
- **Missing API key**: Raises a `ValueError` immediately with a clear message.

---

## File Structure

```
hospital_agent/
├── agent.py          # Core pipeline (all 5 steps + state)
├── app.py            # Streamlit UI
├── requirements.txt
├── README.md
└── outputs/          # Created at runtime
    ├── *.json        # Full state per run
    └── *.md          # Final report per run
```

---

## Technical Notes

- **LLM**: Grok (`grok-3-mini`) via xAI API, accessed through OpenAI-compatible Python client
- **Tool**: Wikipedia REST API (`/api/rest_v1/page/summary/`) — no key required, completely free
- **No frameworks**: LangChain, LlamaIndex, etc. are not used. The chain is hand-coded.
- **State**: Plain Python `dict` passed between steps
