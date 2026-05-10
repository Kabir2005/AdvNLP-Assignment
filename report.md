# Hospital AI Agent — Written Report

## 1. Problem Statement

A patient describing their symptoms in natural language faces a fundamental mismatch: their words are unstructured, while the medical system requires structured decisions — which department, how urgently, what tests. A single LLM prompt cannot bridge this gap well, because it would simultaneously need to parse symptoms, retrieve factual medical knowledge, make a triage judgment, plan an appointment, and write a patient-friendly summary. Asking one prompt to do all of this conflates concerns that genuinely benefit from separation.

Multi-step chaining adds value here because the problem is fundamentally sequential. You cannot triage before you understand the symptoms. You cannot plan an appointment before you have a triage decision. You cannot write a final report before all the intermediate results exist. Each step has a distinct role and depends causally on the prior one, which is exactly the condition under which chaining outperforms a single prompt.

---

## 2. Chain Design

**Step 1 — Symptom Extraction (LLM)**  
Receives the patient's raw symptom text. Produces structured JSON: a list of discrete symptoms, a severity rating, likely conditions, red flags, and affected body systems. This step exists separately because raw text is unusable by downstream steps. The LLM is being used here purely as a structured parser — converting prose into a machine-readable format that later steps can query precisely.

**Step 2 — Medical Information Lookup (Tool)**  
Receives the list of likely conditions from Step 1. Calls the Wikipedia REST API for each condition and returns real medical summaries. This step exists outside the LLM because an LLM producing medical facts about conditions is unreliable — it may hallucinate specifics, confuse similar conditions, or present outdated information. The Wikipedia API provides grounded, citable text that enters the chain as verified external data.

**Step 3 — Triage and Department Routing (LLM)**  
Receives both Step 1 (symptom profile) and Step 2 (medical reference). Produces a triage decision: urgency level, recommended department, clinical reasoning, and precautions. This step requires both inputs simultaneously — severity and red flags from Step 1 inform urgency, while the medical background from Step 2 informs which department is appropriate. It cannot run meaningfully with either input alone.

**Step 4 — Appointment Planning (LLM)**  
Receives Step 3 (triage decision) and Step 1 (symptom profile). Produces appointment type, timeframe, preparation instructions, likely diagnostic tests, and five specific questions for the doctor. This step is downstream of triage because appointment type is determined by urgency — you cannot recommend "schedule within a week" without first knowing the triage level is non-urgent.

**Step 5 — Final Report (LLM)**  
Receives the entire state accumulated across Steps 1–4. Produces a structured Markdown report written in plain language for the patient. This step exists last because it synthesizes everything — it would be meaningless without the prior steps, and its quality depends directly on how much structured information the chain has accumulated.

---

## 3. Tool Integration

The tool is the **Wikipedia REST API** (`/api/rest_v1/page/summary/{condition}`), called in Step 2. It requires no API key and returns structured JSON with a plain-text summary of any Wikipedia article.

The tool was chosen over a search API because medical condition names map directly and reliably to Wikipedia article titles, making lookup deterministic. A web search would return varied results requiring additional filtering. Wikipedia also provides stable, reasonably accurate medical summaries appropriate for a triage context.

The tool's output enters the chain as a dictionary keyed by condition name, each containing a title and a 600-character summary. This dictionary is passed verbatim into Step 3's prompt alongside the symptom analysis, grounding the triage decision in factual medical context rather than LLM memory.

If the tool fails — a 404 for an unknown condition, a network timeout, or an ambiguous article — the error is logged in `state["errors"]` and the pipeline continues. Step 3 receives partial medical information and notes this in its reasoning. The chain degrades gracefully rather than halting.

---

## 4. Limitations

The most significant limitation is that the triage output depends on the quality of the condition labels produced by Step 1. If the LLM generates a condition name that does not match a Wikipedia article title — for example, "cardiac arrhythmia" instead of "arrhythmia" — the Wikipedia lookup fails silently. The chain continues but Step 3 loses grounding for that condition.

The chain also does not handle multi-condition patients well. A patient with symptoms spanning two unrelated systems (e.g., joint pain and vision changes) may receive a triage that focuses on whichever condition appears first in the Step 1 output, potentially under-weighting the second. There is no mechanism to detect this ambiguity.

Step 5's report quality is fully dependent on Step 3 and Step 4 being coherent. If either upstream step produces malformed JSON that falls back to a raw string, the final report prompt receives an unparsed blob and may produce a confused synthesis. The fallback handling is regex-based and fragile.

Finally, the agent has no memory across sessions. Each run starts from scratch. A real clinical tool would need patient history, previous visits, and medication records to be useful.

---

## 5. Reflection

If given more time, the first change would be adding a validation step between Steps 1 and 2 — a lightweight check that each condition name in Step 1's output is a real, searchable medical term before the Wikipedia call is made. This would eliminate the silent-failure problem entirely.

The second change would be replacing the Wikipedia fallback with a medical-specific API such as the NIH MedlinePlus API, which is designed for clinical use and returns structured, authoritative content rather than encyclopedia text.

The third change is non-obvious: the prompts in Steps 3 and 4 currently receive the full Step 2 medical text. In practice, 600 characters per condition is sometimes too much and sometimes too little. A better design would run a pre-processing step that extracts only the clinically relevant sentences from the Wikipedia summary before passing it to the triage LLM. This would make Step 3 more reliable and reduce prompt length for complex conditions.

---

## Appendix: Prompt Design

### Step 1 — Symptom Extraction

**System prompt:**
> You are a medical symptom analyzer. Your job is to extract and structure information from a patient's symptom description. Respond ONLY with a valid JSON object — no markdown fences, no extra text. Use this exact schema: `{"symptoms": [...], "severity": "mild|moderate|severe", ...}`

**User prompt:**
> Patient age: {age}  
> Symptoms described: {symptoms_raw}

**Why this shape:** The system prompt specifies the exact JSON schema and forbids markdown fences. Without this constraint, models frequently wrap JSON in triple backticks, which breaks `json.loads()`. The schema is explicit because Step 2 needs to access `analysis["likely_conditions"]` by exact key — if the key name varies, the lookup fails. The severity field uses an enum (`mild|moderate|severe`) because Step 3 needs a categorical value, not a sentence.

**Prompt iteration:** The first version asked for "a list of possible medical conditions." The model returned 6–8 conditions with low confidence qualifiers like "possibly" and "maybe" embedded in the strings. These strings could not be used as Wikipedia search queries. The revised version asks for "top 2-3 likely conditions" as an array of clean strings, which map directly to Wikipedia article titles.

---

### Step 3 — Triage

**System prompt:**
> You are a hospital triage nurse. Given a patient's symptom analysis and medical reference information, determine the appropriate triage level and hospital department. Respond ONLY with valid JSON: `{"urgency": "emergency|urgent|semi-urgent|non-urgent", "recommended_department": "...", ...}`

**User prompt:**
> Patient age: {age}  
> Original complaint: {symptoms_raw}  
> --- Symptom Analysis (from Step 1) ---  
> {step1_json}  
> --- Medical Reference Information (from Wikipedia, Step 2) ---  
> {step2_json}

**Why this shape:** The urgency field uses the four standard triage levels (based on the Manchester Triage System) as an enum. This allows the UI to map them to color-coded badges without string parsing. Including both Step 1 and Step 2 in the same prompt is deliberate — Step 3 is the integration point where structured clinical facts (Step 2) modify the severity judgment made from symptoms alone (Step 1).

**Prompt iteration:** Early versions did not include the original complaint text, only the structured JSON from Step 1. The model would occasionally over-triage mild symptoms because the JSON severity field said "moderate" but the original language ("a little discomfort") suggested otherwise. Adding the original complaint text as context allowed the model to calibrate its urgency judgment against what the patient actually said, reducing false urgency escalations.

---

### Step 4 — Appointment Planning

**System prompt:**
> You are a hospital patient coordinator. Given a triage assessment, prepare a structured appointment plan for the patient. Respond ONLY with valid JSON: `{"appointment_type": "...", "questions_for_doctor": [...], ...}`

**Why this shape:** The `questions_for_doctor` field was added after testing showed that patients find the report more actionable when given specific questions rather than general advice. The questions are generated by the LLM using the symptom profile from Step 1, so they are condition-specific rather than generic. Asking for exactly 5 questions prevents the model from producing 1 vague question or 12 overlapping ones.

---

### Step 5 — Final Report

**System prompt:**
> You are a medical report writer at a hospital. Synthesize all the information gathered through the assessment pipeline into a clear, structured patient report. Write in plain English the patient can understand. Format as Markdown with clear sections. Be warm but professional. Do NOT diagnose — frame conditions as 'possibilities to discuss with your doctor'.

**Why this shape:** The "do NOT diagnose" constraint is critical. Without it, the model sometimes writes "you have arrhythmia" instead of "arrhythmia is one possibility your doctor will want to rule out." The instruction to frame conditions as possibilities shifts the epistemic register from assertion to suggestion, which is appropriate for a pre-consultation tool. The Markdown format requirement ensures the output is directly renderable in both the Streamlit UI and the downloaded report file.
