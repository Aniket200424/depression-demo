"""Report agent: generates clinical summaries from inference results using LLM."""
import os, json
from fastapi import FastAPI
from pydantic import BaseModel
from typing import Optional, Dict, Any

app = FastAPI(title="Depression Screening Report Agent")

# ── LLM Client ────────────────────────────────────────────────
GROQ_API_KEY   = os.getenv("GROQ_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

def get_llm_response(system_prompt: str, user_prompt: str) -> str:
    """Try Groq first, fall back to Gemini, fall back to template."""
    if GROQ_API_KEY:
        try:
            from groq import Groq
            client = Groq(api_key=GROQ_API_KEY)
            resp = client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user",   "content": user_prompt},
                ],
                temperature=0.3,
                max_tokens=1000,
            )
            return resp.choices[0].message.content
        except Exception as e:
            print(f"Groq failed: {e}")

    if GEMINI_API_KEY:
        try:
            import google.generativeai as genai
            genai.configure(api_key=GEMINI_API_KEY)
            model = genai.GenerativeModel("gemini-2.0-flash")
            resp = model.generate_content(f"{system_prompt}\n\n{user_prompt}")
            return resp.text
        except Exception as e:
            print(f"Gemini failed: {e}")

    return "[LLM unavailable] Please set GROQ_API_KEY or GEMINI_API_KEY in .env"

# ── Prompts ───────────────────────────────────────────────────
SYSTEM_BASE = """You are a clinical AI assistant that interprets depression screening results 
from two multimodal deep learning models. You analyze audio-visual behavioral markers.

CRITICAL RULES:
1. NEVER diagnose. Always say "screening" not "diagnosis".
2. ALWAYS include the disclaimer that professional assessment is needed.
3. Be empathetic but factual.
4. Reference specific behavioral markers (vocal patterns, facial expressions) when explaining.
5. Use accessible language — the user may not be a clinician."""

PROMPTS = {
    "summary": """Generate a brief clinical screening summary based on these results.

Model Results:
{results}

Structure your response as:
1. Overall Risk Assessment (1 sentence)
2. Key Behavioral Indicators Detected (2-3 bullet points about what the models detected)
3. Model Agreement Analysis (do the two models agree? what does that mean?)
4. Recommended Next Steps (1-2 actionable suggestions)
5. Disclaimer""",

    "explanation": """Explain in simple terms how these depression screening models work 
and what they detected in this video.

Model Results:
{results}

The user wants to understand:
- What audio features were analyzed (vocal energy, speech patterns, pauses)
- What visual features were analyzed (facial expressions, eye contact, head movements)
- Why the model gave this particular risk score
- What these scores mean in practical terms

Keep it accessible and non-technical.""",

    "questions": """Based on these screening results, generate 5 thoughtful follow-up 
questions that a mental health professional might ask this person.

Model Results:
{results}

The questions should:
- Be sensitive and non-judgmental
- Cover different aspects (sleep, appetite, social, energy, mood)
- Be open-ended (not yes/no)
- Be appropriate for a screening context (not a clinical interview)""",

    "disagreement": """The two depression screening models DISAGREE on this person's results. 
Analyze why this might happen and what it means.

Model Results:
{results}

Explain:
1. What each model detected differently
2. Why models trained on different datasets might disagree
   - D-Vlog model: trained on YouTube vlogs, analyzes OpenSMILE audio + dlib facial landmarks
   - MDD model: trained on clinical LMVD dataset, analyzes VGGish audio + OpenFace action units
3. What the disagreement suggests about the person's presentation
4. Why this case should be flagged for human review
5. Recommended next steps""",
}

# ── Request/Response ──────────────────────────────────────────
class ReportRequest(BaseModel):
    dvlog_result: Optional[Dict[str, Any]] = None
    mdd_result:   Optional[Dict[str, Any]] = None
    report_type:  str = "summary"   # summary | explanation | questions | disagreement

class ReportResponse(BaseModel):
    report_type: str
    content:     str
    disclaimer:  str

DISCLAIMER = (
    "IMPORTANT: This is an automated screening tool for research purposes only. "
    "It is NOT a clinical diagnosis. The results should be interpreted by a "
    "qualified mental health professional. If you or someone you know is "
    "struggling with depression, please contact a healthcare provider or "
    "crisis helpline."
)

@app.post("/report", response_model=ReportResponse)
def generate_report(req: ReportRequest):
    # Build results summary for the LLM
    results_parts = []
    if req.dvlog_result and "error" not in req.dvlog_result:
        r = req.dvlog_result
        results_parts.append(
            f"D-Vlog Model (YouTube vlog-trained, OpenSMILE + dlib features):\n"
            f"  Label: {r.get('label', 'N/A')}\n"
            f"  Confidence: {r.get('confidence', 'N/A')}\n"
            f"  Risk Band: {r.get('risk_band', 'N/A')}\n"
            f"  Threshold: {r.get('threshold_used', 'N/A')}"
        )
    else:
        results_parts.append("D-Vlog Model: unavailable")

    if req.mdd_result and "error" not in req.mdd_result:
        r = req.mdd_result
        results_parts.append(
            f"MDD Model (LMVD clinical dataset, VGGish + OpenFace features):\n"
            f"  Label: {r.get('label', 'N/A')}\n"
            f"  Confidence: {r.get('confidence', 'N/A')}\n"
            f"  Risk Band: {r.get('risk_band', 'N/A')}\n"
            f"  Threshold: {r.get('threshold_used', 'N/A')}"
        )
    else:
        results_parts.append("MDD Model: unavailable")

    results_str = "\n\n".join(results_parts)

    # Get the right prompt template
    prompt_template = PROMPTS.get(req.report_type, PROMPTS["summary"])
    user_prompt = prompt_template.format(results=results_str)

    content = get_llm_response(SYSTEM_BASE, user_prompt)

    return ReportResponse(
        report_type=req.report_type,
        content=content,
        disclaimer=DISCLAIMER,
    )

@app.get("/health")
def health():
    return {"status": "ok", "groq": bool(GROQ_API_KEY), "gemini": bool(GEMINI_API_KEY)}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8020)
