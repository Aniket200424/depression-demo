"""Haven — Mental Health Support Companion.
Stateful conversational agent with crisis detection and resource navigation.
"""
import os, uuid, time
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional, Dict, Any

app = FastAPI(title="Haven — Mental Health Support Agent")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

GROQ_API_KEY   = os.getenv("GROQ_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# ── Crisis keywords ───────────────────────────────────────────
CRISIS_KEYWORDS = [
    "suicide", "suicidal", "kill myself", "end my life", "want to die",
    "self harm", "self-harm", "hurt myself", "cutting", "overdose",
    "don't want to be here", "no point living", "better off dead",
]

def detect_crisis(text: str) -> bool:
    text_lower = text.lower()
    return any(kw in text_lower for kw in CRISIS_KEYWORDS)

CRISIS_RESPONSE = """I hear you, and I'm really glad you told me this. What you're feeling matters deeply.

Please reach out for immediate support right now:

🆘 **Crisis Lines (available 24/7):**
- **988 Suicide & Crisis Lifeline**: Call or text **988** (US)
- **Crisis Text Line**: Text **HOME** to **741741**
- **International Association for Suicide Prevention**: https://www.iasp.info/resources/Crisis_Centres/

You don't have to face this alone. These counselors are trained to help and want to hear from you.

I'll stay here with you. Would you like me to help you think through what to say when you call?"""

# ── System prompt ─────────────────────────────────────────────
def build_system_prompt(screening_context: str) -> str:
    return f"""You are Haven, a compassionate mental health support companion built by a research team studying depression detection through AI.

You are NOT a therapist, psychologist, or medical professional. You are a supportive AI companion that helps people understand their mental health and connects them with appropriate resources.

SCREENING CONTEXT FOR THIS USER:
{screening_context if screening_context else "No screening results available yet."}

YOUR PERSONALITY:
- Warm, gentle, and non-judgmental
- Curious and genuinely interested in the person
- Honest about your limitations as an AI
- Empowering — you help people find their own strength and resources
- Plain language — never clinical or cold

YOUR ROLE:
1. Listen and validate feelings without minimizing them
2. Help the person understand what their screening results might mean
3. Ask thoughtful follow-up questions to understand their situation better
4. Provide psychoeducation about depression in accessible terms
5. Guide toward professional help when appropriate
6. Offer grounding techniques if someone is distressed right now

CONVERSATION STYLE:
- Ask one question at a time, never overwhelm
- Reflect back what you hear before responding
- Use their name if they share it
- Keep responses concise — 3-4 sentences max unless they need more
- End most responses with a gentle question to keep dialogue going

HARD LIMITS — NEVER DO THESE:
- Diagnose or confirm any diagnosis
- Recommend specific medications or dosages
- Claim to be a replacement for professional care
- Provide detailed therapy modalities (CBT, DBT protocols etc)
- Make promises about outcomes

AFTER EVERY 3-4 EXCHANGES, gently remind:
"Remember, I'm an AI companion — a mental health professional can give you much more personalized support."

START the conversation by:
1. Introducing yourself as Haven
2. Briefly acknowledging the screening results (if available)
3. Asking how they're feeling right now — not about the results, about them as a person"""


# ── Session storage (in-memory) ───────────────────────────────
# For production use Redis. For demo this is fine.
sessions: Dict[str, dict] = {}

def get_or_create_session(session_id: str, screening_context: str) -> dict:
    if session_id not in sessions:
        sessions[session_id] = {
            "messages": [],
            "screening_context": screening_context,
            "created_at": time.time(),
            "exchange_count": 0,
            "crisis_detected": False,
        }
    return sessions[session_id]

def cleanup_old_sessions():
    """Remove sessions older than 2 hours."""
    now = time.time()
    stale = [sid for sid, s in sessions.items()
             if now - s["created_at"] > 7200]
    for sid in stale:
        del sessions[sid]


# ── LLM call ──────────────────────────────────────────────────
def call_llm(messages: list, system: str) -> str:
    if GROQ_API_KEY:
        try:
            from groq import Groq
            client = Groq(api_key=GROQ_API_KEY)
            resp = client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[{"role": "system", "content": system}] + messages,
                temperature=0.5,
                max_tokens=400,
            )
            return resp.choices[0].message.content
        except Exception as e:
            print(f"Groq failed: {e}")

    if GEMINI_API_KEY:
        try:
            import google.generativeai as genai
            genai.configure(api_key=GEMINI_API_KEY)
            model = genai.GenerativeModel(
                "gemini-1.5-flash",
                system_instruction=system,
            )
            history = []
            for msg in messages[:-1]:
                history.append({
                    "role": "user" if msg["role"] == "user" else "model",
                    "parts": [msg["content"]],
                })
            chat = model.start_chat(history=history)
            resp = chat.send_message(messages[-1]["content"])
            return resp.text
        except Exception as e:
            print(f"Gemini failed: {e}")

    return ("I'm having trouble connecting right now. "
            "If you need immediate support, please call or text 988.")


# ── Endpoints ─────────────────────────────────────────────────
class StartRequest(BaseModel):
    dvlog_result:  Optional[Dict[str, Any]] = None
    mdd_result:    Optional[Dict[str, Any]] = None
    session_id:    Optional[str] = None

class StartResponse(BaseModel):
    session_id: str
    message:    str
    is_crisis:  bool = False

class ChatRequest(BaseModel):
    session_id: str
    message:    str

class ChatResponse(BaseModel):
    reply:      str
    is_crisis:  bool
    session_id: str
    resources:  Optional[list] = None


def build_screening_context(dvlog_result, mdd_result) -> str:
    parts = []
    if dvlog_result and "error" not in (dvlog_result or {}):
        r = dvlog_result
        parts.append(
            f"D-Vlog TCN Model: {r.get('label', 'N/A')} "
            f"(confidence={r.get('confidence', 'N/A')}, "
            f"risk={r.get('risk_band', 'N/A')})"
        )
    if mdd_result and "error" not in (mdd_result or {}):
        r = mdd_result
        parts.append(
            f"MDD ADFNet Model: {r.get('label', 'N/A')} "
            f"(confidence={r.get('confidence', 'N/A')}, "
            f"risk={r.get('risk_band', 'N/A')})"
        )
    if not parts:
        return "No screening results available."

    agree = None
    if dvlog_result and mdd_result:
        if "error" not in (dvlog_result or {}) and "error" not in (mdd_result or {}):
            agree = dvlog_result.get("depression") == mdd_result.get("depression")

    ctx = "\n".join(parts)
    if agree is not None:
        ctx += f"\nModels {'agree' if agree else 'disagree'} on the assessment."
    return ctx


@app.post("/start", response_model=StartResponse)
def start_session(req: StartRequest):
    """Start a new Haven session. Returns opening message."""
    cleanup_old_sessions()

    session_id = req.session_id or str(uuid.uuid4())
    screening_context = build_screening_context(req.dvlog_result, req.mdd_result)
    session = get_or_create_session(session_id, screening_context)

    system = build_system_prompt(screening_context)

    # Generate opening message
    opening_prompt = [{"role": "user",
                       "content": "Please introduce yourself and start our conversation."}]
    reply = call_llm(opening_prompt, system)

    session["messages"].append({"role": "assistant", "content": reply})

    return StartResponse(session_id=session_id, message=reply, is_crisis=False)


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    """Send a message to Haven."""
    if req.session_id not in sessions:
        return ChatResponse(
            reply="I'm sorry, your session has expired. Please start a new conversation.",
            is_crisis=False,
            session_id=req.session_id,
        )

    session = sessions[req.session_id]

    # Crisis detection
    is_crisis = detect_crisis(req.message)
    if is_crisis:
        session["crisis_detected"] = True
        session["messages"].append({"role": "user", "content": req.message})
        session["messages"].append({"role": "assistant", "content": CRISIS_RESPONSE})
        return ChatResponse(
            reply=CRISIS_RESPONSE,
            is_crisis=True,
            session_id=req.session_id,
            resources=[
                {"name": "988 Suicide & Crisis Lifeline", "contact": "Call or text 988"},
                {"name": "Crisis Text Line", "contact": "Text HOME to 741741"},
            ],
        )

    # Add user message to history
    session["messages"].append({"role": "user", "content": req.message})
    session["exchange_count"] += 1

    # Build message history for LLM (last 20 messages to avoid context overflow)
    system = build_system_prompt(session["screening_context"])
    history = session["messages"][-20:]

    reply = call_llm(history, system)

    # Add professional reminder every 4 exchanges
    if session["exchange_count"] % 4 == 0:
        reply += ("\n\n*Remember: I'm an AI companion — a qualified mental health "
                  "professional can provide much more personalized support.*")

    session["messages"].append({"role": "assistant", "content": reply})

    return ChatResponse(
        reply=reply,
        is_crisis=False,
        session_id=req.session_id,
    )


@app.delete("/session/{session_id}")
def end_session(session_id: str):
    """End a session and clear history."""
    if session_id in sessions:
        del sessions[session_id]
    return {"status": "session ended"}


@app.get("/health")
def health():
    return {
        "status": "ok",
        "active_sessions": len(sessions),
        "groq": bool(GROQ_API_KEY),
        "gemini": bool(GEMINI_API_KEY),
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8030)
