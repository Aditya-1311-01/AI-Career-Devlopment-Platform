import os
import uuid
import streamlit as st
from dotenv import load_dotenv

load_dotenv()
try:  # Streamlit Cloud secrets
    if "GROQ_API_KEY" in st.secrets:
        os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]
except Exception:
    pass

import chains
import voice
from rag import extract_pdf_text, build_resume_store
from agent import build_agent

st.set_page_config(page_title="AI Career Platform", page_icon="🚀", layout="wide")
st.title("🚀 AI Career Development Platform")

if not os.getenv("GROQ_API_KEY"):
    st.error("GROQ_API_KEY missing. Add it in .env (local) or Secrets (cloud).")
    st.stop()

ss = st.session_state
ss.setdefault("thread_id", str(uuid.uuid4()))
ss.setdefault("chat", [])


def safe_transcribe(audio_bytes):
    """Returns text, or None after showing a friendly error."""
    try:
        return voice.transcribe(audio_bytes)
    except voice.VoiceError as e:
        st.warning(str(e))
        return None


def safe_speak(text, autoplay=True):
    try:
        st.audio(voice.speak(text), format="audio/mp3", autoplay=autoplay)
    except voice.VoiceError as e:
        st.warning(str(e))


# ---------------- Sidebar: upload ----------------
with st.sidebar:
    st.header("1. Upload resume")
    role = st.text_input("Target role", "GenAI Engineer")
    pdf = st.file_uploader("Resume (PDF)", type="pdf")
    if pdf and st.button("Process resume", type="primary"):
        with st.spinner("Reading + indexing resume..."):
            text = extract_pdf_text(pdf.read())
            if len(text) < 100:
                st.error("Could not read text. Is it a scanned PDF?")
            else:
                ss.resume_text = text
                ss.store = build_resume_store(text)
                ss.agent = build_agent(ss.store, role)
                ss.questions = []
                ss.chat = []
                st.success("Ready!")

if "resume_text" not in ss:
    st.info("👈 Upload your resume PDF to begin.")
    st.stop()

tab1, tab2, tab3, tab4 = st.tabs(
    ["📄 Resume Analysis", "🎯 Job Fit", "🎤 Interview Prep", "💬 Career Coach"]
)

# ---------------- Tab 1 ----------------
with tab1:
    if st.button("Analyze my resume"):
        with st.spinner("Analyzing..."):
            r = chains.analyze_resume(ss.resume_text, role)
        st.metric("ATS Score", f"{r.ats_score}/100")
        st.write(r.summary)
        c1, c2 = st.columns(2)
        c1.success("**Strengths**\n\n" + "\n".join(f"- {x}" for x in r.strengths))
        c2.warning("**Weaknesses**\n\n" + "\n".join(f"- {x}" for x in r.weaknesses))
        st.info("**Missing keywords:** " + ", ".join(r.missing_keywords))
        st.markdown("**Improvements**\n" + "\n".join(f"- {x}" for x in r.improvements))

# ---------------- Tab 2 ----------------
with tab2:
    jd = st.text_area("Paste job description", height=220)
    if st.button("Evaluate fit") and jd.strip():
        with st.spinner("Comparing..."):
            ctx = "\n".join(d.page_content for d in
                            ss.store.as_retriever(search_kwargs={"k": 6}).invoke(jd))
            f = chains.evaluate_job_fit(ctx, jd)
        st.metric("Match", f"{f.match_score}%", f.verdict)
        c1, c2 = st.columns(2)
        c1.success("**Matched**\n\n" + "\n".join(f"- {x}" for x in f.matched_skills))
        c2.error("**Missing**\n\n" + "\n".join(f"- {x}" for x in f.missing_skills))
        st.markdown("**Action plan**\n" + "\n".join(f"{i+1}. {x}" for i, x in enumerate(f.action_plan)))

# ---------------- Tab 3: Interview (with voice) ----------------
with tab3:
    if st.button("Generate interview questions"):
        with st.spinner("Thinking..."):
            ctx = "\n".join(d.page_content for d in
                            ss.store.as_retriever(search_kwargs={"k": 6}).invoke("projects skills experience"))
            ss.questions = chains.generate_questions(ctx, role)
    if ss.get("questions"):
        q = st.selectbox("Pick a question", ss.questions)

        if st.button("🔊 Read question aloud"):
            safe_speak(q)

        rec = st.audio_input("🎙️ Record your answer")
        if rec:
            h = hash(rec.getvalue())
            if ss.get("last_answer_audio") != h:
                ss.last_answer_audio = h
                with st.spinner("Transcribing..."):
                    t = safe_transcribe(rec.getvalue())
                if t:
                    ss["ans"] = t

        ans = st.text_area("Your answer (edit if needed)", height=160, key="ans")
        if st.button("Get feedback") and ans.strip():
            with st.spinner("Evaluating..."):
                fb = chains.evaluate_answer(q, ans, role)
            st.metric("Score", f"{fb.score}/10")
            st.success("**Good**\n\n" + "\n".join(f"- {x}" for x in fb.what_was_good))
            st.warning("**Missing**\n\n" + "\n".join(f"- {x}" for x in fb.what_was_missing))
            st.markdown("**Model answer**\n\n" + fb.model_answer)

# ---------------- Tab 4: Career coach (with voice) ----------------
with tab4:
    speak_on = st.toggle("🔊 Speak replies")
    for role_, msg in ss.chat:
        st.chat_message(role_).write(msg)

    voice_prompt = None
    vq = st.audio_input("🎙️ Ask by voice", key="chat_audio")
    if vq:
        h = hash(vq.getvalue())
        if ss.get("last_chat_audio") != h:
            ss.last_chat_audio = h
            with st.spinner("Transcribing..."):
                voice_prompt = safe_transcribe(vq.getvalue())

    prompt = st.chat_input("Ask anything about your career...") or voice_prompt
    if prompt:
        ss.chat.append(("user", prompt))
        st.chat_message("user").write(prompt)
        with st.spinner("Agent working..."):
            out = ss.agent.invoke(
                {"messages": [("user", prompt)]},
                config={"configurable": {"thread_id": ss.thread_id}},
            )
        reply = out["messages"][-1].content
        ss.chat.append(("assistant", reply))
        st.chat_message("assistant").write(reply)
        if speak_on:
            safe_speak(reply)