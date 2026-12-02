from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from llm import get_llm


# ---------- 1. Resume analysis ----------
class ResumeReport(BaseModel):
    ats_score: int = Field(description="ATS-friendliness score 0-100")
    summary: str
    strengths: list[str]
    weaknesses: list[str]
    missing_keywords: list[str]
    improvements: list[str] = Field(description="Concrete rewrite suggestions")


def analyze_resume(resume_text: str, target_role: str) -> ResumeReport:
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a strict senior technical recruiter. Review the resume "
                   "for the target role. Be specific, never generic."),
        ("human", "Target role: {role}\n\nRESUME:\n{resume}"),
    ])
    chain = prompt | get_llm(0.2).with_structured_output(ResumeReport)
    return chain.invoke({"role": target_role, "resume": resume_text})


# ---------- 2. Job fit ----------
class JobFit(BaseModel):
    match_score: int = Field(description="0-100")
    verdict: str = Field(description="Strong fit / Moderate fit / Weak fit")
    matched_skills: list[str]
    missing_skills: list[str]
    action_plan: list[str] = Field(description="Steps to close the gap, ordered by priority")


def evaluate_job_fit(resume_context: str, job_description: str) -> JobFit:
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You compare a candidate against a job description honestly. "
                   "Only credit skills that are evidenced in the resume."),
        ("human", "JOB DESCRIPTION:\n{jd}\n\nRESUME EVIDENCE:\n{resume}"),
    ])
    chain = prompt | get_llm(0.1).with_structured_output(JobFit)
    return chain.invoke({"jd": job_description, "resume": resume_context})


# ---------- 3. Interview prep ----------
class QuestionSet(BaseModel):
    questions: list[str]


class AnswerFeedback(BaseModel):
    score: int = Field(description="0-10")
    what_was_good: list[str]
    what_was_missing: list[str]
    model_answer: str


def generate_questions(resume_context: str, role: str, n: int = 8) -> list[str]:
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an interviewer. Mix technical, project-deep-dive and "
                   "behavioural questions based on the candidate's own resume."),
        ("human", "Role: {role}\nNumber of questions: {n}\n\nRESUME:\n{resume}"),
    ])
    chain = prompt | get_llm(0.6).with_structured_output(QuestionSet)
    return chain.invoke({"role": role, "n": n, "resume": resume_context}).questions


def evaluate_answer(question: str, answer: str, role: str) -> AnswerFeedback:
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an interview coach. Grade the answer strictly and give a "
                   "better model answer."),
        ("human", "Role: {role}\nQuestion: {q}\nCandidate answer: {a}"),
    ])
    chain = prompt | get_llm(0.2).with_structured_output(AnswerFeedback)
    return chain.invoke({"role": role, "q": question, "a": answer})
