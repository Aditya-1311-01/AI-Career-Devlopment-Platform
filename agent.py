from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver
from llm import get_llm
import chains

SYSTEM = (
    "You are a personal AI career coach. Use the tools to ground answers in the "
    "user's actual resume. If the resume lacks evidence, say so instead of guessing. "
    "Give concrete, prioritised, actionable advice."
)


def build_agent(vectorstore, target_role: str):
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    @tool
    def search_resume(query: str) -> str:
        """Search the user's resume for experience, projects or skills relevant to the query."""
        docs = retriever.invoke(query)
        return "\n---\n".join(d.page_content for d in docs)

    @tool
    def skill_gap(job_description: str) -> str:
        """Compare the resume against a pasted job description and return match score, missing skills and an action plan."""
        ctx = "\n".join(d.page_content for d in retriever.invoke(job_description))
        return chains.evaluate_job_fit(ctx, job_description).model_dump_json(indent=2)

    @tool
    def learning_roadmap(skill: str) -> str:
        """Create a 4-week learning roadmap for a skill the user wants to learn."""
        return get_llm(0.4).invoke(
            f"Create a practical 4-week roadmap to learn {skill} for a {target_role}. "
            "Weekly goals, one mini-project per week, free resources."
        ).content

    return create_react_agent(
        get_llm(0.3),
        tools=[search_resume, skill_gap, learning_roadmap],
        prompt=SYSTEM,
        checkpointer=MemorySaver(),
    )
