import os
from langchain_groq import ChatGroq


def get_llm(temperature: float = 0.3) -> ChatGroq:
    return ChatGroq(
        model="openai/gpt-oss-120b",
        temperature=temperature,
        api_key=os.getenv("GROQ_API_KEY"),
    )