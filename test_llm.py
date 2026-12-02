from dotenv import load_dotenv
load_dotenv()

from llm import get_llm

print(get_llm().invoke("Hello").content)