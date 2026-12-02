# AI Career Development Platform

Groq (LLM) + LangChain (chains, RAG) + LangGraph (agent) + FAISS + Streamlit.

## Run locally
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # add your key from console.groq.com
streamlit run app.py
```

## Deploy (Streamlit Community Cloud - free)
1. Push this folder to a GitHub repo (do NOT commit .env).
2. share.streamlit.io -> New app -> pick repo, main file `app.py`.
3. Advanced settings -> Secrets:  GROQ_API_KEY = "gsk_..."
4. Deploy.

## Deploy (Docker: Render / Hugging Face Spaces / Railway)
```bash
docker build -t career-ai .
docker run -p 8501:8501 -e GROQ_API_KEY=gsk_... career-ai
```
