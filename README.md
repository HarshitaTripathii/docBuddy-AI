# Simple RAG FastAPI Demo

A very small project that still includes all 3 things from your resume:
- FastAPI backend
- RAG with FAISS + embeddings
- LangGraph validation + retry flow

## What it does
- `POST /ask` takes a user question
- FAISS retrieves the most relevant docs
- OpenAI generates the final answer using that context
- LangGraph validates input and retries if needed

## Setup
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Add your OpenAI key to `.env`.

## Run
```bashS
uvicorn main:app --reload
```

Open:
- `http://127.0.0.1:8000/docs`

## Try it
```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d "{\"question\": \"What is RAG?\"}"
```

- FastAPI handles requests and responses.
- FAISS stores embedded documents and returns relevant context.
- LangGraph controls validate -> retrieve -> answer -> check -> retry.
- This is a simple version that is easy to explain and extend.

## Official docs
- FastAPI: https://fastapi.tiangolo.com/
- LangChain: https://python.langchain.com/
- LangGraph: https://docs.langchain.com/oss/python/langgraph/overview
- FAISS: https://github.com/facebookresearch/faiss
