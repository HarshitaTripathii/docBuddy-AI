from __future__ import annotations

import os
from pathlib import Path
from typing import TypedDict

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph


load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
DOCS_PATH = BASE_DIR / "data" / "docs.txt"


class AskRequest(BaseModel):
    question: str


class AskResponse(BaseModel):
    answer: str
    sources: list[str]
    attempts: int


class GraphState(TypedDict):
    question: str
    context: list[str]
    answer: str
    attempts: int
    needs_retry: bool


def load_docs() -> list[str]:
    text = DOCS_PATH.read_text(encoding="utf-8")
    return [chunk.strip() for chunk in text.split("\n\n") if chunk.strip()]


def build_vectorstore() -> FAISS:
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    return FAISS.from_texts(load_docs(), embeddings)


VECTORSTORE = build_vectorstore()
RETRIEVER = VECTORSTORE.as_retriever(search_kwargs={"k": 2})

PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful assistant. Answer only from the given context. "
            "If the context is not enough, say you don't know.",
        ),
        (
            "user",
            "Question: {question}\n\nContext:\n{context}",
        ),
    ]
)

app = FastAPI(title="Simple RAG Demo", version="1.0.0")


def get_llm() -> ChatOpenAI:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise HTTPException(
            status_code=400,
            detail="Set OPENAI_API_KEY in a .env file to use the LLM answer step.",
        )
    return ChatOpenAI(model="gpt-4o-mini", temperature=0)


def validate_question(state: GraphState) -> dict:
    question = state["question"].strip()
    if len(question) < 3:
        return {"answer": "Please ask a longer question.", "needs_retry": False}
    return {"question": question, "needs_retry": True}


def retrieve_context(state: GraphState) -> dict:
    docs = RETRIEVER.invoke(state["question"])
    return {"context": [doc.page_content for doc in docs]}


def answer_question(state: GraphState) -> dict:
    llm = get_llm()
    context_text = "\n\n".join(state["context"])
    messages = PROMPT.format_messages(question=state["question"], context=context_text)
    result = llm.invoke(messages)
    return {"answer": result.content, "attempts": state["attempts"] + 1}


def check_answer(state: GraphState) -> dict:
    answer = state["answer"].strip()
    needs_retry = len(answer) < 30 and state["attempts"] < 2
    return {"needs_retry": needs_retry}


def retry_hint(state: GraphState) -> dict:
    return {
        "question": state["question"] + " Please answer clearly using the context.",
    }


builder = StateGraph(GraphState)
builder.add_node("validate", validate_question)
builder.add_node("retrieve", retrieve_context)
builder.add_node("answer", answer_question)
builder.add_node("check", check_answer)
builder.add_node("retry", retry_hint)

builder.set_entry_point("validate")
builder.add_conditional_edges(
    "validate",
    lambda state: "retrieve" if state.get("needs_retry", True) else END,
    {"retrieve": "retrieve", END: END},
)
builder.add_edge("retrieve", "answer")
builder.add_edge("answer", "check")
builder.add_conditional_edges(
    "check",
    lambda state: "retry" if state.get("needs_retry") else END,
    {"retry": "retry", END: END},
)
builder.add_edge("retry", "answer")

graph = builder.compile()


@app.get("/")
def root():
    return {"message": "Simple RAG FastAPI app is running"}


@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest):
    result = graph.invoke(
        {
            "question": payload.question,
            "context": [],
            "answer": "",
            "attempts": 0,
            "needs_retry": True,
        }
    )
    return AskResponse(
        answer=result["answer"],
        sources=result.get("context", []),
        attempts=result["attempts"],
    )
