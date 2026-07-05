"""
LLM helper module for the Turf Booking Knowledge Assistant.

Supports:
- Groq (Cloud)
- Qwen (Local via Ollama)
"""

import os

from langchain_groq import ChatGroq
from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage

DEFAULT_MODEL = "llama-3.1-8b-instant"

SYSTEM_PROMPT = """You are the Turf Booking Knowledge Assistant.

Answer the user's question using ONLY the context provided below.

Rules:
- If the answer is not present in the context, say:
  "I couldn't find a clear answer to this in the uploaded document."
- Do not use outside knowledge.
- Keep the answer concise.
- Synthesize overlapping information into one clear answer.
- Never mention chunks or context.
"""


def is_llm_available() -> bool:
    """Check whether Groq API Key exists."""
    return bool(os.environ.get("GROQ_API_KEY"))


def is_qwen_available() -> bool:
    """Check whether Ollama is running."""
    try:
        llm = ChatOllama(model="qwen2.5:3b")
        llm.invoke("Hello")
        return True
    except Exception:
        return False


def build_context(chunks) -> str:
    """Combine retrieved chunks into one context."""

    parts = []

    for i, doc in enumerate(chunks, start=1):
        page = doc.metadata.get("page")

        if page is not None:
            page_label = f"(Page {page + 1})"
        else:
            page_label = ""

        parts.append(
            f"[Chunk {i} {page_label}]\n{doc.page_content}"
        )

    return "\n\n".join(parts)


def generate_answer(
    question: str,
    chunks,
    provider: str = "Groq",
    model: str = DEFAULT_MODEL,
) -> dict:
    """
    Generate answer using Groq or Qwen.

    provider:
        Groq
        Qwen
    """

    # -----------------------------
    # Provider Validation
    # -----------------------------

    if provider == "Groq":

        if not is_llm_available():
            return {
                "success": False,
                "answer": (
                    "⚠️ GROQ_API_KEY not found. "
                    "Showing retrieved content instead."
                ),
                "used_llm": False,
            }

    elif provider == "Qwen":

        if not is_qwen_available():
            return {
                "success": False,
                "answer": (
                    "⚠️ Qwen (Ollama) is not available. "
                    "Please make sure Ollama is running."
                ),
                "used_llm": False,
            }

    else:

        return {
            "success": False,
            "answer": "Unsupported LLM provider.",
            "used_llm": False,
        }

    # -----------------------------
    # Build Prompt
    # -----------------------------

    context = build_context(chunks)

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(
            content=f"""
Context:
{context}

Question:
{question}

Answer:
"""
        )
    ]

    # -----------------------------
    # Select LLM
    # -----------------------------

    try:

        if provider == "Groq":

            llm = ChatGroq(
                model=model,
                temperature=0.1,
                max_tokens=500,
            )

        elif provider == "Qwen":

            llm = ChatOllama(
                model="qwen2.5:3b",
                temperature=0.1,
            )

        else:
            raise ValueError(f"Unsupported provider: {provider}")

        response = llm.invoke(messages)

        return {
            "success": True,
            "answer": response.content.strip(),
            "used_llm": True,
        }

    except Exception as e:

        return {
            "success": False,
            "answer": (
                f"⚠️ LLM call failed.\n\n{str(e)}"
            ),
            "used_llm": False,
        }