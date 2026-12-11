import os
from typing import Any, Dict, List, Tuple


def get_llm_mode() -> str:
    """Return active LLM backend based on configured environment keys."""
    if os.getenv("OPENAI_API_KEY", "").strip():
        return "openai"
    if os.getenv("GEMINI_API_KEY", "").strip():
        return "gemini"
    return "local-rag"


def _build_prompt(question: str, contexts: List[Dict[str, Any]]) -> str:
    if contexts:
        context_block = "\n\n".join(
            f"[{doc['id']}] {doc['title']} ({doc['category']}): {doc['content']}"
            for doc in contexts
        )
    else:
        context_block = "No matching knowledge base articles were found."

    return (
        "You are StudyBuddy AI, a helpful and concise student academic assistant.\n"
        "Answer the student's question using ONLY the provided context whenever possible, "
        "and cite the relevant source titles. If the context does not fully cover the question, "
        "be transparent and offer practical next steps.\n\n"
        f"Context:\n{context_block}\n\n"
        f"Student Question: {question}\n\n"
        "Answer:"
    )


def _local_rag_answer(question: str, contexts: List[Dict[str, Any]]) -> str:
    if not contexts:
        return (
            "I couldn't find a direct match in the student knowledge base for that question. "
            "Try asking about exam preparation, attendance policy, grading scales, assignments, "
            "sleep and wellness, office hours, or using the Score Predictor."
        )

    top = contexts[0]
    lines = [f"Based on **{top['title']}**: {top['content']}"]
    if len(contexts) > 1:
        related = ", ".join(f"**{doc['title']}**" for doc in contexts[1:])
        lines.append(f"\nRelated guidance from {related}: {contexts[1]['snippet']}")
    return "\n".join(lines)


def generate_rag_answer(question: str, contexts: List[Dict[str, Any]]) -> Tuple[str, str]:
    """Generate an answer grounded in retrieved RAG contexts.

    Returns (answer_text, mode_used). Falls back gracefully to 'local-rag'
    if no API key is configured or if a remote LLM call fails.
    """
    mode = get_llm_mode()
    prompt = _build_prompt(question, contexts)

    if mode == "openai":
        try:
            from openai import OpenAI

            client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
            model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
            resp = client.chat.completions.create(
                model=model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=350,
            )
            text = (resp.choices[0].message.content or "").strip()
            if text:
                return text, "openai"
        except Exception:
            pass

    if mode == "gemini":
        try:
            from google import genai

            client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
            model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
            resp = client.models.generate_content(model=model_name, contents=prompt)
            text = (getattr(resp, "text", None) or "").strip()
            if text:
                return text, "gemini"
        except Exception:
            pass

    return _local_rag_answer(question, contexts), "local-rag"
