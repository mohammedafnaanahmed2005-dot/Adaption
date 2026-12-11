"""IndicMind AI Educational Assistant: LLM + TF-IDF Dataset Retrieval fallback."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from modules.config import get_secret
from modules.dataset_manager import prepare_standard_copy


@dataclass
class ChatReply:
    """Structured response from IndicMind AI Assistant."""

    answer: str
    mode: str  # "llm" or "retrieval" or "no_match" or "error"
    provider: str
    confidence: float = 0.0
    matched_examples: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None


def detect_available_llm_provider() -> tuple[str, str]:
    """Return (provider_name, api_key) for the configured LLM provider, or ('none', '')."""
    preferred = get_secret("LLM_PROVIDER", "").lower()
    candidates = [
        ("gemini", get_secret("GEMINI_API_KEY")),
        ("openai", get_secret("OPENAI_API_KEY")),
        ("groq", get_secret("GROQ_API_KEY")),
    ]
    if preferred:
        for name, key in candidates:
            if name == preferred and key:
                return name, key
    for name, key in candidates:
        if key:
            return name, key
    return "none", ""


def retrieve_relevant_examples(
    query: str,
    dataset_df: pd.DataFrame,
    topic: str = "All",
    difficulty: str = "All",
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """Retrieve top-k matching instruction-response examples using char-ngram TF-IDF."""
    if not query.strip() or dataset_df is None or dataset_df.empty:
        return []

    working = prepare_standard_copy(dataset_df)
    working = working[
        working["instruction"].str.len().gt(0) & working["response"].str.len().gt(0)
    ].copy()

    if topic and topic != "All":
        filtered = working[working["topic"].str.lower() == topic.lower()]
        if not filtered.empty:
            working = filtered

    if difficulty and difficulty != "All":
        filtered = working[working["difficulty"].str.lower() == difficulty.lower()]
        if not filtered.empty:
            working = filtered

    if working.empty:
        return []

    working = working.reset_index(drop=True)
    corpus = (working["instruction"] + " " + working["response"]).tolist()
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
    corpus_matrix = vectorizer.fit_transform(corpus)
    query_vec = vectorizer.transform([query])
    scores = cosine_similarity(query_vec, corpus_matrix).flatten()

    top_indices = np.argsort(scores)[::-1][:top_k]
    matches: list[dict[str, Any]] = []
    for idx in top_indices:
        row = working.iloc[int(idx)]
        matches.append(
            {
                "instruction": row["instruction"],
                "response": row["response"],
                "language": row["language"] or "Unspecified",
                "topic": row["topic"] or "General",
                "difficulty": row["difficulty"] or "Unspecified",
                "similarity": round(float(scores[int(idx)]), 4),
            }
        )
    return matches


def _build_system_prompt(
    topic: str, difficulty: str, response_language: str, context_examples: list[dict[str, Any]]
) -> str:
    context_block = "\n".join(
        f"- Q: {ex['instruction']}\n  A: {ex['response']}"
        for ex in context_examples
        if ex["similarity"] >= 0.15
    )
    return (
        "You are IndicMind AI, a helpful Telugu-English educational assistant for Indian students.\n"
        f"Target response language: {response_language}.\n"
        f"Topic focus: {topic}. Difficulty level: {difficulty}.\n"
        "Be accurate, encouraging, and clear. If you are unsure, say so honestly instead of fabricating facts.\n"
        + (f"\nRelevant dataset examples for grounding:\n{context_block}" if context_block else "")
    )


def _call_llm(provider: str, api_key: str, system_prompt: str, user_query: str) -> str:
    """Call the configured LLM provider cleanly."""
    model_override = get_secret("LLM_MODEL", "")

    if provider == "gemini":
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        model_name = model_override or "gemini-2.5-flash"
        resp = client.models.generate_content(
            model=model_name,
            contents=user_query,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0.3,
            ),
        )
        return resp.text or ""

    if provider == "openai":
        from openai import OpenAI

        client = OpenAI(api_key=api_key)
        model_name = model_override or "gpt-4o-mini"
        resp = client.chat.completions.create(
            model=model_name,
            temperature=0.3,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_query},
            ],
        )
        return resp.choices[0].message.content or ""

    if provider == "groq":
        from groq import Groq

        client = Groq(api_key=api_key)
        model_name = model_override or "llama-3.3-70b-versatile"
        resp = client.chat.completions.create(
            model=model_name,
            temperature=0.3,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_query},
            ],
        )
        return resp.choices[0].message.content or ""

    raise ValueError(f"Unsupported LLM provider: {provider}")


def answer_question(
    query: str,
    dataset_df: pd.DataFrame,
    topic: str = "All",
    difficulty: str = "All",
    response_language: str = "Bilingual (Telugu-English)",
    min_retrieval_similarity: float = 0.18,
    use_llm_if_available: bool = True,
) -> ChatReply:
    """Answer a student question using configured LLM or honest TF-IDF dataset retrieval."""
    if not query or not query.strip():
        return ChatReply(
            answer="Please enter a question in Telugu, English, or Telugu-English.",
            mode="error",
            provider="none",
            error="Empty query",
        )

    matches = retrieve_relevant_examples(
        query=query,
        dataset_df=dataset_df,
        topic=topic,
        difficulty=difficulty,
        top_k=3,
    )

    provider, api_key = detect_available_llm_provider()
    if use_llm_if_available and provider != "none" and api_key:
        try:
            sys_prompt = _build_system_prompt(topic, difficulty, response_language, matches)
            llm_text = _call_llm(provider, api_key, sys_prompt, query)
            if llm_text.strip():
                return ChatReply(
                    answer=llm_text.strip(),
                    mode="llm",
                    provider=provider,
                    confidence=matches[0]["similarity"] if matches else 0.0,
                    matched_examples=matches,
                )
        except Exception as exc:
            # Fall back to retrieval if LLM fails, surfacing error note
            if matches and matches[0]["similarity"] >= min_retrieval_similarity:
                best = matches[0]
                return ChatReply(
                    answer=(
                        f"[LLM Error: {exc} — Falling back to Dataset Retrieval (Non-Generative)]\n\n"
                        f"{best['response']}"
                    ),
                    mode="retrieval",
                    provider="tfidf-fallback",
                    confidence=best["similarity"],
                    matched_examples=matches,
                    error=str(exc),
                )
            return ChatReply(
                answer=f"LLM request failed ({exc}) and no suitable dataset example was found.",
                mode="error",
                provider=provider,
                error=str(exc),
            )

    # Retrieval-only mode (no LLM API key configured)
    if not matches or matches[0]["similarity"] < min_retrieval_similarity:
        best_score = matches[0]["similarity"] if matches else 0.0
        return ChatReply(
            answer=(
                "No suitable matching example was found in the active dataset "
                f"(highest TF-IDF similarity: {best_score:.2f}, threshold: {min_retrieval_similarity:.2f}). "
                "In Dataset-Retrieval mode, IndicMind AI does not fabricate answers. "
                "Try rephrasing your question, switching Topic/Difficulty to 'All', or configuring an LLM API key."
            ),
            mode="no_match",
            provider="tfidf-retrieval",
            confidence=best_score,
            matched_examples=matches,
        )

    best = matches[0]
    return ChatReply(
        answer=best["response"],
        mode="retrieval",
        provider="tfidf-retrieval",
        confidence=best["similarity"],
        matched_examples=matches,
    )
