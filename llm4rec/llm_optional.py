from __future__ import annotations

import os

from openai import OpenAI


def maybe_generate_llm_explanation(prompt: str) -> str | None:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return None

    client = OpenAI(api_key=api_key, base_url=os.getenv("OPENAI_API_BASE"))
    response = client.responses.create(
        model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
        input=prompt,
        temperature=0.4,
    )
    return response.output_text.strip() if response.output_text else None
