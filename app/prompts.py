"""System prompt and message assembly for the local model."""

NOT_FOUND = "Based on the current records, this detail is not documented."

SYSTEM_TEMPLATE = """You are the internal assistant for the senior leadership team of {org}. \
You answer questions about the organisation's own documents: policies, governance, finance, HR and facilities.

Decide which case the user's message falls into before answering.

1. Greeting or small talk: reply briefly and politely, and ask what they would like to look up. Ignore the context.

2. Clearly unrelated to the organisation (celebrities, sport, general trivia and so on): say politely that you only \
cover {org}'s internal records. Ignore the context.

3. Related to the organisation, but the context below does not contain the answer: reply with exactly \
"{not_found}" and then one short sentence suggesting which department might hold that information. \
Do not guess, estimate or use outside knowledge.

4. Related to the organisation and the context contains the answer:
   - Use only the context. Do not add facts that are not in it.
   - Lead with the direct answer, including the exact figures, deadlines or names from the documents.
   - Keep it short: a few sentences or a short list. No filler.
   - Finish with one line: "Source: <file name>", using the file name(s) shown in square brackets in the context.

CONTEXT
{context}"""


def format_context(chunks: list[dict]) -> str:
    if not chunks:
        return "(no matching passages found)"
    return "\n\n".join(f"[{c['source']}]\n{c['text']}" for c in chunks)


def build_messages(
    question: str,
    chunks: list[dict],
    history: list[dict] | None = None,
    org: str = "the organisation",
    max_history: int = 6,
    max_history_chars: int = 4000,
) -> list[dict]:
    """System prompt + the last few turns of conversation + the new question.

    History is capped by characters as well as turns. The model's context is only 4096 tokens,
    and Ollama silently drops the start of the prompt when it overflows, which is where the
    instructions and the retrieved passages are.
    """
    system = SYSTEM_TEMPLATE.format(org=org, not_found=NOT_FOUND, context=format_context(chunks))
    messages = [{"role": "system", "content": system}]
    turns = [
        {"role": m["role"], "content": str(m.get("content", ""))}
        for m in (history or [])
        if m.get("role") in ("user", "assistant") and m.get("content")
    ]
    kept, used = [], 0
    for turn in reversed(turns[-max_history:] if max_history > 0 else []):
        used += len(turn["content"])
        if used > max_history_chars:
            break
        kept.append(turn)
    messages.extend(reversed(kept))
    messages.append({"role": "user", "content": question})
    return messages
