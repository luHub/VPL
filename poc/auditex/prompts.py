from tokenizers import Tokenizer

CHANNEL, START, END, MSG = 200005, 200006, 200007, 200008

def encode_harmony_audit(
    tok: Tokenizer,
    context_slice: str,
    title: str,
    chunk_tex: str,
    idx: int,
    total: int,
) -> list[int]:
    """Natural plain-prose math review prompt matching app_v4.py Harmony formatting."""
    sys_msg = (
        "You are a careful mathematical reviewer checking a LaTeX paper. "
        "Write clear, natural English bullet points. Do not output JSON or tables."
    )
    user_msg = f"""Relevant prior definitions from this paper:
{context_slice}

Please check section "{title}" ({idx}/{total}) below for any mathematical errors, undefined symbols, missing domain restrictions, or unstated assumptions.
- Start each issue with [HIGH], [MEDIUM], or [LOW] followed by a short plain-English explanation.
- If the math is sound, simply reply: No structural issues found.

```latex
{chunk_tex}
```"""

    return (
        [START] + tok.encode("system", add_special_tokens=False).ids
        + [MSG] + tok.encode(sys_msg, add_special_tokens=False).ids + [END]
        + [START] + tok.encode("user", add_special_tokens=False).ids
        + [MSG] + tok.encode(user_msg, add_special_tokens=False).ids + [END]
        + [START] + tok.encode("assistant", add_special_tokens=False).ids
        + [CHANNEL] + tok.encode("final", add_special_tokens=False).ids + [MSG]
    )

def parse_audit_response(raw_generated: str) -> str:
    """Clean plain-prose response from gpt-oss-20b."""
    text = raw_generated.strip()
    return text if text else "No structural issues found."
