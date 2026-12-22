from tokenizers import Tokenizer

CHANNEL, START, END, MSG = 200005, 200006, 200007, 200008

def encode_driver_prompt(
    tok: Tokenizer,
    mode: str,
    context_slice: str,
    rel_file: str,
    func_name: str,
    code_chunk: str,
    idx: int,
    total: int,
) -> list[int]:
    if mode == "audit":
        sys_msg = (
            "You are a Linux kernel maintainer reviewing a driver in drivers/staging. "
            "Write clear, concise English bullet points. Do not output JSON or tables."
        )
        user_msg = (
            f"Related structs and callees in this driver:\n{context_slice}\n\n"
            f"Review `{rel_file}` -> `{func_name}` ({idx}/{total}) for kernel defects or staging cleanup issues "
            "(missing error unwinding/kfree, race conditions/missing locks, unchecked copy_from_user, or deprecated APIs).\n"
            "- Start each issue with [HIGH], [MEDIUM], or [LOW] followed by a short plain-English explanation.\n"
            "- If the code looks sound, simply reply: No defects found.\n\n"
            f"```c\n{code_chunk}\n```"
        )
    else:
        sys_msg = (
            "You are a Linux kernel mentor explaining a device driver clearly to an engineer. "
            "Write 2 to 4 concise plain-English bullet points. Do not output JSON or tables."
        )
        user_msg = (
            f"Related structs and callees in this driver:\n{context_slice}\n\n"
            f"Explain what `{rel_file}` -> `{func_name}` ({idx}/{total}) does in plain English:\n"
            "- Cover its role in the driver lifecycle (init/probe, hardware I/O, IRQ, or teardown), "
            "key data structures touched, and any locks or hardware side effects.\n\n"
            f"```c\n{code_chunk}\n```"
        )
    return (
        [START] + tok.encode("system", add_special_tokens=False).ids
        + [MSG] + tok.encode(sys_msg, add_special_tokens=False).ids + [END]
        + [START] + tok.encode("user", add_special_tokens=False).ids
        + [MSG] + tok.encode(user_msg, add_special_tokens=False).ids + [END]
        + [START] + tok.encode("assistant", add_special_tokens=False).ids
        + [CHANNEL] + tok.encode("final", add_special_tokens=False).ids + [MSG]
    )

def parse_driver_response(raw_generated: str, mode: str) -> str:
    clean_lines = []
    for ln in raw_generated.splitlines():
        if "……" in ln or "\u2028" in ln or ln.count("‑") > 4 or ln.count("?") > 4:
            break
        clean_lines.append(ln)
    text = "\n".join(clean_lines).strip()
    if not text:
        return "No defects found." if mode == "audit" else "No explanation generated."
    return text
