"""Long tool results in parts, for MCP clients that won't take them whole.

Claude Code saves a tool result over about 50 KB to a file instead of showing
it, and a run of Claude the game summons has no tools to read files. So a long
result (a scene's job, a long game's table) comes in parts of at most
PAGE_CHARS, split between paragraphs, each saying how to get the next one.
"""

PAGE_CHARS = 30_000


def page(text: str, part: int, next_part: str) -> str:
    """Part ``part`` (from 1) of ``text``. ``next_part`` says how to ask for
    another part, with {part} for its number, e.g. "next_job(job=3, part={part})"."""
    parts = split(text)
    if not 1 <= part <= len(parts):
        raise ValueError(f"There are {len(parts)} part(s); ask for 1 to {len(parts)}")
    if len(parts) == 1:
        return parts[0]
    head = f"[Part {part} of {len(parts)}."
    if part < len(parts):
        head += f" Read every part before you act: {next_part.format(part=part + 1)}"
    return head + "]\n\n" + parts[part - 1]


def split(text: str) -> list[str]:
    """``text`` in parts of at most PAGE_CHARS, between paragraphs where it can."""
    parts: list[str] = []
    rest = text
    while len(rest) > PAGE_CHARS:
        cut = rest.rfind("\n\n", 0, PAGE_CHARS)
        if cut <= PAGE_CHARS // 2:
            cut = rest.rfind("\n", 0, PAGE_CHARS)
        if cut <= PAGE_CHARS // 2:
            cut = PAGE_CHARS
        parts.append(rest[:cut])
        rest = rest[cut:].lstrip("\n")
    return [*parts, rest]
