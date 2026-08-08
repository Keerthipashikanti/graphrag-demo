import logging
import re
from typing import Optional, Tuple

logger = logging.getLogger(__name__)

SECTION_RE = re.compile(r"^(\d+(\.\d+){0,4})\s+(.+)")


def detect_section_number(text: str) -> Tuple[Optional[str], str]:
    m = SECTION_RE.match(text.strip())
    if m:
        return m.group(1), m.group(3).strip()
    return None, text.strip()


def get_parent_section(section: str) -> Optional[str]:
    parts = section.split(".")
    if len(parts) <= 1:
        return None
    return ".".join(parts[:-1])


def get_section_level(section: str) -> int:
    if not section:
        return 0
    return len(section.split("."))


def build_chunks(
    raw_elements: list[dict], doc_id: str, max_chunk_tokens: int = 600
) -> list[dict]:
    chunks: list[dict] = []
    current_heading = "Preamble"
    current_full_heading = "Preamble"
    current_section = "0"
    current_page = 1
    current_texts: list[str] = []
    chunk_counter = 0

    def flush(
        heading: str,
        full_heading: str,
        section: str,
        page: int,
        texts: list[str],
        counter: int,
    ) -> Optional[dict]:
        if not texts:
            return None
        text = " ".join(texts).strip()
        if len(text) < 40:
            return None
        parent = get_parent_section(section)
        level = get_section_level(section)
        _sec_num, clean_heading = detect_section_number(heading)
        chunk_id = f"{doc_id}_sec{section.replace('.', '_')}_{counter}"
        return {
            "chunk_id": chunk_id,
            "doc_id": doc_id,
            "section": section,
            "parent_section": parent,
            "level": level,
            "heading": clean_heading,
            "full_heading": full_heading,
            "page": page,
            "text": text,
            "token_estimate": len(text) // 4,
            "metadata": {
                "doc_id": doc_id,
                "section": section,
                "parent_section": parent,
                "level": level,
                "heading": clean_heading,
                "page": page,
            },
        }

    for elem in sorted(raw_elements, key=lambda x: x["order"]):
        role = elem["role"]
        content = elem["content"]
        page = elem["page"]

        if role in ("title", "sectionHeading"):
            chunk = flush(
                current_heading,
                current_full_heading,
                current_section,
                current_page,
                current_texts,
                chunk_counter,
            )
            if chunk:
                chunks.append(chunk)
                chunk_counter += 1
            current_texts = []
            current_page = page

            sec_num, clean = detect_section_number(content)
            if sec_num:
                current_section = sec_num
                current_heading = clean
                current_full_heading = content
            else:
                current_heading = content
                current_full_heading = content

        else:
            current_texts.append(content)
            current_text_len = sum(len(t) for t in current_texts) // 4
            if current_text_len > max_chunk_tokens:
                chunk = flush(
                    current_heading,
                    current_full_heading,
                    current_section,
                    current_page,
                    current_texts,
                    chunk_counter,
                )
                if chunk:
                    chunks.append(chunk)
                    chunk_counter += 1
                current_texts = []

    chunk = flush(
        current_heading,
        current_full_heading,
        current_section,
        current_page,
        current_texts,
        chunk_counter,
    )
    if chunk:
        chunks.append(chunk)

    logger.info("Built %s chunks from %s", len(chunks), doc_id)
    return chunks


def build_section_hierarchy(chunks: list[dict]) -> list[dict]:
    hierarchy: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for chunk in chunks:
        section = chunk["section"]
        parent = chunk["parent_section"]
        if parent and (parent, section) not in seen:
            hierarchy.append(
                {
                    "parent_section": parent,
                    "child_section": section,
                    "doc_id": chunk["doc_id"],
                    "parent_heading": "",
                    "child_heading": chunk["heading"],
                }
            )
            seen.add((parent, section))

    heading_map = {c["section"]: c["heading"] for c in chunks}
    for h in hierarchy:
        h["parent_heading"] = heading_map.get(
            h["parent_section"], h["parent_section"]
        )

    return hierarchy
