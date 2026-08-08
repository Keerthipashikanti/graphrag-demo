import json
import logging
import time

from openai import AzureOpenAI

from app.config import settings

logger = logging.getLogger(__name__)


class OpenAIService:
    def __init__(self) -> None:
        self.client = AzureOpenAI(
            azure_endpoint=settings.azure_openai_endpoint,
            api_key=settings.azure_openai_key,
            api_version=settings.azure_openai_api_version,
        )
        self.chat_deployment = settings.azure_openai_chat_deployment
        self.embed_deployment = settings.azure_openai_embed_deployment

    def ping(self) -> bool:
        try:
            self.client.chat.completions.create(
                model=self.chat_deployment,
                messages=[{"role": "user", "content": "ping"}],
                max_tokens=5,
            )
            return True
        except Exception as e:
            logger.error("OpenAI ping failed: %s", e)
            return False

    def embed_text(self, text: str) -> list[float]:
        """
        Embed a single text string using Azure OpenAI.
        - Truncate input to 8000 characters to stay within token limits
        - Retry up to 3 times with exponential backoff on rate limit errors
        - Return the embedding as a list of floats
        - Log a warning if text was truncated
        """
        if len(text) > 8000:
            logger.warning(
                "Text truncated from %s to 8000 chars for embedding", len(text)
            )
            text = text[:8000]

        for attempt in range(3):
            try:
                resp = self.client.embeddings.create(
                    model=self.embed_deployment,
                    input=text,
                )
                return list(resp.data[0].embedding)
            except Exception as e:
                if "rate" in str(e).lower() and attempt < 2:
                    wait = 2**attempt * 3
                    logger.warning(
                        "Rate limited, waiting %ss (attempt %s)", wait, attempt + 1
                    )
                    time.sleep(wait)
                else:
                    raise
        raise RuntimeError("embed_text failed after 3 attempts")

    def embed_batch(
        self,
        texts: list[str],
        batch_size: int = 16,
        delay: float = 0.5,
    ) -> list[list[float]]:
        """
        Embed a list of texts in batches.
        - Process in batches of batch_size to avoid API limits
        - Sleep delay seconds between batches
        - Return list of embeddings in same order as input texts
        - Log progress: "Embedding batch X/Y..."
        """
        if not texts:
            return []

        all_embeddings: list[list[float]] = []
        total_batches = (len(texts) + batch_size - 1) // batch_size

        for i in range(0, len(texts), batch_size):
            batch_num = i // batch_size + 1
            batch = texts[i : i + batch_size]
            logger.info(
                "Embedding batch %s/%s (%s texts)",
                batch_num,
                total_batches,
                len(batch),
            )

            truncated: list[str] = []
            for t in batch:
                if len(t) > 8000:
                    truncated.append(t[:8000])
                else:
                    truncated.append(t if t.strip() else " ")

            resp = self.client.embeddings.create(
                model=self.embed_deployment,
                input=truncated,
            )
            by_idx = sorted(resp.data, key=lambda d: d.index)
            all_embeddings.extend(list(d.embedding) for d in by_idx)

            if i + batch_size < len(texts):
                time.sleep(delay)

        return all_embeddings

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Backward-compatible alias for embed_batch with larger default batch size."""
        return self.embed_batch(texts, batch_size=48, delay=0.0)

    def generate_answer(
        self,
        context: str,
        query: str,
        mode_label: str = "AI Search",
    ) -> str:
        """
        Generate a grounded answer from context chunks.

        temperature=0, max_tokens=800
        Return the answer string only.
        """
        system = f"""You are an expert assistant analyzing technical documents from the Mars Colony Alpha manual series (ARES-LSS-001, ARES-PWR-002, ARES-MED-003).

Answer the question using ONLY the context provided below.

STRICT RULES:
1. Always cite document ID and section number for every specific fact,
   e.g. "(ARES-LSS-001, Section 2.3)".

2. PRIMARY SOURCE SECTIONS are the most authoritative. When they contain
   specific numbers, measurements, or procedures — use those figures.
   Do not override them with numbers from Background Thematic Context.

3. If the context contains all numbers needed to calculate a derived value,
   PERFORM THE CALCULATION and state the result clearly.
   Example: if context shows capacity=960 kWh and load=105 kW,
   calculate and state: 960 ÷ 105 = 9.1 hours.
   Do NOT say "the exact duration cannot be determined" when arithmetic
   can derive it from figures present in the context.

4. If two sources give conflicting numbers for what appears to be the
   same quantity, cite both and explain the difference
   (e.g. one may be for a subsystem, the other for total load).

5. If the context genuinely does not contain enough information,
   say so explicitly — do not hallucinate facts not present.

6. When the answer requires information from multiple documents,
   synthesize them into a single coherent response with citations
   from each contributing document.

Retrieval mode: {mode_label}"""

        resp = self.client.chat.completions.create(
            model=self.chat_deployment,
            messages=[
                {"role": "system", "content": system},
                {
                    "role": "user",
                    "content": f"Context:\n{context}\n\nQuestion: {query}",
                },
            ],
            temperature=0,
            max_tokens=800,
        )
        content = resp.choices[0].message.content
        return content if content else ""

    def extract_entities(self, chunk: dict) -> list[dict]:
        """Extract entity triples from a chunk via structured JSON from the chat model."""
        system_prompt = """You are a technical knowledge graph builder.
Extract entities and relationships from the provided document section.
Return ONLY valid JSON — no explanation, no markdown, no preamble."""

        text = (chunk.get("text") or "")[:3000]
        user_prompt = f"""Document: {chunk.get('doc_id', '')}
Section: {chunk.get('section', '')}
Heading: {chunk.get('heading', '')}

Text:
{text}

Extract all technical entities and relationships explicitly stated or clearly implied in this text.

Return JSON with this exact structure:
{{
  "triples": [
    {{
      "source": "entity name in Title Case",
      "source_type": "one of: system|subsystem|component|protocol|specification|failure_mode|person_role|standard|measurement|facility|process",
      "relation": "short verb phrase underscored e.g. requires_power_from|contains|causes|governed_by|interfaces_with|defined_in|cross_references|requires|provides|monitors|manages|leads_to|seals_against|manufactured_from|requires_spec",
      "target": "entity name in Title Case",
      "target_type": "same categories as source_type"
    }}
  ]
}}

Rules:
- Normalize entity names to Title Case consistently
- Only extract relationships present in the text
- Maximum 15 triples per chunk
- Skip trivial relationships like "Document mentions Entity"
"""

        try:
            resp = self.client.chat.completions.create(
                model=self.chat_deployment,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0,
                max_tokens=1000,
                response_format={"type": "json_object"},
            )
            raw = resp.choices[0].message.content or "{}"
            data = json.loads(raw)
            triples = data.get("triples", [])

            result: list[dict] = []
            for t in triples:
                if not isinstance(t, dict):
                    continue
                src = str(t.get("source", "")).strip()
                tgt = str(t.get("target", "")).strip()
                if not src or not tgt or src == tgt:
                    continue
                result.append(
                    {
                        **t,
                        "chunk_id": chunk.get("chunk_id", ""),
                        "section": chunk.get("section", ""),
                        "doc_id": chunk.get("doc_id", ""),
                    }
                )

            return result

        except Exception as e:
            logger.error(
                "extract_entities failed for %s: %s",
                chunk.get("chunk_id"),
                e,
            )
            return []

    def summarize_community(
        self, nodes: list[str], edges: list[str], community_id: int
    ) -> str:
        """Summarize a detected community for graph RAG context."""
        system_prompt = """You are summarizing a cluster of related technical entities
from a knowledge graph built from technical documents.
Be concise and precise. Return plain text only — no bullets, no headers, no markdown."""

        user_prompt = f"""The following entities and relationships form one cluster
in a technical document knowledge graph.
Write a 2-3 sentence summary of what this cluster covers,
what domain it belongs to, and why these entities are connected.

Entities ({len(nodes)} total):
{', '.join(nodes[:25])}

Key relationships:
{chr(10).join(edges[:20])}"""

        try:
            resp = self.client.chat.completions.create(
                model=self.chat_deployment,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0,
                max_tokens=200,
            )
            content = resp.choices[0].message.content
            return (content or "").strip()
        except Exception as e:
            logger.error("summarize_community failed: %s", e)
            return f"Cluster {community_id}: {', '.join(nodes[:5])}"
