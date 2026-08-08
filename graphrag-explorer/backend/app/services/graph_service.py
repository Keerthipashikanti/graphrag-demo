from __future__ import annotations

import logging
import time
from collections import defaultdict
from difflib import get_close_matches

import networkx as nx

from app.services.cosmos_service import CosmosService
from app.services.openai_service import OpenAIService

logger = logging.getLogger(__name__)

ENTITY_ALIASES: dict[str, str] = {
    # System acronyms
    "ams": "Atmosphere Management System",
    "wrds": "Water Recovery And Distribution System",
    "tcs": "Thermal Control System",
    "wps": "Waste Processing System",
    "nfpp": "Nuclear Fission Power Plant",
    "pva": "Photovoltaic Array",
    "bss": "Battery Storage System",
    "pdb": "Power Distribution Bus",
    "cdra": "Carbon Dioxide Removal Assembly",
    "spe": "Solid Polymer Electrolysis",
    "mca": "Mars Colony Alpha",
    "mcmf": "Mars Colony Medical Facility",
    "cms": "Colony Management System",
    "nez": "Nuclear Exclusion Zone",
    "ups": "Independent Ups Battery",
    # Full name variants -> canonical
    "carbon dioxide removal assembly": "Carbon Dioxide Removal Assembly",
    "co2 removal assembly": "Carbon Dioxide Removal Assembly",
    "co2 scrubber": "Carbon Dioxide Removal Assembly",
    "cdra failure": "Carbon Dioxide Removal Assembly",
    "co2 scrubbing": "Carbon Dioxide Removal Assembly",
    "nuclear fission power plant": "Nuclear Fission Power Plant",
    "fission reactor": "Nuclear Fission Power Plant",
    "reactor": "Nuclear Fission Power Plant",
    "nfpp shutdown": "Nuclear Fission Power Plant",
    "nfpp restart": "Nuclear Fission Power Plant",
    "atmosphere management system": "Atmosphere Management System",
    "atmospheric management": "Atmosphere Management System",
    "water recovery and distribution": "Water Recovery And Distribution System",
    "water recovery": "Water Recovery And Distribution System",
    "water system": "Water Recovery And Distribution System",
    "electrolysis": "Solid Polymer Electrolysis",
    "spe units": "Solid Polymer Electrolysis",
    "battery storage": "Battery Storage System",
    "battery": "Battery Storage System",
    "bss capacity": "Battery Storage System",
    "bridge power": "Battery Storage System",
    "photovoltaic": "Photovoltaic Array",
    "solar panels": "Photovoltaic Array",
    "solar array": "Photovoltaic Array",
    # People and roles
    "physician": "Colony Physician",
    "colony physician": "Colony Physician",
    "medical officer": "Colony Physician",
    "doctor": "Colony Physician",
    "chief engineer": "Chief Engineer",
    "engineer": "Chief Engineer",
    "lst": "Life Support Technician",
    # Operational concepts
    "dust storm": "Dust Storm Mode",
    "dust storm mode": "Dust Storm Mode",
    "martian dust storm": "Dust Storm Mode",
    "tier 1": "Tier 1 Load",
    "tier 1 load": "Tier 1 Load",
    "tier 1 power": "Tier 1 Load",
    "never shed": "Tier 1 Load",
    "load shedding": "Priority Load Shedding",
    "power failure": "Power Failure",
    "power loss": "Power Failure",
    # Failure modes
    "leakage failure": "Leakage Failure",
    "pressure breach": "Habitat Pressure Breach",
    "decompression": "Rapid Decompression",
    "hypoxia": "Hypoxia Protocol",
    "co2 buildup": "Co2 Buildup",
    "co2 accumulation": "Co2 Buildup",
    # Locations
    "habitat module": "Habitat Module",
    "central hub": "Central Hub",
    "medical bay": "Mars Colony Medical Facility",
    "medical facility": "Mars Colony Medical Facility",
    "nuclear exclusion zone": "Nuclear Exclusion Zone",
    "exclusion zone": "Nuclear Exclusion Zone",
    # Standards and docs
    "ares-lss-001": "ARES-LSS-001",
    "ares-pwr-002": "ARES-PWR-002",
    "ares-med-003": "ARES-MED-003",
    "life support manual": "ARES-LSS-001",
    "power manual": "ARES-PWR-002",
    "medical manual": "ARES-MED-003",
    # Measurements referenced in questions
    "200 liters": "Electrolysis Buffer Requirement",
    "200 liter": "Electrolysis Buffer Requirement",
    "960 kwh": "Battery Storage System",
    "83 kw": "Life Support Power Load",
    "22 kw": "Medical Facility Power Load",
    "42 kw": "Atmosphere Management System",
}


def normalize_entity(name: str) -> str:
    key = name.lower().strip()
    if key in ENTITY_ALIASES:
        return ENTITY_ALIASES[key]
    return name.strip().title()


class GraphService:
    def __init__(self) -> None:
        self.cosmos = CosmosService()
        self.openai = OpenAIService()
        self._nx_graph: nx.MultiDiGraph | None = None

    def build_graph_from_chunks(
        self,
        all_chunks: list[dict],
        all_triples: list[dict],
        all_hierarchy: list[dict],
        clear_existing: bool = False,
    ) -> dict:
        if clear_existing:
            logger.info("Clearing existing graph...")
            self.cosmos.clear_graph()

        vertices_added = 0
        edges_added = 0
        skipped = 0

        logger.info("Adding %s section hierarchy edges...", len(all_hierarchy))
        for h in all_hierarchy:
            parent = f"Section {h['parent_section']}"
            child = f"Section {h['child_section']}"
            self.cosmos.upsert_vertex(parent, "section", h["doc_id"])
            self.cosmos.upsert_vertex(child, "section", h["doc_id"])
            ok = self.cosmos.upsert_edge(
                parent,
                "has_subsection",
                child,
                chunk_id=str(h.get("child_section", "")),
                section=str(h["child_section"]),
                doc_id=h["doc_id"],
            )
            if ok:
                edges_added += 1
            time.sleep(0.05)

        logger.info("Adding %s entity triples...", len(all_triples))
        for i, t in enumerate(all_triples):
            src = normalize_entity(t.get("source", ""))
            tgt = normalize_entity(t.get("target", ""))
            if not src or not tgt:
                skipped += 1
                continue

            self.cosmos.upsert_vertex(
                src, str(t.get("source_type", "unknown")), t.get("doc_id", "")
            )
            time.sleep(0.05)
            self.cosmos.upsert_vertex(
                tgt, str(t.get("target_type", "unknown")), t.get("doc_id", "")
            )
            time.sleep(0.05)
            vertices_added += 2

            ok = self.cosmos.upsert_edge(
                src,
                str(t.get("relation", "related_to")),
                tgt,
                chunk_id=str(t.get("chunk_id", "")),
                section=str(t.get("section", "")),
                doc_id=str(t.get("doc_id", "")),
            )
            if ok:
                edges_added += 1
            else:
                skipped += 1
            time.sleep(0.1)

            if i % 50 == 0:
                logger.info("  Triples processed: %s/%s", i, len(all_triples))

        logger.info("Running community detection...")
        communities = self._detect_and_store_communities(all_triples, all_hierarchy)

        return {
            "vertices_added": vertices_added,
            "edges_added": edges_added,
            "communities": len(communities),
            "skipped": skipped,
        }

    def _build_nx_graph(
        self, all_triples: list[dict], all_hierarchy: list[dict]
    ) -> nx.MultiDiGraph:
        G = nx.MultiDiGraph()

        for h in all_hierarchy:
            parent = f"Section {h['parent_section']}"
            child = f"Section {h['child_section']}"
            G.add_node(parent, entity_type="section", doc_id=h["doc_id"])
            G.add_node(child, entity_type="section", doc_id=h["doc_id"])
            G.add_edge(
                parent,
                child,
                relation="has_subsection",
                doc_id=h["doc_id"],
            )

        for t in all_triples:
            src = normalize_entity(t.get("source", ""))
            tgt = normalize_entity(t.get("target", ""))
            if not src or not tgt:
                continue
            G.add_node(src, entity_type=t.get("source_type", "unknown"))
            G.add_node(tgt, entity_type=t.get("target_type", "unknown"))
            G.add_edge(
                src,
                tgt,
                relation=t.get("relation", "related_to"),
                chunk_id=t.get("chunk_id", ""),
                section=t.get("section", ""),
                doc_id=t.get("doc_id", ""),
            )

        self._nx_graph = G
        logger.info(
            "NetworkX graph: %s nodes, %s edges",
            G.number_of_nodes(),
            G.number_of_edges(),
        )
        return G

    def _detect_and_store_communities(
        self, all_triples: list[dict], all_hierarchy: list[dict]
    ) -> list[dict]:
        try:
            import community.community_louvain as community_louvain
        except ImportError:
            try:
                from community import community_louvain  # type: ignore
            except ImportError:
                logger.warning("python-louvain not installed — skipping community detection")
                return []

        G = self._build_nx_graph(all_triples, all_hierarchy)
        G_und = G.to_undirected()

        partition = community_louvain.best_partition(G_und)
        groups: dict[int, list[str]] = defaultdict(list)
        for node, cid in partition.items():
            groups[cid].append(node)

        communities: list[dict] = []
        for cid, nodes in groups.items():
            if len(nodes) < 4:
                continue

            edge_strings = [
                f"{u} --[{d.get('relation', '')}]--> {v}"
                for u, v, d in G.edges(data=True)
                if u in nodes and v in nodes][:20]

            summary = self.openai.summarize_community(
                nodes, edge_strings, int(cid)
            )
            self.cosmos.upsert_community_vertex(int(cid), summary, nodes)

            communities.append(
                {
                    "community_id": cid,
                    "nodes": nodes,
                    "summary": summary,
                    "size": len(nodes),
                }
            )

        logger.info("Stored %s communities in Cosmos", len(communities))
        return communities

    def find_seed_nodes(self, query: str, all_node_names: list[str]) -> list[str]:
        """
        Four-layer entity linking with improved noise filtering.
        Returns up to 6 meaningful seed nodes.
        """
        found = set()
        query_lower = query.lower().strip()
        query_words = [w for w in query_lower.split() if len(w) > 2]

        # Layer 1: Multi-word alias lookup (highest precision)
        for alias_key in sorted(ENTITY_ALIASES.keys(), key=len, reverse=True):
            if alias_key in query_lower:
                canonical = ENTITY_ALIASES[alias_key]
                if canonical in all_node_names:
                    found.add(canonical)
                else:
                    for node in all_node_names:
                        if canonical.lower() == node.lower():
                            found.add(node)
                            break

        # Layer 2: Exact substring match on node names
        for node in all_node_names:
            node_lower = node.lower()
            noise_nodes = {
                "ph",
                "crew",
                "normal",
                "system",
                "water",
                "power",
                "all crew",
                "the crew",
                "colony",
                "mars",
                "habitat",
            }
            if node_lower in noise_nodes:
                continue
            if node_lower in query_lower and len(node_lower) > 4:
                found.add(node)
                continue
            node_words = node_lower.split()
            if len(node_words) >= 2 and all(w in query_lower for w in node_words):
                found.add(node)

        if len(found) >= 2:
            return list(found)[:6]

        # Layer 3: Single word fuzzy match (lower precision)
        node_names_lower = [n.lower() for n in all_node_names]
        for word in query_words:
            if len(word) <= 4:
                continue
            stop_words = {
                "what",
                "when",
                "where",
                "which",
                "this",
                "that",
                "with",
                "from",
                "have",
                "does",
                "their",
                "there",
                "these",
                "those",
                "will",
                "would",
                "could",
                "should",
                "during",
                "after",
                "before",
                "between",
                "about",
            }
            if word in stop_words:
                continue
            matches = get_close_matches(word, node_names_lower, n=2, cutoff=0.82)
            for m in matches:
                original = next((n for n in all_node_names if n.lower() == m), None)
                if original:
                    found.add(original)

        return list(found)[:6]

    def debug_entity_linking(self, query: str) -> dict:
        """
        Returns detailed entity linking debug info for a query.
        Used by the debug endpoint to show what seed nodes would be found.
        """
        all_vertices = self.cosmos.get_all_vertices()
        all_node_names = [v["name"] for v in all_vertices]

        seeds = self.find_seed_nodes(query, all_node_names)

        query_lower = query.lower()
        matched_aliases = {k: v for k, v in ENTITY_ALIASES.items() if k in query_lower}

        return {
            "query": query,
            "total_graph_nodes": len(all_node_names),
            "matched_aliases": matched_aliases,
            "seed_nodes": seeds,
            "sample_nodes": all_node_names[:20],
        }

    def graph_query(
        self,
        query: str,
        chunks_by_id: dict,
        top_k: int = 5,
        hops: int = 2,
    ) -> dict:
        logger.info("Graph query: '%s'", query)

        all_vertices = self.cosmos.get_all_vertices()
        all_node_names = [v["name"] for v in all_vertices]

        if not all_node_names:
            return {
                "mode": "graph",
                "answer": "Graph is empty. Run ingestion with graph construction first.",
                "seed_nodes": [],
                "chunks_used": [],
                "triples_found": 0,
                "communities_matched": 0,
                "debug": {"all_vertices_in_graph": 0},
            }

        seeds = self.find_seed_nodes(query, all_node_names)
        logger.info("Seed nodes found: %s", seeds)

        if not seeds:
            return {
                "mode": "graph",
                "answer": (
                    "No matching entities found in the knowledge graph for this query. "
                    "The graph may not contain entities mentioned in your question, "
                    "or try rephrasing using more specific technical terms."
                ),
                "seed_nodes": [],
                "chunks_used": [],
                "triples_found": 0,
                "communities_matched": 0,
                "debug": {
                    "all_vertices_in_graph": len(all_node_names),
                    "seeds_found": [],
                },
            }

        subgraph_entities: set[str] = set()
        for seed in seeds:
            result = self.cosmos.traverse_from_entity(seed, hops=hops)
            for v in result.get("vertices", []):
                subgraph_entities.add(v["name"])

        all_edges = self.cosmos.get_all_edges()
        seed_set = set(seeds) | subgraph_entities
        clean_triples: list[str] = []
        visited_chunk_ids: set[str] = set()

        for e in all_edges:
            if e.get("src") in seed_set or e.get("tgt") in seed_set:
                clean_triples.append(
                    f"{e.get('src')} --[{e.get('rel')}]--> {e.get('tgt')}"
                    f"  [sec {e.get('section')}, {e.get('doc_id')}]"
                )
                cid = e.get("chunk_id")
                if cid:
                    visited_chunk_ids.add(str(cid))

        communities = self.cosmos.get_communities()
        matched_communities: list[str] = []
        for comm in communities:
            comm_nodes = set(comm.get("nodes") or [])
            overlap = comm_nodes & subgraph_entities
            if overlap:
                matched_communities.append(str(comm.get("summary", "")))
        matched_communities = matched_communities[:3]

        chunks_used: list[dict] = []
        chunk_context_parts: list[str] = []
        for cid in list(visited_chunk_ids)[: max(top_k, 1)]:
            chunk = chunks_by_id.get(cid)
            if chunk:
                chunks_used.append(
                    {
                        "chunk_id": cid,
                        "doc_id": chunk.get("doc_id", ""),
                        "section": chunk.get("section", ""),
                        "heading": chunk.get("heading", ""),
                    }
                )
                chunk_context_parts.append(
                    f"[{chunk.get('doc_id')} | Section {chunk.get('section')} "
                    f"| {chunk.get('heading')}]\n{chunk.get('text', '')}\n---"
                )

        # Step 6: Build context — ORDER MATTERS
        # Primary sources first, graph relations second, community last
        context_parts: list[str] = []

        # PRIMARY: chunk text (most authoritative)
        if chunk_context_parts:
            context_parts.append(
                "=== PRIMARY SOURCE SECTIONS ===\n"
                "(Use these for specific facts, numbers, and procedures)\n\n"
                + "\n\n".join(chunk_context_parts)
            )

        # SECONDARY: graph relationship triples
        if clean_triples:
            context_parts.append(
                "=== KNOWLEDGE GRAPH RELATIONSHIPS ===\n"
                "(Shows how entities connect across documents)\n\n"
                + "\n".join(clean_triples[:50])
            )

        # TERTIARY: community summaries (background context only)
        if matched_communities:
            context_parts.append(
                "=== BACKGROUND THEMATIC CONTEXT ===\n"
                "(High-level cluster summaries — "
                "DO NOT use numbers from here if Primary Sources "
                "contain specific figures)\n\n"
                + "\n".join(matched_communities)
            )

        context = "\n\n".join(context_parts)

        if not context.strip():
            context = "Graph traversal returned no usable context."

        answer = self.openai.generate_answer(context, query, "Graph RAG")

        return {
            "mode": "graph",
            "answer": answer,
            "seed_nodes": seeds,
            "chunks_used": chunks_used[:top_k],
            "triples_found": len(clean_triples),
            "communities_matched": len(matched_communities),
            "debug": {
                "all_vertices_in_graph": len(all_node_names),
                "seeds_found": seeds,
                "entities_in_subgraph": len(subgraph_entities),
                "hops": hops,
            },
        }
