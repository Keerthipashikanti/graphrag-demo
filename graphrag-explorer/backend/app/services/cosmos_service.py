import logging
import time

from gremlin_python.driver import client as gremlin_client
from gremlin_python.driver.serializer import GraphSONSerializersV2d0

from app.config import settings

logger = logging.getLogger(__name__)


def _gremlin_count_scalar(result: list | None) -> int:
    """Cosmos Gremlin often returns counts as [{'@type': 'g:Int64', '@value': n}]."""
    if not result:
        return 0
    x = result[0]
    if isinstance(x, dict) and "@value" in x:
        try:
            return int(x["@value"])
        except (TypeError, ValueError):
            return 0
    try:
        return int(x)
    except (TypeError, ValueError):
        logger.warning("Unexpected Gremlin count payload: %s", x)
        return 0


class CosmosService:
    """Cosmos DB Gremlin graph store (sync client)."""

    def __init__(self) -> None:
        self.gremlin = gremlin_client.Client(
            settings.azure_cosmos_gremlin_endpoint,
            "g",
            username=f"/dbs/{settings.azure_cosmos_database}"
            f"/colls/{settings.azure_cosmos_graph}",
            password=settings.azure_cosmos_key,
            message_serializer=GraphSONSerializersV2d0(),
        )
        self.partition_key_property = (
            settings.azure_cosmos_partition_key_property.strip().lstrip("/") or "name"
        )

    def ping(self) -> bool:
        try:
            rs = self.gremlin.submit("g.V().limit(1)")
            rs.all().result()
            return True
        except Exception as e:
            logger.error("Cosmos ping failed: %s", e)
            return False

    def _submit(self, query: str, bindings: dict | None = None) -> list:
        """Submit Gremlin; retry up to 3 times on transient errors."""
        for attempt in range(3):
            try:
                rs = self.gremlin.submit(query, bindings=bindings or {})
                return rs.all().result()
            except Exception as e:
                if attempt < 2:
                    logger.warning("Gremlin retry %s: %s", attempt + 1, e)
                    time.sleep(1)
                else:
                    raise

    def clear_graph(self) -> None:
        logger.warning("Clearing entire graph...")
        self._submit("g.V().drop()")
        logger.info("Graph cleared")

    def upsert_vertex(
        self,
        entity_name: str,
        entity_type: str,
        doc_id: str = "",
        source_docs: list[str] | None = None,
    ) -> bool:
        safe_name = entity_name.replace("'", " ")
        safe_type = entity_type.replace("'", " ")
        safe_doc = doc_id.replace("'", " ")
        docs_str = ",".join(source_docs or ([doc_id] if doc_id else []))
        docs_str = docs_str.replace("'", " ")[:4000]
        pk_prop = self.partition_key_property
        pk_value = safe_name

        create_vertex = f"addV('entity').property('name','{safe_name}')"
        if pk_prop != "name":
            create_vertex += f".property('{pk_prop}','{pk_value}')"

        query = (
            f"g.V().has('entity','name','{safe_name}')"
            f".fold()"
            f".coalesce("
            f"unfold(),"
            f"{create_vertex}"
            f")"
            f".property('entity_type','{safe_type}')"
            f".property('doc_id','{safe_doc}')"
            f".property('source_docs','{docs_str}')"
        )
        try:
            self._submit(query)
            return True
        except Exception as e:
            logger.error("upsert_vertex failed for '%s': %s", entity_name, e)
            return False

    def upsert_edge(
        self,
        source_name: str,
        relation: str,
        target_name: str,
        chunk_id: str,
        section: str,
        doc_id: str,
    ) -> bool:
        safe_src = source_name.replace("'", " ")
        safe_tgt = target_name.replace("'", " ")
        safe_rel = relation.replace("'", " ").replace(" ", "_")[:120]
        safe_chunk = chunk_id.replace("'", " ")
        safe_section = str(section).replace("'", " ")
        safe_doc = doc_id.replace("'", " ")

        query = (
            f"g.V().has('entity','name','{safe_src}')"
            f".outE('{safe_rel}')"
            f".where(inV().has('entity','name','{safe_tgt}'))"
            f".fold()"
            f".coalesce("
            f"unfold(),"
            f"g.V().has('entity','name','{safe_src}')"
            f".addE('{safe_rel}')"
            f".to(g.V().has('entity','name','{safe_tgt}'))"
            f")"
            f".property('chunk_id','{safe_chunk}')"
            f".property('section','{safe_section}')"
            f".property('doc_id','{safe_doc}')"
        )
        try:
            self._submit(query)
            return True
        except Exception as e:
            logger.error(
                "upsert_edge failed: %s -[%s]-> %s: %s",
                source_name,
                relation,
                target_name,
                e,
            )
            return False

    def upsert_community_vertex(
        self, community_id: int, summary: str, nodes: list[str]
    ) -> bool:
        safe_summary = summary.replace("'", " ")[:500]
        nodes_str = ",".join(nodes).replace("'", " ")[:500]
        cid_str = str(community_id)
        pk_prop = self.partition_key_property
        name_value = f"Community-{cid_str}"

        create_vertex = (
            f"addV('community').property('community_id','{cid_str}')"
            f".property('name','{name_value}')"
        )
        if pk_prop != "name":
            create_vertex += f".property('{pk_prop}','{name_value}')"

        query = (
            f"g.V().has('community','community_id','{cid_str}')"
            f".fold()"
            f".coalesce("
            f"unfold(),"
            f"{create_vertex}"
            f")"
            f".property('summary','{safe_summary}')"
            f".property('node_count','{len(nodes)}')"
            f".property('nodes_str','{nodes_str}')"
        )
        try:
            self._submit(query)
            return True
        except Exception as e:
            logger.error("upsert_community_vertex failed: %s", e)
            return False

    def get_all_vertices(self) -> list[dict]:
        try:
            results = self._submit(
                "g.V().hasLabel('entity').valueMap('name','entity_type','doc_id')"
            )
            vertices: list[dict] = []
            for r in results:
                vertices.append(
                    {
                        "name": (r.get("name") or [""])[0],
                        "entity_type": (r.get("entity_type") or [""])[0],
                        "doc_id": (r.get("doc_id") or [""])[0],
                    }
                )
            return vertices
        except Exception as e:
            logger.error("get_all_vertices failed: %s", e)
            return []

    def get_all_edges(self) -> list[dict]:
        try:
            results = self._submit(
                "g.E().project('src','rel','tgt','chunk_id','section','doc_id')"
                ".by(outV().values('name'))"
                ".by(label())"
                ".by(inV().values('name'))"
                ".by(coalesce(values('chunk_id'),constant('')))"
                ".by(coalesce(values('section'),constant('')))"
                ".by(coalesce(values('doc_id'),constant('')))"
            )
            return results
        except Exception as e:
            logger.error("get_all_edges failed: %s", e)
            return []

    def traverse_from_entity(self, entity_name: str, hops: int = 2) -> dict:
        safe_name = entity_name.replace("'", " ")
        query = (
            f"g.V().has('entity','name','{safe_name}')"
            f".repeat(bothE().otherV().simplePath())"
            f".times({hops})"
            f".path()"
            f".by(valueMap('name','entity_type'))"
            f".by(project('rel','chunk_id','section','doc_id')"
            f".by(label())"
            f".by(coalesce(values('chunk_id'),constant('')))"
            f".by(coalesce(values('section'),constant('')))"
            f".by(coalesce(values('doc_id'),constant(''))))"
        )
        try:
            paths = self._submit(query)
            vertices: dict[str, dict] = {}
            edges: list[dict] = []

            for path in paths:
                # Cosmos can return Gremlin path as either:
                # - {'labels': [...], 'objects': [...]}
                # - direct list-like sequence of step objects
                if isinstance(path, dict) and "objects" in path:
                    steps = path.get("objects") or []
                elif isinstance(path, (list, tuple)):
                    steps = list(path)
                else:
                    steps = []
                for obj in steps:
                    if not isinstance(obj, dict):
                        continue
                    if "rel" in obj:
                        edges.append(obj)
                        continue
                    if "name" in obj:
                        raw = obj["name"]
                        name = raw[0] if isinstance(raw, list) else raw
                        et_raw = obj.get("entity_type", ["unknown"])
                        etype = et_raw[0] if isinstance(et_raw, list) else et_raw
                        if name:
                            vertices[str(name)] = {
                                "name": str(name),
                                "entity_type": str(etype),
                            }

            return {"vertices": list(vertices.values()), "edges": edges}
        except Exception as e:
            logger.error("traverse_from_entity failed for '%s': %s", entity_name, e)
            return {"vertices": [], "edges": []}

    def get_communities(self) -> list[dict]:
        try:
            results = self._submit(
                "g.V().hasLabel('community')"
                ".valueMap('community_id','summary','node_count','nodes_str')"
            )
            communities: list[dict] = []
            for r in results:
                nodes_str = (r.get("nodes_str") or [""])[0]
                communities.append(
                    {
                        "community_id": (r.get("community_id") or ["0"])[0],
                        "summary": (r.get("summary") or [""])[0],
                        "node_count": (r.get("node_count") or ["0"])[0],
                        "nodes": nodes_str.split(",") if nodes_str else [],
                    }
                )
            return communities
        except Exception as e:
            logger.error("get_communities failed: %s", e)
            return []

    def get_graph_stats(self) -> dict:
        try:
            entity_v = _gremlin_count_scalar(
                self._submit("g.V().hasLabel('entity').count()")
            )
            total_v = _gremlin_count_scalar(self._submit("g.V().count()"))
            e_count = _gremlin_count_scalar(self._submit("g.E().count()"))
            c_count = _gremlin_count_scalar(
                self._submit("g.V().hasLabel('community').count()")
            )
            return {
                "vertex_count": entity_v,
                "total_vertex_count": total_v,
                "edge_count": e_count,
                "community_count": c_count,
            }
        except Exception as e:
            logger.error("get_graph_stats failed: %s", e, exc_info=True)
            return {
                "vertex_count": 0,
                "total_vertex_count": 0,
                "edge_count": 0,
                "community_count": 0,
                "error": str(e),
            }
