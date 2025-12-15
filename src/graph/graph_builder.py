# src/graph/graph_builder.py

import logging
import networkx as nx
from typing import List, Dict

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


class GraphBuilder:
    """
    Builds a Knowledge Graph using NetworkX.
    All nodes and edges always have a 'chunk_ids' list.
    """

    def __init__(self):
        self.graph = nx.Graph()

    def _ensure_node(self, node_text: str, provenance=None):
        """
        Ensures a node exists with required fields.
        """
        if not self.graph.has_node(node_text):
            self.graph.add_node(
                node_text,
                label="",
                chunk_ids=[],
                provenance=provenance if provenance else {},
            )

    def build(self, extracted_data: List[Dict]) -> nx.Graph:
        """
        Build a KG from extracted entity & relation data.
        extracted_data format:
        {
            "chunk_id": int,
            "entities": [{ "text": "...", "label": "PERSON" }, ...],
            "relations": [{
                "subject": "...",
                "relation": "...",
                "object": ["...", ...]
            }]
        }
        """

        for record in extracted_data:
            chunk_id = record["chunk_id"]
            provenance = record.get("provenance", {})

            # =========== NODES ===========
            for ent in record.get("entities", []):
                node_text = ent["text"]
                node_label = ent.get("label", "")

                self._ensure_node(node_text, provenance)

                # update label if exists
                if node_label:
                    self.graph.nodes[node_text]["label"] = node_label

                # add chunk id if not already present
                if chunk_id not in self.graph.nodes[node_text]["chunk_ids"]:
                    self.graph.nodes[node_text]["chunk_ids"].append(chunk_id)

            # =========== EDGES ===========
            for rel in record.get("relations", []):
                subject = rel["subject"]
                relation_type = rel.get("relation", "")
                objects = rel.get("object", [])

                # ensure nodes exist
                self._ensure_node(subject, provenance)

                for obj in objects:
                    self._ensure_node(obj, provenance)

                    # Add or update the edge
                    if not self.graph.has_edge(subject, obj):
                        self.graph.add_edge(
                            subject,
                            obj,
                            relation=relation_type,
                            chunk_ids=[chunk_id],
                        )
                    else:
                        # update only chunk_ids
                        if chunk_id not in self.graph.edges[subject, obj]["chunk_ids"]:
                            self.graph.edges[subject, obj]["chunk_ids"].append(chunk_id)

        logger.info(
            f"Graph built with {self.graph.number_of_nodes()} nodes "
            f"and {self.graph.number_of_edges()} edges"
        )
        return self.graph
