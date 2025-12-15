import logging
import networkx as nx
import igraph as ig
import leidenalg

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


class CommunityDetector:
    """
    Applies Leiden community detection on a NetworkX graph.
    """

    @staticmethod
    def nx_to_igraph(nx_graph: nx.Graph) -> ig.Graph:
        mapping = {node: idx for idx, node in enumerate(nx_graph.nodes())}
        ig_graph = ig.Graph(len(mapping))
        ig_graph.add_edges([(mapping[u], mapping[v]) for u, v in nx_graph.edges()])
        ig_graph.vs["name"] = list(mapping.keys())
        return ig_graph

    def detect(self, nx_graph: nx.Graph):
        ig_graph = self.nx_to_igraph(nx_graph)
        partition = leidenalg.find_partition(ig_graph, leidenalg.ModularityVertexPartition)

        communities = {}
        for node_idx, comm_id in enumerate(partition.membership):
            communities.setdefault(comm_id, []).append(ig_graph.vs[node_idx]["name"])

        logger.info(f"Detected {len(communities)} communities")
        return communities
