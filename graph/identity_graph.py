from itertools import combinations
from typing import List

import networkx as nx
import pandas as pd

from data_generation.identity_pool import IDENTITY_SIGNALS


def build_identity_graph(accounts_df: pd.DataFrame) -> nx.Graph:
    graph = nx.Graph()
    graph.add_nodes_from(accounts_df["account_id"].values)

    for signal in IDENTITY_SIGNALS:
        present = accounts_df[accounts_df[signal].notna() & (accounts_df[signal] != "")]
        for _, account_ids in present.groupby(signal, sort=False)["account_id"]:
            for a, b in combinations(account_ids, 2):
                if graph.has_edge(a, b):
                    graph[a][b]["signal_types"].add(signal)
                else:
                    graph.add_edge(a, b, signal_types={signal})

    return graph


def extract_connected_components(graph: nx.Graph) -> List[List[str]]:
    return [sorted(comp) for comp in nx.connected_components(graph) if len(comp) >= 2]
