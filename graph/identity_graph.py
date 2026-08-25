import networkx as nx
import pandas as pd
from typing import List, Dict

from data_generation.identity_pool import IDENTITY_SIGNALS


def build_identity_graph(accounts_df: pd.DataFrame) -> nx.Graph:
    graph = nx.Graph()
    graph.add_nodes_from(accounts_df["account_id"].values)

    for signal in IDENTITY_SIGNALS:
        value_to_accounts: Dict[str, List[str]] = {}
        for _, row in accounts_df.iterrows():
            val = row[signal]
            if pd.isna(val) or val == "":
                continue
            value_to_accounts.setdefault(val, []).append(row["account_id"])

        for val, accts in value_to_accounts.items():
            if len(accts) < 2:
                continue
            for i in range(len(accts)):
                for j in range(i + 1, len(accts)):
                    a, b = accts[i], accts[j]
                    if graph.has_edge(a, b):
                        graph[a][b]["signal_types"].add(signal)
                    else:
                        graph.add_edge(a, b, signal_types={signal})

    return graph


def extract_connected_components(graph: nx.Graph) -> List[List[str]]:
    return [list(comp) for comp in nx.connected_components(graph) if len(comp) >= 2]
