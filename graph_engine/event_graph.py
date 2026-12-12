
import re
import networkx as nx


def extract_events(feature_string):
    """Extract event IDs from an HDFS event sequence."""
    return re.findall(r"E\d+", str(feature_string))


def build_event_graph(feature_string):
    """Build a directed graph from consecutive events."""

    events = extract_events(feature_string)

    graph = nx.DiGraph()

    for event in events:
        graph.add_node(event)

    for source, target in zip(events, events[1:]):
        if graph.has_edge(source, target):
            graph[source][target]["weight"] += 1
        else:
            graph.add_edge(source, target, weight=1)

    return graph


def get_event_transitions(feature_string):
    """Return consecutive event transitions."""

    events = extract_events(feature_string)

    return list(zip(events, events[1:]))
