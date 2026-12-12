
import pandas as pd

from graph_engine.event_graph import (
    build_event_graph,
    get_event_transitions
)

from graph_engine.root_cause import analyze_root_causes


# Test 1: Event graph
sample_events = "E1 E2 E3 E2 E4"

graph = build_event_graph(sample_events)

print("TEST 1: Event Graph")
print("Nodes:", list(graph.nodes()))
print("Edges:", list(graph.edges(data=True)))


# Test 2: Event transitions
transitions = get_event_transitions(sample_events)

print("\nTEST 2: Event Transitions")
print(transitions)


# Test 3: Root cause analysis
sample_data = pd.DataFrame({
    "BlockId": ["B1", "B2", "B3", "B4", "B5", "B6"],
    "Label": ["Fail", "Fail", "Fail", "Success", "Success", "Success"],
    "Features": [
        "E1 E2 E3",
        "E1 E2 E4",
        "E1 E2 E5",
        "E1 E3 E4",
        "E3 E4 E5",
        "E4 E5 E6"
    ]
})

results = analyze_root_causes(sample_data)

print("\nTEST 3: Root Cause Analysis")
print(results.head(10))

print("\nAll graph tests completed!")

