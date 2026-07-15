import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from memory.graph import MemoryGraph, Cue, Fact
from agent.state import ReconstructionState
from agent.tools import search_cues, expand_cue_to_tags, fetch_content_by_tag

def test_tool_execution():
    print("Setting up mock graph and state...")
    graph = MemoryGraph()
    state = ReconstructionState(original_query="What laptop do I like?")
    
    # 1. Populate the mock graph
    cue = Cue(id="c_99", text="I love my new Macbook", turn_id=1)
    fact = Fact(id="f_99", text="User prefers Apple products")
    graph.add_cue(cue)
    graph.add_content(fact)
    graph.link_cue_to_tag("c_99", "apple_ecosystem")
    graph.link_tag_to_content("apple_ecosystem", "f_99")
    
    print("\n--- Testing Tools ---")
    
    # 2. Test search_cues
    res1 = search_cues(query="macbook", graph=graph, state=state)
    print(f"Tool 1 Result: {res1}")
    print(f"Active Cues: {list(state.active_set.cues.keys())}")
    
    # 3. Test expand_cue_to_tags
    res2 = expand_cue_to_tags(cue_id="c_99", graph=graph, state=state)
    print(f"\nTool 2 Result: {res2}")
    print(f"Active Tags: {state.active_set.tags}")
    
    # 4. Test fetch_content_by_tag
    res3 = fetch_content_by_tag(tag="apple_ecosystem", graph=graph, state=state)
    print(f"\nTool 3 Result: {res3}")
    active_content = state.active_set.content
    print(f"Active Content IDs: {list(active_content.keys())}")
    if "f_99" in active_content:
        print(f"✅ SUCCESS: Data successfully moved from Graph to Active Set!")

if __name__ == "__main__":
    test_tool_execution()