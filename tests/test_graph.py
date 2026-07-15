import sys
import os

# Ensure python finds our modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from memory.graph import Cue, Fact, MemoryGraph

def test_graph_logic():
    print("Initializing MemoryGraph...")
    graph = MemoryGraph()
    
    # 1. Create nodes
    cue1 = Cue(id="c_1", text="User mentioned a Macbook", turn_id=1)
    fact1 = Fact(id="f_1", text="User prefers Apple ecosystem")
    
    # 2. Add to graph
    graph.add_cue(cue1)
    graph.add_content(fact1)
    
    # 3. Create the bridges (C -> G -> V)
    graph.link_cue_to_tag(cue_id="c_1", tag="device_preference")
    graph.link_tag_to_content(tag="device_preference", content_id="f_1")
    
    # 4. Test Traversal: Can we go from Cue -> Tag -> Fact?
    print("\n--- Traversal Test ---")
    active_tags = graph.cue_to_tags["c_1"]
    print(f"Tags for Cue 'c_1': {active_tags}")
    
    for tag in active_tags:
        linked_content = graph.tag_to_content[tag]
        print(f"Content IDs for Tag '{tag}': {linked_content}")
        
        for content_id in linked_content:
            content_node = graph.content[content_id]
            print(f"✅ Successfully retrieved Fact: '{content_node.text}'")

if __name__ == "__main__":
    test_graph_logic()