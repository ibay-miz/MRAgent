import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent.state import ReconstructionState, ActiveSet
from memory.graph import Cue

def test_state_isolation():
    print("Initializing two separate agent states...")
    
    # Simulate Query 1
    state1 = ReconstructionState(original_query="What laptop do I have?")
    cue1 = Cue(id="c_1", text="Macbook", turn_id=1)
    state1.active_set.cues["c_1"] = cue1
    state1.step_count += 1
    state1.history.append("Called tool: search_cues")
    
    # Simulate Query 2 (Happening later)
    state2 = ReconstructionState(original_query="When is my exam?")
    
    print("\n--- State 1 (Query 1) ---")
    print(f"Query: {state1.original_query}")
    print(f"Active Cues: {list(state1.active_set.cues.keys())}")
    print(f"History: {state1.history}")
    
    print("\n--- State 2 (Query 2) ---")
    print(f"Query: {state2.original_query}")
    print(f"Active Cues: {list(state2.active_set.cues.keys())}")
    print(f"History: {state2.history}")
    
    # The crucial check: State 2 must be completely empty!
    if len(state2.active_set.cues) == 0 and len(state2.history) == 0:
        print("\n✅ SUCCESS: State isolation works! Default factories prevented data leaks.")
    else:
        print("\n❌ FAILURE: State 2 is contaminated with State 1's data!")

if __name__ == "__main__":
    test_state_isolation()