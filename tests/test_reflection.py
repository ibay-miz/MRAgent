import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from llm.client import GeminiClient
from agent.reflection import prune_history

def test_pruning():
    print("Initializing GeminiClient for Reflection...")
    llm = GeminiClient(model_name="gemini-2.5-flash")
    
    # Simulating a very long, messy agent history
    messy_history = [
        "Step 1: Used search_cues with {'query': 'python'}. Result: No relevant cues found.",
        "Step 2: Used search_cues with {'query': 'coding'}. Result: No relevant cues found.",
        "Step 3: Used search_cues with {'query': 'programming setup'}. Result: Found 1 cue.",
        "Step 4: Used expand_cue_to_tags with {'cue_id': 'c_55'}. Result: Expanded 2 tags.",
        "Step 5: Used fetch_content_by_tag with {'tag': 'software'}. Result: Fetched 0 items. (Failed dead end)",
        "Step 6: Used fetch_content_by_tag with {'tag': 'languages'}. Result: Fetched 1 item."
    ]
    
    print("\n--- Raw History (What the agent normally sees) ---")
    print("\n".join(messy_history))
    
    print("\n==================================")
    
    # Run the pruner
    compressed_summary = prune_history(messy_history, llm)
    
    print("\n--- Compressed Strategy (What the agent will see NOW) ---")
    print(compressed_summary)
    print("==================================")

if __name__ == "__main__":
    test_pruning()