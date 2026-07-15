import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from llm.client import GeminiClient
from memory.graph import MemoryGraph
from memory.extractor import MemoryExtractor

def test_extraction_pipeline():
    # 1. Initialize our blank slate
    print("Setting up empty Graph and Extractor...")
    llm = GeminiClient(model_name="gemini-2.5-flash")
    graph = MemoryGraph()
    extractor = MemoryExtractor(llm_client=llm, graph=graph)
    
    # 2. Simulate a user chatting
    messy_user_input = "Hey man, I'm super tired today. But honestly, I can never focus unless I'm drinking a dark roast coffee. Anyway, how are you?"
    
    # 3. Run the extractor
    extractor.process_user_message(message=messy_user_input, turn_id=1)
    
    # 4. Verify the data actually made it into ChromaDB
    print("\n--- Verifying Graph Database ---")
    print(f"Total Cues in Python Dict: {len(graph.cues)}")
    print(f"Total Cues in ChromaDB: {graph.cue_collection.count()}")
    print(f"Active Tags created: {graph.tags}")

if __name__ == "__main__":
    test_extraction_pipeline()