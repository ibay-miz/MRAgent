import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from llm.client import GeminiClient
from memory.graph import MemoryGraph, Cue, Fact
from agent.loop import MRAgent

def test_full_system():
    # 1. Setup Data
    graph = MemoryGraph()
    graph.add_cue(Cue(id="c_1", text="I really like the new Macbook Pro", turn_id=1))
    graph.add_content(Fact(id="f_1", text="User prefers the Apple ecosystem for development."))
    graph.link_cue_to_tag("c_1", "device_preferences")
    graph.link_tag_to_content("device_preferences", "f_1")
    
    # 2. Setup Agent
    print("\nInitializing GeminiClient...")
    llm = GeminiClient(model_name="gemini-2.5-flash")
    agent = MRAgent(llm_client=llm, memory_graph=graph)
    
    # 3. Run the Loop - We are using the query that FAILED in Session 6
    final_answer = agent.run(query="What is my preferred development setup?")
    
    print("\n==================================")
    print("🎯 FINAL ANSWER FROM AGENT:")
    print(final_answer)
    print("==================================")

if __name__ == "__main__":
    test_full_system()