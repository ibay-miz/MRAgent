import sys
import os
import asyncio

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from llm.client import GeminiClient
from memory.graph import MemoryGraph, Cue, Fact
from agent.loop import MRAgent

async def main():
    # 1. Setup Mock Graph (ChromaDB semantic vectors)
    graph = MemoryGraph()
    
    # Coffee Fact
    graph.add_cue(Cue(id="c_1", text="I need dark roast coffee", turn_id=1))
    graph.add_content(Fact(id="f_1", text="User drinks dark roast coffee."))
    graph.link_cue_to_tag("c_1", "beverage")
    graph.link_tag_to_content("beverage", "f_1")
    
    # Laptop Fact
    graph.add_cue(Cue(id="c_2", text="I use a Macbook Pro", turn_id=1))
    graph.add_content(Fact(id="f_2", text="User develops on a Mac."))
    graph.link_cue_to_tag("c_2", "hardware")
    graph.link_tag_to_content("hardware", "f_2")
    
    # 2. Run the Async Agent
    llm = GeminiClient(model_name="gemini-2.5-flash")
    agent = MRAgent(llm_client=llm, memory_graph=graph)
    
    # Emotional + Dual-Intent Query
    query = "Ugh I am so exhausted, my code won't compile and I'm ready to quit. Remind me what coffee I need to order and what laptop I usually develop on so I can just get back to work?"
    
    final_answer = await agent.run_async(query)
    
    print("\n==================================")
    print("🎯 FINAL SYNTHESIZED ANSWER:")
    print(final_answer)
    print("==================================")

if __name__ == "__main__":
    asyncio.run(main())