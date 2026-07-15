import gradio as gr
import asyncio
from llm.client import GroqClient
from memory.graph import MemoryGraph
from memory.extractor import MemoryExtractor
from agent.loop import MRAgent

print("🧠 Booting up MRAgent System...")

llm = GroqClient(model_name="llama-3.1-8b-instant")
graph = MemoryGraph()
extractor = MemoryExtractor(llm_client=llm, graph=graph)
agent = MRAgent(llm_client=llm, memory_graph=graph)

turn_counter = 1

async def chat_interface(user_message: str, history: list) -> str:
    global turn_counter
    
    extractor.process_user_message(message=user_message, turn_id=turn_counter)
    final_answer = await agent.run_async(user_message)
    
    turn_counter += 1
    return final_answer

demo = gr.ChatInterface(
    fn=chat_interface,
    title="🧠 MRAgent v2",
    description="An autonomous AI agent with semantic vector memory, parallel execution, and web search.",
    examples=[
        "Hey, my name is Abi.",
        "What was that place I said I was traveling to again?",
        "Which is the oldest language in the world?"
    ]
)

if __name__ == "__main__":
    print("🌐 Launching Web Interface...")
    demo.launch()