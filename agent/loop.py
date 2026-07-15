import json
import asyncio
from llm.client import GeminiClient
from memory.graph import MemoryGraph
from agent.state import ReconstructionState
from agent.prompts import SYSTEM_PROMPT, build_turn_prompt
from agent.tools import search_cues, expand_cue_to_tags, fetch_content_by_tag, finish, web_search
from agent.reflection import prune_history
from agent.synthesizer import generate_empathetic_response

class MRAgent:
    def __init__(self, llm_client: GeminiClient, memory_graph: MemoryGraph):
        self.llm = llm_client
        self.graph = memory_graph
        
        self.tool_registry = {
            "search_cues": search_cues,
            "expand_cue_to_tags": expand_cue_to_tags,
            "fetch_content_by_tag": fetch_content_by_tag,
            "web_search": web_search,
            "finish": finish
        }

    async def execute_tool(self, action: dict, state: ReconstructionState) -> str:
        tool_name = action.get("tool_name")
        tool_kwargs = action.get("tool_kwargs", {})
        
        if tool_name not in self.tool_registry:
            return f"Failed: Tool '{tool_name}' does not exist."
            
        tool_func = self.tool_registry[tool_name]
        
        if tool_name == "finish" or tool_name == "web_search":
            return tool_func(state=state, **tool_kwargs)
        else:
            return tool_func(graph=self.graph, state=state, **tool_kwargs)

    async def run_async(self, query: str) -> str:
        state = ReconstructionState(original_query=query)
        print(f"\n🚀 Starting MRAgent (ASYNC ENGINE) for Query: '{query}'")
        
        while not state.is_finished and state.step_count < state.max_steps:
            state.step_count += 1
            print(f"\n--- Turn {state.step_count} ---")
            
            active_cues = list(state.active_set.cues.keys())
            content_vals = [f.get('text', str(f)) if isinstance(f, dict) else str(f) for f in state.active_set.content.values()]
            state_summary = f"Cues: {active_cues}\nTags: {list(state.active_set.tags)}\nContent: {content_vals}"
            
            history_summary = prune_history(state.history, self.llm) if state.history else "None"
            prompt = build_turn_prompt(query, state_summary, history_summary)
            
            try:
                response = self.llm.generate(prompt=prompt, system_instruction=SYSTEM_PROMPT, json_mode=True)
                data = json.loads(response)
                
                thought = data.get("thought_process", "No thought provided.")
                actions = data.get("actions", [])
                
                print(f"🧠 Thought: {thought}")
                print(f"⚡ Firing {len(actions)} tool(s) in parallel...")
                
                tasks = [self.execute_tool(action, state) for action in actions]
                results = await asyncio.gather(*tasks)
                
                for action, result in zip(actions, results):
                    name = action.get("tool_name")
                    print(f"   ↳ 🛠️ {name}: {result}")
                    state.history.append(f"Used {name}. Result: {result}")
                    
            except json.JSONDecodeError:
                print("❌   LLM output invalid JSON.")
                state.history.append("Failed: Invalid JSON output.")
                
        if state.is_finished or state.step_count >= state.max_steps:
            print("\n[Engine] Graph traversal complete. Handing raw facts to Synthesizer...")
            polished_answer = generate_empathetic_response(
                user_query=query,
                raw_facts=state.final_answer,
                llm_client=self.llm
            )
            return polished_answer
            
        return "Error: Agent reached maximum steps."