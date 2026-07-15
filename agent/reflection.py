from llm.client import GeminiClient

PRUNING_PROMPT = """You are a strategic memory compressor for an AI agent.
Your job is to read a raw log of the agent's previous actions and compress it.

Identify:
1. What the agent was trying to find.
2. What actions failed (so the agent doesn't repeat them).
3. What actions succeeded.

Output ONLY a concise, 2-to-3 sentence strategy summary. Do NOT output JSON. Do NOT use pleasantries.
"""

def prune_history(history_list: list, llm_client: GeminiClient) -> str:
    """Compresses a long history list into a short strategic summary."""
    # If history is short, don't waste time/money summarizing it
    if len(history_list) <= 3:
        return "\n".join(history_list)
        
    print("🧠 [Reflection Triggered] Compressing history to prevent context bloat...")
    
    raw_history = "\n".join(history_list)
    
    # We turn off JSON mode because we just want a clean paragraph of text
    summary = llm_client.generate(
        prompt=raw_history,
        system_instruction=PRUNING_PROMPT,
        json_mode=False 
    )
    
    return summary