from llm.client import GeminiClient

SYNTHESIZER_PROMPT = """You are the Communicator agent. Your job is to take raw, cold facts retrieved by a backend system and deliver them to the user naturally.

INSTRUCTIONS:
1. Analyze the user's original query for tone (e.g., frustrated, stressed, casual, curious). Match their energy and validate their feelings.
2. Weave the provided "Raw Facts" into your response seamlessly.
3. Be detailed, helpful, and formatting-rich (use bullet points or bold text if it helps readability).
4. NEVER mention "the backend", "the memory graph", "Agent 1", or how you got the data. Act like a helpful human who just remembers these things about them.
"""

def generate_empathetic_response(user_query: str, raw_facts: str, llm_client: GeminiClient) -> str:
    """Takes the raw backend answer and transforms it into a human-friendly response."""
    
    print("✨ [Synthesizer Triggered] Formatting facts with emotional intelligence...")
    
    prompt = f"""
    USER QUERY: "{user_query}"
    RAW FACTS RETRIEVED: "{raw_facts}"
    
    Please write the final response to the user.
    """
    
    # We turn JSON mode OFF because we want beautiful, flowing text
    final_response = llm_client.generate(
        prompt=prompt,
        system_instruction=SYNTHESIZER_PROMPT,
        json_mode=False
    )
    
    return final_response