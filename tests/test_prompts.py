import sys
import os
import json

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent.prompts import SYSTEM_PROMPT, build_turn_prompt
from llm.client import GeminiClient

def test_prompt_generation():
    print("Initializing GeminiClient for Prompt Test...")
    client = GeminiClient(model_name="gemini-2.5-flash")
    
    # 1. Simulate a state where the agent just started
    query = "What did I say about my favorite laptop?"
    state_summary = "Cues: None\nTags: None\nContent: None"
    history = "None (First Step)"
    
    # 2. Build the dynamic prompt
    turn_prompt = build_turn_prompt(query, state_summary, history)
    
    print("\nSending prompt to LLM (with JSON mode enabled)...")
    
    try:
        # 3. Call the LLM with our SYSTEM_PROMPT and json_mode=True
        response = client.generate(
            prompt=turn_prompt,
            system_instruction=SYSTEM_PROMPT,
            json_mode=True
        )
        
        print("\n--- Raw LLM Response ---")
        print(response)
        print("------------------------")
        
        # 4. Verify it is valid JSON
        parsed_response = json.loads(response)
        
        if "tool_name" in parsed_response and "thought_process" in parsed_response:
            print(f"\n✅ SUCCESS: LLM output valid JSON!")
            print(f"Thought Process: {parsed_response['thought_process']}")
            print(f"Tool Selected: {parsed_response['tool_name']}")
            print(f"Arguments: {parsed_response.get('tool_kwargs', {})}")
        else:
            print("\n❌ FAILURE: JSON is valid, but missing required schema keys.")
            
    except json.JSONDecodeError:
        print("\n❌ FAILURE: LLM did not output valid JSON.")
    except Exception as e:
        print(f"\n❌ ERROR: {e}")

if __name__ == "__main__":
    test_prompt_generation()