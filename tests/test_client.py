import sys
import os

# Ensure the root directory is in the python path so it can find the llm folder
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from llm.client import GeminiClient

def test_sanity():
    print("Initializing GeminiClient...")
    client = GeminiClient(model_name="gemini-2.5-flash")
    
    prompt = "Reply with exactly one word: 'Green'."
    print(f"Sending prompt: '{prompt}'")
    
    try:
        response = client.generate(prompt=prompt)
        print("\n--- API Response ---")
        print(response.strip())
        print("--------------------")
        
        if "Green" in response:
            print("\n✅ SUCCESS: client.py is wired correctly!")
        else:
            print("\n❌ FAILURE: Unexpected response received.")
            
    except Exception as e:
        print(f"\n❌ ERROR: Failed to connect to Gemini API. Reason: {e}")

if __name__ == "__main__":
    test_sanity()