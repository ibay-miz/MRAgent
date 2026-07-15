import json
import uuid
from llm.client import GeminiClient
from memory.graph import MemoryGraph, Cue, Fact

EXTRACTION_PROMPT = """You are a memory extraction worker.
Your job is to read a user's message and extract any permanent facts, preferences, or relationships.
Ignore temporary chatter (e.g., "Hello", "I am tired today").

You MUST output ONLY valid JSON matching this exact schema:
{
    "extracted_items": [
        {
            "cue_text": "The exact quote from the user",
            "tag": "A short, snake_case category tag (e.g., diet_preference)",
            "fact_text": "A generalized, permanent truth about the user based on the cue"
        }
    ]
}
If there is nothing to extract, output {"extracted_items": []}.
"""

class MemoryExtractor:
    def __init__(self, llm_client: GeminiClient, graph: MemoryGraph):
        self.llm = llm_client
        self.graph = graph

    def process_user_message(self, message: str, turn_id: int):
        """Reads a message, extracts data via LLM, and populates the MemoryGraph."""
        print(f"\n🔍 Extracting memories from: '{message}'")
        
        try:
            # 1. Ask Gemini to extract the data in JSON format
            response = self.llm.generate(
                prompt=message, 
                system_instruction=EXTRACTION_PROMPT, 
                json_mode=True
            )
            data = json.loads(response)
            items = data.get("extracted_items", [])
            
            if not items:
                print("No permanent memories found to extract.")
                return
                
            # 2. Iterate through the JSON and build our Graph objects
            for item in items:
                # Generate unique IDs for our new nodes
                c_id = f"c_{uuid.uuid4().hex[:6]}"
                f_id = f"f_{uuid.uuid4().hex[:6]}"
                
                # Create the DataClasses
                new_cue = Cue(id=c_id, text=item["cue_text"], turn_id=turn_id)
                new_fact = Fact(id=f_id, text=item["fact_text"])
                tag = item["tag"]
                
                # 3. Inject them into the Graph (and ChromaDB!)
                self.graph.add_cue(new_cue)
                self.graph.add_content(new_fact)
                self.graph.link_cue_to_tag(c_id, tag)
                self.graph.link_tag_to_content(tag, f_id)
                
                print(f"✅ Saved to Graph -> Tag: '{tag}' | Fact: '{new_fact.text}'")
                
        except json.JSONDecodeError:
            print("❌ Extractor failed: LLM did not return valid JSON.")
        except Exception as e:
            print(f"❌ Extractor error: {e}")