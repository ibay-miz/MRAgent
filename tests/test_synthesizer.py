import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from llm.client import GeminiClient
from agent.synthesizer import generate_empathetic_response

def run_scenario(scenario_name: str, query: str, facts: str, client: GeminiClient):
    print(f"\n==================================================")
    print(f"🎬 SCENARIO: {scenario_name}")
    print(f"User Said: \"{query}\"")
    print(f"Raw Backend Fact: \"{facts}\"")
    print(f"==================================================")
    
    response = generate_empathetic_response(
        user_query=query,
        raw_facts=facts,
        llm_client=client
    )
    
    print(f"\n🗣️ Agent Response:\n{response}")

def test_emotional_range():
    llm = GeminiClient(model_name="gemini-2.5-flash")
    
    # Scenario 1: High Energy / Excited
    run_scenario(
        scenario_name="Excited / Hyper",
        query="OH MY GOD i just got accepted into the backend engineering bootcamp!!! i'm literally shaking right now!!! what workspace gear should i set up first??",
        facts="User prefers the Apple ecosystem for development.",
        client=llm
    )
    
    # Scenario 2: Frustrated / Annoyed
    run_scenario(
        scenario_name="Frustrated / Sarcastic",
        query="Great, my Windows update just crashed my environment for the third time this week. Perfect. Remind me what ecosystem I actually wanted to buy into before I throw this laptop out the window.",
        facts="User prefers the Apple ecosystem for development.",
        client=llm
    )
    
    # Scenario 3: Casual / Forgetful
    run_scenario(
        scenario_name="Casual / Chill",
        query="Yo, completely random question... what kind of coffee do I normally order? My mind is a total blank lol.",
        facts="User prefers dark roast coffee.",
        client=llm
    )

if __name__ == "__main__":
    test_emotional_range()