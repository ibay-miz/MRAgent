import os
import json
from google import genai
from google.genai import types
from openai import OpenAI
from dotenv import load_dotenv
load_dotenv()

class GeminiClient:
    def __init__(self, model_name="gemini-2.5-flash"):
        self.client = genai.Client()
        self.model_name = model_name

    def generate(self, prompt: str, system_instruction: str = "", json_mode: bool = False) -> str:
        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.1
        )
        if json_mode:
            config.response_mime_type = "application/json"
            
        response = self.client.models.generate_content(
            model=self.model_name,
            contents=prompt,
            config=config
        )
        return response.text

class GroqClient:
    def __init__(self, model_name="llama-3.1-8b-instant"):
        self.client = OpenAI(
            api_key=os.environ.get("GROQ_API_KEY"),
            base_url="https://api.groq.com/openai/v1",
        )
        self.model_name = model_name

    def generate(self, prompt: str, system_instruction: str = "", json_mode: bool = False) -> str:
        if json_mode and "json" not in system_instruction.lower():
             system_instruction += "\nOutput exactly in JSON format."

        messages = [
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": prompt}
        ]
        
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            response_format={"type": "json_object"} if json_mode else None,
            temperature=0.1 
        )
        
        return response.choices[0].message.content

# Proxy Alias: Prevents us from having to rewrite type hints in other files!
GeminiClient = GroqClient