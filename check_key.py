import os
from dotenv import load_dotenv

load_dotenv() # Tries to load from a .env file if it exists

key = os.environ.get("GROQ_API_KEY")
print("\n--- 🔍 API Key Debugger ---")
print(f"Stored Key: {key}")
print(f"Length: {len(key) if key else 0} characters")
if key and key.startswith("gsk_"):
    print("Format looks valid (starts with gsk_), but the characters might be mistyped.")
else:
    print("❌ Invalid format or key is empty.")
print("---------------------------\n")