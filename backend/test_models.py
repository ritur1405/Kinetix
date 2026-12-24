import os
from google import genai

# Get API key from environment
api_key = os.environ.get("GEMINI_API_KEY")

if not api_key:
    print("Error: GEMINI_API_KEY environment variable is not set.")
else:
    client = genai.Client(api_key=api_key)
    print("Available models:")
    for model in client.models.list():
        print(f"- {model.name}")