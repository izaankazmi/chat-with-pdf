from dotenv import load_dotenv
import os
import google.generativeai as genai

# Load API key from .env
load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError("Missing GEMINI_API_KEY. Add it to your .env file!")

genai.configure(api_key=API_KEY)

models = genai.list_models()

print("Available models:")
for model in models:
    print(model.name)