from groq import Groq
import os
from vector_store import query_embeddings

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise ValueError("Missing GROQ_API_KEY. Add it to your .env file!")

client = Groq(api_key=GROQ_API_KEY)

MODEL_NAME = "llama-3.3-70b-versatile"

def ask_pdf_question(query):
    results = query_embeddings(query)
    documents = results["documents"][0]

    context = "\n\n".join(documents)
    source = documents[0] if documents else None

    prompt = f"""You are a helpful assistant. Use ONLY the context provided.
If the answer is not in the context, say "I couldn't find that in the PDF."

CONTEXT:
{context}

QUESTION:
{query}

Provide a short, clear answer."""

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=1024
    )

    answer = response.choices[0].message.content
    return answer, source