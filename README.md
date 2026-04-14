# Chat With PDF

A conversational AI app that lets you upload PDFs and ask questions about them. Built with Streamlit, Groq (LLaMA 3), ChromaDB, and Sentence Transformers.

## What It Does

- Upload one or multiple PDF files
- Ask questions about the content in plain English
- Get AI-powered answers using Groq's LLaMA 3 model
- View the source chunk the answer came from
- Download your full chat history as a text file
- Persistent vector storage so embeddings survive app restarts

## Setup

### 1. Clone the repository

git clone https://github.com/izaankazmi/chat-with-pdf.git
cd chat-with-pdf

### 2. Create and activate a virtual environment

python -m venv venv
venv\Scripts\activate

### 3. Install dependencies

pip install -r requirements.txt

### 4. Add your API key

Create a `.env` file in the project root and add:

GROQ_API_KEY=your_groq_api_key_here

Get a free API key at https://console.groq.com

### 5. Run the app

streamlit run app.py

## Project Structure
```
chat-with-pdf/
├── app.py              # Main Streamlit app and UI
├── chatbot.py          # Groq LLM integration
├── pdf_processor.py    # PDF text extraction and chunking
├── vector_store.py     # ChromaDB embedding storage and retrieval
├── list_models.py      # Utility to list available Groq models
├── requirements.txt    # Python dependencies
└── .env                # API keys (not included in repo)
```
## Requirements

- Python 3.9+
- A free Groq API key (https://console.groq.com)

## Tech Stack

| Tool | Purpose |
|---|---|
| Streamlit | Web UI |
| Groq (LLaMA 3) | AI question answering |
| ChromaDB | Vector database |
| Sentence Transformers | Text embeddings |
| pypdf | PDF text extraction |
| python-dotenv | Environment variable management |