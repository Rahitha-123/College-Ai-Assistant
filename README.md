# College Administration AI Assistant

## Project Description

The College Administration AI Assistant is a
Generative AI-based chatbot that answers college-related
questions using information from PDF documents.

It uses Retrieval-Augmented Generation (RAG).

## Technologies Used

- Python
- LangChain
- Google Gemini API
- ChromaDB
- Gradio
- PyPDF

## Project Workflow

1. Upload college PDF documents.
2. Extract text from PDFs.
3. Split text into smaller chunks.
4. Generate embeddings.
5. Store embeddings in ChromaDB.
6. Retrieve the top 3 relevant chunks.
7. Send retrieved context to Google Gemini.
8. Display answers using Gradio.

## How to Run

1. Install Python.
2. Install dependencies:

   pip install -r requirements.txt

3. Configure GOOGLE_API_KEY in the .env file.

4. Run:

   python app.py

5. Open the Gradio local URL in your browser.