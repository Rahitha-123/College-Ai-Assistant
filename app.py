import os
import shutil
import gradio as gr
from pathlib import Path

from dotenv import load_dotenv
from pypdf import PdfReader

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_chroma import Chroma


# Load environment variables from .env
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env",override=True)

# Project folders
DATA_FOLDER = BASE_DIR / "data"
CHROMA_FOLDER = BASE_DIR / "chroma_db"


# STEP 1: Extract text from PDFs
def extract_text_from_pdfs():

    print("\n========== PDF EXTRACTION ==========")

    pdf_files = list(DATA_FOLDER.glob("*.pdf"))

    if not pdf_files:
        print("No PDF documents found!")
        return []

    documents = []

    print(f"Total PDF documents found: {len(pdf_files)}")

    for pdf_file in pdf_files:

        print(f"\nProcessing: {pdf_file.name}")

        reader = PdfReader(str(pdf_file))

        for page_number, page in enumerate(reader.pages, start=1):

            text = page.extract_text()

            if text and text.strip():

                documents.append(
                    Document(
                        page_content=text,
                        metadata={
                            "source": pdf_file.name,
                            "page": page_number
                        }
                    )
                )

        print("PDF extracted successfully!")

    print(f"\nTotal pages extracted: {len(documents)}")

    return documents


# STEP 2: Split text into chunks
def split_documents(documents):

    print("\n========== TEXT CHUNKING ==========")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = text_splitter.split_documents(documents)

    print(f"Total chunks created: {len(chunks)}")

    return chunks


# STEP 3: Generate embeddings and store in ChromaDB
def store_embeddings(chunks):

    print("\n========== EMBEDDINGS AND CHROMADB ==========")

    api_key = os.getenv("GOOGLE_API_KEY")

    if not api_key:
        raise ValueError(
            "Google API key not found! Check your .env file."
        )

    print("Connecting to Gemini embedding model...")

    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001"
    )

    print("Generating embeddings and storing in ChromaDB...")

    # Remove the previous database to avoid duplicate records
    if CHROMA_FOLDER.exists():
        shutil.rmtree(CHROMA_FOLDER)

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(CHROMA_FOLDER),
        collection_name="gist_college_knowledge"
    )

    print("\nEmbeddings generated successfully!")
    print("Documents stored in ChromaDB!")

    print(f"Total chunks stored: {vector_store._collection.count()}")

    return vector_store

# STEP 4: Retrieve relevant information
def retrieve_information(vector_store, question):

    print("\n========== INFORMATION RETRIEVAL ==========")

    print(f"\nStudent Question: {question}")

    # Retrieve the 3 most relevant chunks with relevance scores
    results = vector_store.similarity_search_with_relevance_scores(
        question,
        k=3
    )

    # Set minimum relevance score
    relevance_threshold = 0.35

    relevant_documents = []

    print("\nChecking retrieved information:\n")

    for index, (document, score) in enumerate(results, start=1):

        print(f"\nResult {index}:")
        print("Relevance Score:", round(score, 3))

        if score >= relevance_threshold:

            relevant_documents.append(document)

            print(document.page_content)
            print("Source:", document.metadata.get("source", "Unknown"))
            print("Page:", document.metadata.get("page", "Unknown"))

        else:
            print("This result is not relevant enough.")

        print("------------------------------------")

    print("\nTotal relevant documents:", len(relevant_documents))

    return relevant_documents

# STEP 5: Generate answers using Gemini
def generate_answer(question, retrieved_results):

    print("\n========== GEMINI ANSWER GENERATION ==========")

    # Combine retrieved document chunks
    context = ""

    for document in retrieved_results:
        context += document.page_content + "\n\n"

    # Initialize Gemini
    llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite"
)

    # Prepare prompt
    prompt = f"""
    You are a College Administration AI Assistant
    for Geethanjali Institute of Science and Technology.

    Answer the student's question using ONLY the
    information provided in the context below.

    If the answer is not available in the context,
    respond with:
    "Sorry, the requested information is not available
    in the college documents."

    Context:
    {context}

    Student Question:
    {question}

    Answer:
    """

    # Generate response
    response = llm.invoke(prompt)

    if isinstance(response.content, list):
        answer = "\n".join(
            item["text"]
            for item in response.content
            if isinstance(item, dict) and item.get("type") == "text"
        )
    else:
        answer = response.content

    print("\nStudent Question:")
    print(question)

    print("\nGenerated Answer:")
    print(answer)

    return answer

# STEP 6: Gradio Chatbot
def chat_with_college_assistant(message, history):

    # Retrieve relevant information from ChromaDB
    retrieved_results = retrieve_information(
        vector_store,
        message
    )

    # Check whether relevant information was found
    if not retrieved_results:

        return (
            "Sorry, the requested information is not available "
            "in the college documents."
        )

    # Generate answer using Gemini
    answer = generate_answer(
        message,
        retrieved_results
    )

    # Collect source document names
    sources = set()

    for document in retrieved_results:

        source = document.metadata.get("source", "Unknown")
        page = document.metadata.get("page", "Unknown")

        sources.add(f"{source} (Page {page})")

    # Display answer with sources
    final_answer = answer

    if sources:

        final_answer += "\n\n**Sources:**\n"

        final_answer += "\n".join(
            f"- {source}" for source in sources
        )

    return final_answer

# MAIN EXECUTION
if __name__ == "__main__":

    print("\n==========================================")
    print(" COLLEGE ADMINISTRATION AI ASSISTANT")
    print("==========================================")

    # STEP 1: Extract PDF documents
    documents = extract_text_from_pdfs()

    if documents:

        # STEP 2: Split documents into chunks
        chunks = split_documents(documents)

        if chunks:

            # STEP 3: Generate embeddings and store in ChromaDB
            vector_store = store_embeddings(chunks)

            print("\n==========================================")
            print(" STARTING GRADIO CHATBOT")
            print("==========================================")

            # Create chatbot interface
            demo = gr.ChatInterface(
                fn=chat_with_college_assistant,
                title="College Administration AI Assistant",
                description=(
                    "Ask questions about Geethanjali Institute "
                    "of Science and Technology."
                ),
                examples=[
                    "What is the address of the college?",
                    "What are the admission guidelines?",
                    "What is the attendance requirement?",
                    "What are the examination guidelines?"
                ]
            )

            # Open chatbot in browser
            demo.launch(inbrowser=True)

    else:
        print("No PDF documents available. Please check the data folder.")