# backend.py (Local Hugging Face Model Version)

import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

# --- NEW, CRITICAL IMPORTS FOR LOCAL MODELS ---
from transformers import pipeline
from langchain_community.llms.huggingface_pipeline import HuggingFacePipeline
# --- END NEW IMPORTS ---

from langchain_core.prompts import ChatPromptTemplate
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain

# --- 1. Load Environment Variables (Still good practice, though not strictly needed for local models) ---
load_dotenv()

# --- 2. Define Constants and Configuration ---
PDF_FILE_PATH = "sample.pdf" 
CHROMA_DB_PATH = "./chroma_db"
# This is the model we will download and run locally
LOCAL_MODEL_ID = "google/flan-t5-base" 

def main():
    """
    Main function to orchestrate the RAG pipeline using a local Hugging Face model.
    """
    print("Starting RAG pipeline with a LOCAL model...")

    # --- 3. Initialize Models (The Local Way) ---
    print("Initializing embeddings model (this runs locally)...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    # This is the new part that replaces HuggingFaceEndpoint
    print(f"Initializing local LLM from '{LOCAL_MODEL_ID}'...")
    # Create a text-generation pipeline using the transformers library
    hf_pipeline = pipeline(
        "text2text-generation", 
        model=LOCAL_MODEL_ID,
    )
    # Wrap the local pipeline in LangChain's HuggingFacePipeline class
    llm = HuggingFacePipeline(pipeline=hf_pipeline)
    print("Local LLM initialized successfully.")


    # --- 4. Process and Store Document (if needed) ---
    # This part remains exactly the same.
    if not os.path.exists(CHROMA_DB_PATH):
        print(f"Vector store not found. Processing PDF: {PDF_FILE_PATH}")
        loader = PyPDFLoader(PDF_FILE_PATH)
        documents = loader.load()
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        split_documents = text_splitter.split_documents(documents)
        print("Creating and persisting vector store...")
        Chroma.from_documents(
            documents=split_documents, 
            embedding=embeddings, 
            persist_directory=CHROMA_DB_PATH
        )
        print("Vector store created successfully.")
    else:
        print(f"Loading existing vector store from: {CHROMA_DB_PATH}")

    # --- 5. Load the Vector Store and Create Retriever ---
    vector_store = Chroma(persist_directory=CHROMA_DB_PATH, embedding_function=embeddings)
    retriever = vector_store.as_retriever()
    
    # --- 6. Create the RAG Chain ---
    prompt_template = """
    Answer questions using only the provided context. 
    If the question is outside of this context, 
    state that you do not know.


    Context: {context}

    Question: {input}

    Answer:
    """
    prompt = ChatPromptTemplate.from_template(prompt_template)
    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)

    # --- 7. Ask a Question and Get an Answer ---
    question = "What is the main topic of this document?"
    print(f"\nAsking question: {question}")
    
    response = rag_chain.invoke({"input": question})
    
    print("\n--- Generated Answer ---")
    print(response["answer"])
    #print(response)
    print("------------------------\n")
    print("RAG pipeline finished.")


if __name__ == "__main__":
    main()
