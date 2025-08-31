# app.py (with Chat History)

import streamlit as st
import os

# --- Core LangChain and RAG Components ---̀
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from transformers import pipeline
from langchain_community.llms.huggingface_pipeline import HuggingFacePipeline
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
# --- New import for managing chat history ---
from langchain_core.messages import HumanMessage, AIMessage

# --- 1. UI Configuration ---
st.set_page_config(page_title="Chat with your PDF", page_icon="📄")
st.title("📄 Chat with your PDF")
st.write(
    "Upload a PDF and have a conversation about its content. "
    "The chatbot has memory of your current conversation."
)

# --- 2. Session State Management ---
# We expand session_state to store chat history.
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'processed_file' not in st.session_state:
    st.session_state.processed_file = None
if 'retriever' not in st.session_state:
    st.session_state.retriever = None
if 'conversational_rag_chain' not in st.session_state:
    st.session_state.conversational_rag_chain = None

# --- 3. Model and Retriever Initialization ---
# This function processes the PDF and sets up the retriever.
@st.cache_resource(show_spinner="Processing PDF and creating retriever...")
def get_retriever(pdf_path):
    LOCAL_EMBEDDING_MODEL_ID = "all-MiniLM-L6-v2"
    CHROMA_DB_PATH = f"./chroma_db_{os.path.basename(pdf_path)}"
    
    embeddings = HuggingFaceEmbeddings(model_name=LOCAL_EMBEDDING_MODEL_ID)
    
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    split_documents = text_splitter.split_documents(documents)
    
    vector_store = Chroma.from_documents(
        documents=split_documents, 
        embedding=embeddings, 
        persist_directory=CHROMA_DB_PATH
    )
    return vector_store.as_retriever()

# This function creates the conversational RAG chain. It's separate because
# it depends on the retriever, which is cached.
def get_conversational_rag_chain(retriever):
    LOCAL_LLM_MODEL_ID = "google/flan-t5-base" 
    
    hf_pipeline = pipeline("text2text-generation", model=LOCAL_LLM_MODEL_ID)
    llm = HuggingFacePipeline(pipeline=hf_pipeline)
    
    # --- New: History-Aware Retriever Chain ---
    contextualize_q_system_prompt = """Given a chat history and the latest user question \
    which might reference context in the chat history, formulate a standalone question \
    which can be understood without the chat history. Do NOT answer the question, \
    just reformulate it if needed and otherwise return it as is."""
    contextualize_q_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", contextualize_q_system_prompt),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ]
    )
    history_aware_retriever = create_history_aware_retriever(
        llm, retriever, contextualize_q_prompt
    )

    # --- New: Question Answering Chain ---
    qa_system_prompt = """You are an assistant for question-answering tasks. \
    Use the following pieces of retrieved context to answer the question. \
    If you don't know the answer, just say that you don't know. \
    Keep the answer concise.

    {context}"""
    qa_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", qa_system_prompt),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ]
    )
    question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)

    # This is the final chain that combines the two above
    rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)
    return rag_chain

# --- 4. Main UI Logic ---
with st.sidebar:
    st.header("Upload your PDF")
    uploaded_file = st.file_uploader("Choose a PDF file", type="pdf")

if uploaded_file is not None:
    # Process a new file if uploaded
    if st.session_state.processed_file != uploaded_file.name:
        st.info("New file detected. Processing...")
        temp_dir = "temp_files"
        os.makedirs(temp_dir, exist_ok=True)
        temp_file_path = os.path.join(temp_dir, uploaded_file.name)
        
        with open(temp_file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        # Reset chat history and create new retriever and chain
        st.session_state.chat_history = []
        st.session_state.retriever = get_retriever(temp_file_path)
        st.session_state.conversational_rag_chain = get_conversational_rag_chain(st.session_state.retriever)
        st.session_state.processed_file = uploaded_file.name
        st.success(f"PDF '{uploaded_file.name}' processed. You can now ask questions.")

    # --- Display chat messages from history ---
    for message in st.session_state.chat_history:
        if isinstance(message, HumanMessage):
            with st.chat_message("Human"):
                st.write(message.content)
        elif isinstance(message, AIMessage):
            with st.chat_message("AI"):
                st.write(message.content)

    # --- Chat input from user ---
    user_query = st.chat_input("Your message")
    if user_query:
        st.session_state.chat_history.append(HumanMessage(content=user_query))
        
        with st.chat_message("Human"):
            st.write(user_query)
            
        with st.chat_message("AI"):
            with st.spinner("Thinking..."):
                response = st.session_state.conversational_rag_chain.invoke(
                    {"input": user_query, "chat_history": st.session_state.chat_history}
                )
                st.write(response["answer"])
                st.session_state.chat_history.append(AIMessage(content=response["answer"]))
else:
    st.info("Please upload a PDF file in the sidebar to get started.")
