# Conversational PDF RAG Chatbot

This project is a sophisticated yet easy-to-use web application that allows you to have a conversation with your PDF documents. Built entirely with Python, it leverages a local, open-source AI model to understand the content of an uploaded PDF and answer questions about it.

The application uses a **Retrieval-Augmented Generation (RAG)** pipeline to ensure that the AI's answers are based strictly on the information contained within the document. It features a conversational memory, allowing users to ask follow-up questions and interact with their documents in a natural, intuitive way.



## Core Technologies

* **Frontend:** [Streamlit](https://streamlit.io/) for a fast, interactive web interface.
* **Backend & AI Logic:** [LangChain](https://www.langchain.com/) for orchestrating the RAG pipeline.
* **AI Models:** [Hugging Face Transformers](https://huggingface.co/) for running open-source language models (`google/flan-t5-base`) and sentence transformers (`all-MiniLM-L6-v2`) locally.
* **Vector Database:** [ChromaDB](https://www.trychroma.com/) for efficient, local storage and retrieval of document embeddings.

## Key Features

* **Dynamic PDF Upload:** Users can upload any PDF file through a simple web interface.
* **Conversational Q&A:** The chatbot remembers the context of the current conversation, allowing for natural follow-up questions.
* **Local & Private:** All AI models run locally on your machine, ensuring that your documents and conversations remain completely private.
* **Strictly Document-Based Answers:** The AI is instructed to only answer questions based on the provided PDF content and will politely refuse to answer off-topic queries.
* **Ready for Deployment:** The application is configured for easy deployment on Streamlit Community Cloud via GitHub.
