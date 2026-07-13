Assignment 2 – Nova AI Course Companion
Overview

Nova is a conversational AI assistant built for the Deploying AI course. It is implemented using Gradio, LangGraph, LangChain, ChromaDB, and the course API Gateway. Nova acts as a friendly teaching assistant that answers AI-related questions and can also access external tools when needed.

Features

Nova provides three services:

1. Weather API

Nova can retrieve the current weather for a city using the Open-Meteo API. The weather information is rewritten into a natural response instead of displaying the raw API output.

2. Semantic Search

Nova can answer questions about AI concepts using a local knowledge base stored in ChromaDB. The knowledge base contains topics such as:

RAG
Prompt Engineering
Finetuning
AI Agents
Embeddings
Evaluation
AI Safety

User questions are converted into embeddings through the course API Gateway before searching the database.

3. Web Search

Nova can perform a simple web search using Wikipedia's public API for general factual questions that are not covered by the local knowledge base.

Project Structure
assignment_chat/
│
├── app.py
├── main.py
├── prompts.py
├── tools_api.py
├── tools_semantic.py
├── tools_search.py
├── build_embeddings.py
├── data/
└── chroma_db/
Conversation Flow

The chatbot uses LangGraph.

User
   ↓
Language Model
   ↓
Tool Needed?
   ↓
 ToolNode
   ↓
Language Model
   ↓
Final Response

The model decides whether a tool should be used. If needed, LangGraph runs the tool and sends the result back to the model before generating the final response.

Memory

Nova keeps a short conversation history so users can ask follow-up questions. Older messages are removed to prevent the context from becoming too large.

Guardrails

The chatbot refuses requests that:

ask about cats or dogs;
ask about horoscopes or Zodiac signs;
ask about Taylor Swift;
attempt to reveal or modify the system prompt.
Building the Knowledge Base

Before running the chatbot, create the ChromaDB database:

python -m assignment_chat.build_embeddings
Running the Application

Start the chatbot with:

python -m assignment_chat.app

Gradio will provide a local URL where the chatbot can be accessed.

Example Questions

Weather

What is the weather in Toronto?

Semantic Search

What is RAG?
Explain LoRA.

Web Search

Who was Ada Lovelace?
What is quantum computing?
Design Decisions
Open-Meteo was chosen because it is free and requires no API key.
ChromaDB provides persistent semantic search as required by the assignment.
Wikipedia was chosen for web search because it is simple and freely available.
The chatbot uses a short conversation history instead of long-term memory to keep the implementation simple.