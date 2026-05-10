# 🧠 RAG-Based Customer Support Assistant

## 📌 Description

This project focuses on building a Retrieval-Augmented Generation (RAG) based Customer Support Assistant using LangChain, ChromaDB, HuggingFace Embeddings, and Groq LLM.

The system processes a PDF knowledge base, retrieves relevant contextual information using semantic search, and generates intelligent responses using a Large Language Model.

Additionally, the project includes Human-in-the-Loop (HITL) escalation for handling unknown or out-of-context queries.

🚀 Features
- PDF document ingestion
- Text chunking and embeddings
- ChromaDB vector storage
- Semantic retrieval
- Contextual response generation
- Human-in-the-Loop escalation
- Customer support chatbot workflow

🛠️ Technologies Used
- Python
- LangChain
- ChromaDB
- HuggingFace Embeddings
- Groq LLM
- PyPDFLoader
- RecursiveCharacterTextSplitter

🤖 Components Used
- PyPDFLoader
- RecursiveCharacterTextSplitter
- HuggingFaceEmbeddings
- Chroma Vector Store
- Retriever
- Groq LLM
- Prompt Templates
- HITL Escalation Logic

📊 Workflow

PDF → Chunking → Embeddings → ChromaDB

User Query → Retriever → Context → LLM → Response

```
📂 Project Structure
rag_customer_support/
|──.vscode/
|
│── data/
│   └── support_manual.pdf
|
│── docs/
|   └── HLD.pdf
|   └── LLD.pdf
|   └── Tech.pdf
|
│── chroma_db/
│
│── main.py
│── requirements.txt
│── .env
│── .gitignore
│── README.md
```

▶️ How to Run
1. Clone Repository

git clone <your-github-repo-link>

2. Create Virtual Environment

python -m venv venv

3. Activate Environment

venv\Scripts\activate

4. Install Dependencies

pip install -r requirements.txt

5. Run Project

python main.py

📈 Sample Queries

How do I reset my password?

What is the refund policy?

How can I cancel subscription?

What is AI?

🎯 Use Cases

- Customer support automation
- Enterprise document Q&A
- Semantic search systems
- AI helpdesk assistants
- Knowledge retrieval systems

📈 Results

The system successfully retrieves relevant contextual information from the PDF knowledge base and generates intelligent responses using semantic retrieval and Large Language Models.

Human-in-the-Loop escalation improves reliability by handling unknown queries safely.

🚧 Challenges Faced
- Python version compatibility
- LangChain API changes
- Dependency conflicts
- GitHub upload limitations
- Retrieval optimization

🔮 Future Enhancements
- Multi-document support
- Streamlit/FastAPI frontend
- Conversational memory
- LangGraph workflows
- Multi-agent systems
