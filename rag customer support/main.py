from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate

load_dotenv()


# =========================================
# LOAD PDF
# =========================================

PDF_PATH = "data/support_manual.pdf"

loader = PyPDFLoader(PDF_PATH)

documents = loader.load()


# =========================================
# CHUNK DOCUMENTS
# =========================================

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

chunks = text_splitter.split_documents(
    documents
)


# =========================================
# CREATE EMBEDDINGS
# =========================================

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# =========================================
# STORE IN CHROMADB
# =========================================

vectordb = Chroma.from_documents(
    documents=chunks,
    embedding=embedding_model,
    persist_directory="chroma_db"
)


retriever = vectordb.as_retriever(
    search_kwargs={"k": 3}
)


# =========================================
# GROQ LLM
# =========================================

llm = ChatGroq(
    model="openai/gpt-oss-120b"
)


# =========================================
# PROMPT TEMPLATE
# =========================================

prompt_template = PromptTemplate(
    input_variables=["context", "question"],
    template="""
You are a helpful customer support assistant.

Answer ONLY using the provided context.

If the answer is not available in context,
say "I don't know".

Context:
{context}

Question:
{question}

Answer:
"""
)


# =========================================
# GENERATE RESPONSE
# =========================================

def generate_answer(query):

    docs = retriever.invoke(query)

    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )

    prompt = prompt_template.format(
        context=context,
        question=query
    )

    response = llm.invoke(prompt)

    return response.content


# =========================================
# HITL ESCALATION
# =========================================

def human_escalation():

    print("\nEscalated to Human Support\n")

    response = input(
        "Enter Human Support Response: "
    )

    return response


# =========================================
# CHATBOT LOOP
# =========================================

print("\n===================================")
print("RAG Customer Support Assistant")
print("===================================\n")

print("PDF Loaded Successfully")
print("Embeddings Created")
print("ChromaDB Ready\n")


while True:

    query = input("\nAsk your question: ")

    if query.lower() == "exit":

        print("\nExiting chatbot...\n")

        break

    answer = generate_answer(query)

    escalation_required = False

    if "I don't know" in answer:

        escalation_required = True

    print("\nResponse:\n")

    if escalation_required:

        answer = human_escalation()

    print(answer)