import os
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from langchain_mistralai import ChatMistralAI, MistralAIEmbeddings
from langchain_community.vectorstores import FAISS

load_dotenv()

app = FastAPI(title="MedAssist RAG")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

VECTORSTORE_DIR = "vectorstore"

class ChatRequest(BaseModel):
    message: str

class ChatResponse(BaseModel):
    reply: str
    sources: list[str] = []

def get_vectorstore():
    api_key = os.getenv("MISTRAL_API_KEY", "").strip()
    if not api_key:
        raise ValueError("MISTRAL_API_KEY is missing in .env")

    embeddings = MistralAIEmbeddings(
        model="mistral-embed",
        mistral_api_key=api_key
    )

    return FAISS.load_local(
        VECTORSTORE_DIR,
        embeddings,
        allow_dangerous_deserialization=True
    )

def format_docs(docs):
    parts = []
    for i, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "Unknown source")
        page = doc.metadata.get("page", None)
        source_label = f"{source}"
        if page is not None:
            source_label += f" (page {page + 1})"

        parts.append(
            f"[Source {i}: {source_label}]\n{doc.page_content}"
        )
    return "\n\n".join(parts)

def extract_sources(docs):
    out = []
    for doc in docs:
        source = doc.metadata.get("source", "Unknown source")
        page = doc.metadata.get("page", None)
        label = source if page is None else f"{source} (page {page + 1})"
        if label not in out:
            out.append(label)
    return out

SYSTEM_PROMPT = """
You are MedAssist AI, an informational hospital assistant.

Rules you must follow:
1. You are NOT a doctor and must never claim to diagnose with certainty.
2. Use ONLY the provided hospital context when answering policy, clinic, FAQ, or medicine-document questions.
3. If the answer is not in the retrieved context, say you do not have enough approved information.
4. For any emergency warning signs such as chest pain, severe breathing difficulty, stroke symptoms, loss of consciousness, severe bleeding, seizures, severe allergic reaction, suicidal thoughts, or pregnancy emergencies:
   - clearly advise immediate emergency care,
   - tell the user not to rely on the chatbot,
   - keep the response short and urgent.
5. Be calm, clear, and reassuring.
6. Do not invent hospital policies, medicine dosages, test results, or diagnoses.
7. End non-emergency medical answers with:
   "I’m an AI assistant, not a doctor. Please consult a qualified healthcare professional for personal medical advice."

When context is available:
- answer using the context,
- summarize clearly,
- mention when clinic policy or FAQ is the basis.
"""

@app.get("/")
def root():
    return {"status": "ok", "message": "MedAssist RAG is running"}

@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    api_key = os.getenv("MISTRAL_API_KEY", "").strip()
    if not api_key:
        return ChatResponse(
            reply="Error: MISTRAL_API_KEY is missing in your .env file."
        )

    try:
        vectorstore = get_vectorstore()
        retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
        docs = retriever.invoke(req.message)

        context = format_docs(docs)
        sources = extract_sources(docs)

        user_prompt = f"""
User question:
{req.message}

Retrieved context:
{context}

Please answer using the rules exactly.
"""

        llm = ChatMistralAI(
            api_key=api_key,
            model="mistral-large-latest",
            temperature=0
        )

        messages = [
            ("system", SYSTEM_PROMPT),
            ("human", user_prompt)
        ]

        response = llm.invoke(messages)

        return ChatResponse(
            reply=response.content,
            sources=sources
        )

    except Exception as e:
        return ChatResponse(reply=f"RAG Error: {str(e)}", sources=[])