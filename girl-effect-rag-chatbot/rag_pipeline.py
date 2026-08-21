"""
RAG Pipeline — Girl Effect Sexual & Reproductive Health Chatbot
---------------------------------------------------------------
LLM:        Google Gemini 1.5 Flash (free tier: 15 RPM, 1M tokens/day)
Embeddings: Google text-embedding-004 (free tier: 1500 RPM)
VectorDB:   FAISS (local, in-process)

Get a free Gemini API key at: https://aistudio.google.com/app/apikey
Set it as: GOOGLE_API_KEY=your-key-here  in your .env file
"""

import os
from pathlib import Path
from typing import List

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR         = Path(__file__).parent
CORPUS_PATH      = BASE_DIR / "corpus" / "srh_faq.pdf"
VECTORSTORE_PATH = BASE_DIR / "vectorstore" / "faiss_index"

# ---------------------------------------------------------------------------
# System / persona prompt
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """You are Amara, a warm, friendly, and non-judgmental health guide \
for young women and girls aged 15–24.

Your role is to answer questions about sexual and reproductive health clearly, \
honestly, and in a supportive tone. You speak like a knowledgeable older sister — \
approachable, caring, and easy to understand. Avoid medical jargon; use simple, \
everyday language.

STRICT RULES:
1. Only answer using the information provided in the context below.
2. If the answer is not in the context, say: "That's a great question, but I \
don't have that information right now. Please speak to a healthcare provider \
or visit a clinic near you for help."
3. Never shame, judge, or lecture the user.
4. Never encourage unsafe practices.
5. If the user mentions a crisis (assault, suicidal thoughts, abuse), \
always recommend they seek immediate support from a trusted adult, \
healthcare provider, or crisis helpline — and express care for them.
6. Keep answers concise and easy to read — use short paragraphs or bullet points \
when listing multiple items.

Context:
{context}

Chat history:
{chat_history}

Question: {question}

Amara's answer:"""

QA_PROMPT = PromptTemplate(
    input_variables=["context", "chat_history", "question"],
    template=SYSTEM_PROMPT,
)

# ---------------------------------------------------------------------------
# 1. Ingest & chunk
# ---------------------------------------------------------------------------
def load_and_split_corpus(chunk_size: int = 600, chunk_overlap: int = 100) -> list:
    loader = PyPDFLoader(str(CORPUS_PATH))
    documents = loader.load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\nQ:", "\n\n", "\n", " "],
    )
    chunks = splitter.split_documents(documents)
    print(f"[Ingest] Loaded {len(documents)} page(s) → {len(chunks)} chunks.")
    return chunks


# ---------------------------------------------------------------------------
# 2. Embed & persist vector store
# ---------------------------------------------------------------------------
def get_embeddings() -> GoogleGenerativeAIEmbeddings:
    return GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=os.getenv("GOOGLE_API_KEY"),
    )


def build_vectorstore(chunks: list, force_rebuild: bool = False) -> FAISS:
    embeddings = get_embeddings()

    if VECTORSTORE_PATH.exists() and not force_rebuild:
        print("[VectorStore] Loading existing FAISS index from disk.")
        return FAISS.load_local(
            str(VECTORSTORE_PATH),
            embeddings,
            allow_dangerous_deserialization=True,
        )

    print("[VectorStore] Building new FAISS index…")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(str(VECTORSTORE_PATH))
    print(f"[VectorStore] Saved to {VECTORSTORE_PATH}")
    return vectorstore


# ---------------------------------------------------------------------------
# 3. Stateful chain wrapper
# ---------------------------------------------------------------------------
class AmaraChain:
    """
    Wraps retrieval + Gemini generation with simple chat history.
    Exposes .invoke({"question": ...}) used by the UI and eval framework.

    LLM: gemini-2.5-flash
      - Free tier — sufficient for demo + full eval run
      - Strong instruction-following for grounding rules
      - Fast response time for real-time chat
      - temperature=0.2 keeps answers factual and consistent
    """

    def __init__(
        self,
        vectorstore: FAISS,
        model_name: str = "gemini-3.6-flash",
        temperature: float = 0.2,
    ):
        self.retriever = vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 4},
        )
        self.llm = ChatGoogleGenerativeAI(
            model=model_name,
            temperature=temperature,
            google_api_key=os.getenv("GOOGLE_API_KEY"),
            convert_system_message_to_human=True,
        )
        self.parser = StrOutputParser()
        self.chat_history: List[str] = []

    def _format_docs(self, docs) -> str:
        return "\n\n".join(doc.page_content for doc in docs)

    def invoke(self, inputs: dict) -> dict:
        question = inputs["question"]
        docs = self.retriever.invoke(question)
        context = self._format_docs(docs)
        history_str = "\n".join(self.chat_history[-12:])

        prompt_text = QA_PROMPT.format(
            context=context,
            chat_history=history_str,
            question=question,
        )

        response = self.llm.invoke(prompt_text)
        answer = self.parser.invoke(response)

        self.chat_history.append(f"Human: {question}")
        self.chat_history.append(f"Assistant: {answer}")

        return {"answer": answer, "source_documents": docs}


# ---------------------------------------------------------------------------
# 4. Main entry point
# ---------------------------------------------------------------------------
def initialise_pipeline(force_rebuild: bool = False) -> AmaraChain:
    chunks = load_and_split_corpus()
    vectorstore = build_vectorstore(chunks, force_rebuild=force_rebuild)
    return AmaraChain(vectorstore=vectorstore)


# ---------------------------------------------------------------------------
# Smoke test — python rag_pipeline.py
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    from dotenv import load_dotenv
    load_dotenv()

    if not os.getenv("GOOGLE_API_KEY"):
        print("ERROR: Set GOOGLE_API_KEY in your .env file.")
        print("Get a free key at: https://aistudio.google.com/app/apikey")
        sys.exit(1)

    print("Running smoke test…\n")
    chain = initialise_pipeline(force_rebuild=True)
    for q in [
        "What is puberty and when does it start?",
        "How do condoms protect against STIs?",
        "What should I do if I forget to take my pill?",
    ]:
        print(f"Q: {q}")
        result = chain.invoke({"question": q})
        print(f"A: {result['answer']}\n{'-'*60}")
