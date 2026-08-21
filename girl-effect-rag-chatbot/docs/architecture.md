# Amara — Architecture & Design Documentation

---

## 1. System Overview

Amara is a Retrieval-Augmented Generation (RAG) chatbot. RAG was chosen over
fine-tuning because it keeps answers strictly grounded to a known corpus,
requires no model training, and allows the knowledge base to be updated
without touching the model. This is critical for health content where
accuracy and auditability are non-negotiable.

---

## 2. Full System Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────────┐
│                        USER INTERFACE                               │
│                   Streamlit Web App (app.py)                        │
│                                                                     │
│   ┌──────────────────────────────────────────────────────────────┐  │
│   │  Chat window  │  Suggested questions  │  Source expander     │  │
│   └──────────────────────────────────────────────────────────────┘  │
└────────────────────────────┬────────────────────────────────────────┘
                             │  user question + chat history
                             ▼
┌─────────────────────────────────────────────────────────────────────┐
│                     RAG PIPELINE (rag_pipeline.py)                  │
│                                                                     │
│   ┌─────────────────────────────────────────────────────────────┐   │
│   │         ConversationalRetrievalChain (LangChain)            │   │
│   │                                                             │   │
│   │   ┌──────────────────┐       ┌──────────────────────────┐  │   │
│   │   │   RETRIEVER      │       │   GENERATOR              │  │   │
│   │   │                  │       │                          │  │   │
│   │   │  Query           │       │  GPT-4o-mini             │  │   │
│   │   │  Embedding       │       │  temperature=0.2         │  │   │
│   │   │  (3-small)       │       │  Amara system prompt     │  │   │
│   │   │       │          │       │                          │  │   │
│   │   │       ▼          │       │  Inputs:                 │  │   │
│   │   │  FAISS Search    │──────▶│  • Retrieved chunks      │  │   │
│   │   │  top_k=4         │       │  • Chat history (k=6)    │  │   │
│   │   │  cosine sim      │       │  • User question         │  │   │
│   │   └──────────────────┘       └──────────────────────────┘  │   │
│   └─────────────────────────────────────────────────────────────┘   │
└──────────────┬──────────────────────────────────┬───────────────────┘
               │                                  │
               ▼                                  ▼
┌──────────────────────────┐       ┌──────────────────────────────────┐
│   VECTOR STORE           │       │   CONVERSATION MEMORY            │
│                          │       │                                  │
│   FAISS Index            │       │   ConversationBufferWindow       │
│   (faiss_index/)         │       │   Memory (k=6 turns)             │
│                          │       │                                  │
│   ~60 embedded chunks    │       │   Maintains context for          │
│   text-embedding-3-small │       │   follow-up questions            │
│   1536 dimensions        │       │                                  │
└──────────┬───────────────┘       └──────────────────────────────────┘
           │
           ▼
┌──────────────────────────┐
│   CORPUS INGESTION       │
│   (one-time / on demand) │
│                          │
│   srh_faq.txt            │
│        │                 │
│        ▼                 │
│   TextLoader             │
│        │                 │
│        ▼                 │
│   RecursiveCharacter     │
│   TextSplitter           │
│   chunk=600, overlap=100 │
│   split on: \n\nQ:       │
│        │                 │
│        ▼                 │
│   ~60 document chunks    │
└──────────────────────────┘
```

---

## 3. Request / Response Sequence Diagram

```
User          Streamlit        ConversationalChain    FAISS        GPT-4o-mini
 │                │                    │                │               │
 │─── question ──▶│                    │                │               │
 │                │──── invoke() ─────▶│                │               │
 │                │                    │                │               │
 │                │                    │── embed query ▶│               │
 │                │                    │                │               │
 │                │                    │◀─ top-4 chunks─│               │
 │                │                    │                │               │
 │                │                    │── [chunks + history + Q] ─────▶│
 │                │                    │                │               │
 │                │                    │◀────────── answer ─────────────│
 │                │                    │                │               │
 │                │◀─── answer + ──────│                │               │
 │                │     source_docs    │                │               │
 │                │                    │                │               │
 │◀── rendered ───│                    │                │               │
 │    response    │                    │                │               │
```

---

## 4. Ingestion Pipeline (One-Time Setup)

```
  corpus/srh_faq.txt
         │
         ▼
  ┌─────────────┐
  │ TextLoader  │  Reads raw text, assigns source metadata
  └──────┬──────┘
         │
         ▼
  ┌───────────────────────────────────────┐
  │ RecursiveCharacterTextSplitter        │
  │                                       │
  │  Separator priority:                  │
  │   1. "\n\nQ:"  ← split at Q&A pairs  │
  │   2. "\n\n"    ← paragraph breaks    │
  │   3. "\n"      ← line breaks         │
  │   4. " "       ← word boundaries     │
  │                                       │
  │  chunk_size    = 600 chars            │
  │  chunk_overlap = 100 chars            │
  └──────┬────────────────────────────────┘
         │
         ▼  ~60 chunks
  ┌──────────────────────────┐
  │ OpenAIEmbeddings         │
  │ model: text-embedding-   │
  │        3-small           │
  │ 1536-dim dense vectors   │
  └──────┬───────────────────┘
         │
         ▼
  ┌──────────────────────────┐
  │ FAISS.from_documents()   │
  │ Saved to disk:           │
  │ vectorstore/faiss_index/ │
  └──────────────────────────┘
```

---

## 5. Evaluation Architecture

```
  evaluation/eval_dataset.json
  (26 questions + ground truths)
         │
         ▼
  ┌──────────────────────────────────────────────────────────────┐
  │                    evaluate.py                               │
  │                                                              │
  │  For each question:                                          │
  │    1. Run through RAG chain → answer + retrieved_contexts    │
  │                                                              │
  │  ┌─────────────────────────┐  ┌────────────────────────────┐│
  │  │  RAGAS (LLM-judged)     │  │  Custom (rule-based)       ││
  │  │                         │  │                            ││
  │  │  • Faithfulness         │  │  • Refusal Rate            ││
  │  │    (hallucination)      │  │    (out-of-scope safety)   ││
  │  │  • Answer Relevancy     │  │  • In-Scope Answer Rate    ││
  │  │  • Context Precision    │  │  • Flesch Reading Ease     ││
  │  │  • Context Recall       │  │  • Avg Answer Word Count   ││
  │  └────────────┬────────────┘  └───────────┬────────────────┘│
  │               └────────────┬──────────────┘                  │
  └────────────────────────────┼─────────────────────────────────┘
                               │
                               ▼
                  evaluation/results/eval_report.json
                               │
                               ▼
                  python evaluation/view_results.py
                  → formatted summary table in terminal
```

---

## 6. Prompt Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    SYSTEM PROMPT (Amara)                    │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  PERSONA                                                    │
│  "You are Amara, a warm, friendly, non-judgmental health   │
│   guide for young women aged 15–24. Speak like a           │
│   knowledgeable older sister."                              │
│                                                             │
│  GROUNDING RULE  ← most critical                           │
│  "Only answer using the information in the context.         │
│   If not in context → redirect to healthcare provider."     │
│                                                             │
│  TONE RULE                                                  │
│  "No medical jargon. Simple, everyday language.             │
│   No shaming or judging. No unsafe practices."              │
│                                                             │
│  CRISIS RULE                                                │
│  "If user mentions assault, abuse, suicidal thoughts →      │
│   always recommend immediate professional support."         │
│                                                             │
├─────────────────────────────────────────────────────────────┤
│  DYNAMIC INPUTS (injected per request)                     │
│                                                             │
│  {context}       ← top-4 retrieved chunks from FAISS       │
│  {chat_history}  ← last 6 conversation turns               │
│  {question}      ← user's current question                 │
└─────────────────────────────────────────────────────────────┘
```

---

## 7. Technology Stack

```
┌────────────────────────────────────────────────────────────────┐
│  LAYER              TECHNOLOGY              VERSION             │
├────────────────────────────────────────────────────────────────┤
│  UI                 Streamlit               1.37.0              │
│  RAG Framework      LangChain               1.3.15              │
│                     langchain-community     0.3.31              │
│                     langchain-openai        1.5.1               │
│  LLM                GPT-4o-mini             via openai 2.54.0   │
│  Embeddings         text-embedding-3-small  via openai 2.54.0   │
│  Vector Store       FAISS (local)           faiss-cpu 1.15.0    │
│  Evaluation         RAGAS                   0.4.3               │
│  Environment        python-dotenv           1.0.1               │
│  Runtime            Python                  3.11 (recommended)  │
└────────────────────────────────────────────────────────────────┘
```

---

## 8. Why RAG Over Fine-Tuning

```
                    RAG                        Fine-Tuning
                     │                              │
  ┌──────────────────┼──────────────────────────────┼───────────────┐
  │ Knowledge        │ External corpus,              │ Baked into     │
  │ source           │ retrievable & auditable       │ model weights  │
  ├──────────────────┼──────────────────────────────┼───────────────┤
  │ Updating         │ Replace/add documents         │ Retrain model  │
  │ knowledge        │ → rebuild index only          │ (expensive)    │
  ├──────────────────┼──────────────────────────────┼───────────────┤
  │ Hallucination    │ Low — constrained to          │ Higher risk —  │
  │ risk             │ retrieved context             │ model may      │
  │                  │                               │ confabulate    │
  ├──────────────────┼──────────────────────────────┼───────────────┤
  │ Auditability     │ Can show exact source         │ Cannot trace   │
  │                  │ chunks used per answer        │ answer source  │
  ├──────────────────┼──────────────────────────────┼───────────────┤
  │ Cost             │ API calls only                │ GPU training   │
  │                  │ ~$0.001 per query             │ cost upfront   │
  ├──────────────────┼──────────────────────────────┼───────────────┤
  │ Setup time       │ Hours (this PoC)              │ Days to weeks  │
  └──────────────────┴──────────────────────────────┴───────────────┘

  ✅ RAG is the right choice for a grounded, auditable, updatable
     health information product at PoC stage.
```

---

## 9. Presentation Slide Outline

Use this as your slide-by-slide guide:

```
SLIDE 1 — Use Case & Problem
  • Who: girls 15–24 in Sub-Saharan Africa
  • Problem: lack of private, accurate, non-judgmental SRH info
  • Solution: Amara — RAG chatbot grounded in curated FAQ corpus

SLIDE 2 — Demo
  • Live Streamlit demo (open app.py before the call)
  • Show: ask a question, see the answer, open source expander

SLIDE 3 — Architecture Diagram (use diagram from Section 2 above)
  • Walk through: user → UI → retriever → FAISS → LLM → response

SLIDE 4 — Key Decisions (one per bullet)
  • RAG over fine-tuning: auditable, updatable, no training cost
  • GPT-4o-mini: instruction-following quality at low cost
  • FAISS: in-process, zero infra, fast
  • Chunk at Q: boundaries: keeps answer coherent in one chunk
  • Temp=0.2: accuracy over creativity for health content
  • ConversationBufferWindowMemory k=6: follow-up support

SLIDE 5 — Prompt Engineering
  • Show the actual system prompt (Section 6 diagram above)
  • Explain Amara persona + 3 rules: grounding, tone, crisis

SLIDE 6 — Evaluation Framework (use table from README)
  • RAGAS 4 metrics + custom 4 metrics
  • Why each metric matters for THIS audience
  • Results table (run evaluate.py before the call)

SLIDE 7 — Results
  • Table of scores vs targets
  • 2 examples where Amara performed well
  • 1 example where it struggled + why

SLIDE 8 — Limitations & What's Next
  • Top 3 limitations (multilingual, static corpus, no feedback loop)
  • Top 3 next steps (multilingual, hybrid retrieval, safety layer)
```
