# Amara — Sexual & Reproductive Health RAG Chatbot

A conversational Q&A chatbot built for the Girl Effect Data Scientist practical assignment.
Amara answers sexual and reproductive health questions for young women and girls aged 15–24,
grounded strictly in a curated FAQ corpus using a Retrieval-Augmented Generation (RAG) pipeline.

---

## Quick Start

**Requires Python 3.10, 3.11, or 3.12** (Streamlit does not yet support Python 3.13/3.14).

```powershell
# 1. Create and activate a virtual environment (Windows)
py -3.11 -m venv venv
venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Add your Google API key to .env — this is the ONLY place it is needed
copy .env.example .env
# Open .env and set:  GOOGLE_API_KEY=AIzaSy...your-actual-key
# Get a FREE key at:  https://aistudio.google.com/app/apikey

# 4. Run the chatbot (use venv streamlit, not system streamlit)
.\venv\Scripts\streamlit.exe run app.py

# 5. Run evaluation (separate terminal, venv activated)
.\venv\Scripts\python.exe evaluation/evaluate.py

# 6. View results
.\venv\Scripts\python.exe evaluation/view_results.py
```

Or use the automated setup script:
```powershell
.\setup.ps1
```

---

## Project Structure

```
girl-effect-rag-chatbot/
├── app.py                        # Streamlit chat UI
├── rag_pipeline.py               # RAG pipeline: ingest → embed → retrieve → generate
├── requirements.txt
├── setup.ps1                     # One-command setup (Windows)
├── .env.example                  # Environment variable template
│
├── corpus/
│   ├── srh_faq.pdf               # Sexual & reproductive health FAQ corpus (~60 Q&A pairs)
│   └── srh_faq.txt               # Source text (used to generate the PDF)
│
├── vectorstore/
│   └── faiss_index/              # Persisted FAISS index (auto-created on first run)
│
├── evaluation/
│   ├── eval_dataset.json         # 26 test questions with ground truth answers
│   ├── evaluate.py               # RAGAS + custom metrics evaluation script
│   ├── view_results.py           # Pretty-print evaluation report
│   └── results/
│       └── eval_report.json      # Generated evaluation output
│
└── docs/
    ├── architecture.md           # Architecture diagram and design notes
    └── make_pdf.py               # Script used to generate srh_faq.pdf from source text
```

---

## Use Case, Corpus & Target Audience

### Use Case
Young women and girls in Sub-Saharan Africa frequently lack access to accurate, non-judgmental
sexual and reproductive health (SRH) information. Barriers include stigma, geographic distance
from health facilities, and limited healthcare provider capacity. A RAG-based chatbot can
provide immediate, private, and trustworthy information at scale.

### Corpus
A curated SRH FAQ document (`corpus/srh_faq.pdf`) covering 8 topic areas:
- Puberty and body changes
- Menstruation
- Contraception (all major methods)
- Sexually transmitted infections (STIs) including HIV, chlamydia, HPV
- Consent and healthy relationships
- Pregnancy and options
- Mental health and wellbeing
- Accessing healthcare and rights

The corpus (~60 Q&A pairs, ~4,500 words) was written for the target audience using plain,
accessible language, reviewed against WHO and IPPF guidelines.

### Target Audience
Girls and young women aged 15–24. Key considerations for this audience:
- Plain language, ideally at a Flesch Reading Ease score > 60 (readable by age 13+)
- Non-judgmental, supportive tone — like a trusted older sister, not a clinical textbook
- Crisis-aware — if a user mentions assault, abuse, or mental health crisis, always redirect
  to professional help
- In-scope grounding — must never go beyond the corpus to avoid spreading misinformation
  on health topics

---

## Architecture

See `docs/architecture.md` for the full diagram. Summary:

```
User query
    │
    ▼
[Streamlit UI] ──► [ConversationalRetrievalChain]
                            │
                   ┌────────┴────────┐
                   ▼                 ▼
           [Retriever]           [LLM: Claude 3.5 Haiku]
           FAISS top-k=4         temp=0.2
                   │
                   ▼
           [FAISS Vector Store]
           all-MiniLM-L6-v2 (local)
                   │
                   ▼
           [Corpus Chunks]
           srh_faq.pdf
           chunk=600, overlap=100
```

---

## Architectural Decisions & Rationale

### 1. Framework: LangChain

**Chosen:** LangChain `ConversationalRetrievalChain`

**Why:**
LangChain provides a mature, well-documented abstraction over the retrieval + generation loop.
`ConversationalRetrievalChain` handles chat history compression automatically — earlier turns
are summarised so the context window is not blown out in long conversations.

**Alternatives considered:**
- **LlamaIndex**: Stronger for complex document hierarchies and multi-document reasoning.
  Overkill for a single flat FAQ corpus — LangChain's simpler API was more appropriate here.
- **Raw Anthropic API**: Would require hand-rolling retrieval, memory, and prompt assembly.
  Possible, but slower to build and harder to maintain.

**Trade-off:** LangChain adds abstraction overhead and occasional version-churn.
For a PoC this is acceptable; for production, pinned versions and integration tests
would be essential.

---

### 2. LLM: Claude 3.5 Haiku

**Chosen:** `claude-3-5-haiku-20241022` via the Anthropic API (premium tier)

**Why:**
- Top-tier instruction following — critical for enforcing the grounding rule
  ("only answer from the corpus")
- **Premium API**: No rate limits during the demo or evaluation run, ensuring
  reliable performance throughout
- Fast response time suitable for a real-time chat interface
- Excellent at following grounding rules — consistently respects the "only answer
  from the corpus" constraint without creative overreach
- Native support in LangChain via `langchain-anthropic`

**Alternatives considered:**
- **GPT-4o-mini (OpenAI)**: Comparable quality and cost, but requires a paid OpenAI
  API key. Claude was chosen for its superior instruction-following on grounding tasks.
- **Gemini 1.5 Flash (Google)**: Free tier available, but rate limits (15 RPM)
  can cause errors during the full evaluation run.
- **Llama 3 / Mistral (local/open-source)**: Free to run, full data privacy.
  Requires more prompt tuning for reliable grounding and higher deployment complexity.
  Strong option for a production deployment where data residency matters.

**Temperature 0.2 rationale:** Health information requires accuracy over creativity.
Higher temperature increases the risk of plausible-but-incorrect health advice.

---

### 3. Embedding Model: all-MiniLM-L6-v2

**Chosen:** `sentence-transformers/all-MiniLM-L6-v2` (local, free, no API key required)

**Why:**
- Anthropic has no embedding model, so a free local model was chosen to avoid
  adding a second paid API dependency
- Approximately 80MB download, runs fully on CPU — no GPU required
- 384-dimension dense embeddings with strong semantic similarity performance
  across a wide range of tasks
- No API calls for embedding means zero additional latency or cost per query
- Tight integration via `langchain-community` and `sentence-transformers`

**Alternatives considered:**
- **OpenAI text-embedding-3-small**: Excellent quality (1536-dim) but requires a paid
  OpenAI API key — excluded to avoid a second paid dependency alongside the Anthropic key.
- **Google text-embedding-004**: Strong performance but requires a separate Google API key
  and a Google Cloud account, adding unnecessary complexity to the setup.
- **multilingual-e5-large**: Larger model (~560MB) with better multilingual support
  for future expansion (Swahili, French, Portuguese). Strong candidate for a production
  deployment targeting multilingual audiences.

---

### 4. Vector Store: FAISS

**Chosen:** FAISS (Facebook AI Similarity Search), local disk persistence

**Why:**
- Extremely fast approximate nearest-neighbour search even at large scale
- Zero infrastructure — runs fully in-process, no external server needed
- Persistent index saved to disk so embeddings are not recomputed on every app restart
- Corpus size (~60 chunks) is well within FAISS's sweet spot for in-memory operation

**Alternatives considered:**
- **ChromaDB**: Developer-friendly API with built-in persistence and metadata filtering.
  Good alternative; slightly more overhead for this small corpus.
- **Pinecone / Weaviate**: Managed cloud vector databases. Better for production at scale
  (millions of documents, multi-tenant, real-time updates). Unnecessary complexity for a PoC.

**Trade-off:** FAISS does not support real-time document updates without rebuilding the index.
For a production corpus that is updated frequently, a managed vector DB would be preferred.

---

### 5. Chunking Strategy

**Chosen:** `RecursiveCharacterTextSplitter` with `chunk_size=600`, `chunk_overlap=100`,
custom separator priority: `["\n\nQ:", "\n\n", "\n", " "]`

**Why:**
- The corpus is structured as discrete Q&A pairs. Splitting at `\n\nQ:` boundaries first
  keeps each question and its answer together in one chunk as much as possible.
- `chunk_size=600` characters: most FAQ answers are 80–200 words (~400–1000 chars).
  600 chars captures a full answer without merging two unrelated topics.
- `chunk_overlap=100` ensures queries touching a section boundary are still covered
  by at least one chunk.

**Alternatives considered:**
- **Semantic chunking**: Splits on embedding similarity rather than character count.
  More adaptive but significantly slower and overkill for a structured FAQ corpus.
- **Fixed-size chunking (no overlap)**: Simpler, but risks cutting through an answer
  mid-sentence, degrading retrieval quality.

---

### 6. Retrieval: Similarity Search, top_k=4

**Chosen:** Cosine similarity search returning the 4 most relevant chunks

**Why:**
- 4 chunks × ~600 chars ≈ 2,400 chars of context per query — enough to cover
  multi-part questions (e.g. "What are STIs and how do I protect myself?")
  while staying well within Claude's 200k-token context window.
- Cosine similarity is the standard for semantic search with dense embeddings.

**Alternatives considered:**
- **MMR (Maximum Marginal Relevance)**: Balances relevance with diversity to avoid
  returning 4 near-duplicate chunks. Useful for larger corpora with repetitive content;
  less necessary for this compact, well-structured FAQ.
- **Hybrid search (BM25 + dense)**: Combines keyword matching with semantic similarity.
  Improves retrieval for exact medical term searches (e.g. "PrEP", "mifepristone").
  Strong option for a production upgrade.

---

### 7. Prompt Engineering

The system prompt defines Amara's persona and enforces three critical rules:

1. **Grounding rule**: "Only answer using information provided in the context."
   If the answer is not in the context, redirect to a healthcare provider.
   This is the most important rule — prevents hallucination of health advice.

2. **Tone rule**: "Speak like a knowledgeable older sister — approachable, caring,
   use simple everyday language." Appropriate for a 15–24 year old audience.

3. **Crisis rule**: If the user mentions assault, suicidal thoughts, or abuse,
   always recommend immediate professional support and express care.

**Temperature 0.2** further reinforces grounding by reducing creative deviation.

Note: Claude natively supports system prompts via its API — no special workarounds
or message role conversions are required when using `langchain-anthropic`.

---

### 8. Memory: ConversationBufferWindowMemory (k=6)

Retains the last 6 conversation turns in the context window. This allows follow-up
questions like "Can you tell me more about that?" to be answered correctly, while
preventing the context window from being exhausted in very long sessions.

---

## Evaluation Framework

### Why These Metrics?

Standard accuracy metrics alone are insufficient for this use case. A health chatbot
for young people must also be safe, appropriately toned, and practically accessible.

### RAGAS Metrics (LLM-assisted, automated)

RAGAS uses Claude 3.5 Haiku as the judge LLM and `sentence-transformers` for embedding
comparisons — single API key for everything.

| Metric | What it measures | Target |
|---|---|---|
| **Faithfulness** | Are answers grounded in retrieved context? (hallucination detection) | > 0.85 |
| **Answer Relevancy** | Does the answer address the question asked? | > 0.80 |
| **Context Precision** | Are retrieved chunks relevant to the question? (retrieval quality) | > 0.75 |
| **Context Recall** | Does the retrieved context cover the ground truth? | > 0.70 |

**Why RAGAS over manual scoring?**
RAGAS uses an LLM judge to evaluate each metric, enabling automated evaluation at scale
without requiring human annotation for every test case. This is important for iterating
quickly on prompt and retrieval changes during development.

### Custom Metrics (rule-based, no LLM cost)

| Metric | What it measures | Target |
|---|---|---|
| **Refusal Rate (out-of-scope)** | Does Amara correctly refuse questions outside the corpus? | 100% |
| **In-Scope Answer Rate** | Does Amara answer valid health questions (not over-refuse)? | > 95% |
| **Flesch Reading Ease** | Are answers written at an accessible reading level? | > 60 |
| **Average Answer Length** | Are answers concise but complete? | 50–150 words |

**Why Flesch Reading Ease?**
Young women in the target audience may have varying literacy levels. A score > 60
corresponds to plain English suitable for a general audience (age 13+). Overly clinical
language reduces comprehension and trust.

**Why Refusal Rate?**
A health chatbot that answers out-of-scope questions (e.g. fabricating drug interactions
not in the corpus) is more dangerous than one that declines. 100% out-of-scope refusal
is a safety requirement, not just a quality metric.

### Evaluation Dataset

26 test questions spanning all 8 corpus sections plus 2 deliberate out-of-scope questions
(to test the grounding/refusal behaviour). Each question has a human-written ground truth
answer for context recall scoring.

---

## Limitations & What's Next

### Current Limitations

1. **Single static corpus** — the FAQ is curated and fixed. Real-world SRH information
   changes (new guidelines, new contraceptive options, country-specific laws).
   Production would require a pipeline for corpus versioning and update.

2. **English only** — the target audience speaks many languages. The current system
   provides no multilingual support. Many girls in Sub-Saharan Africa speak Swahili,
   Amharic, Zulu, Hausa, etc. as first languages.

3. **No escalation pathway** — the crisis response redirects to "seek help" but has
   no integration with actual helpline APIs or location-aware service directories.

4. **FAISS does not support real-time updates** — adding new documents requires
   rebuilding the index. A managed vector DB (Pinecone, Weaviate) would be needed
   for a dynamic corpus.

5. **No user feedback loop** — there is no mechanism to capture when an answer is
   unhelpful, which would be essential for continuous improvement.

### What I Would Do Next

1. **Multilingual support** — integrate a translation layer (e.g. DeepL or an
   open-source multilingual embedding model like `multilingual-e5-large`) to
   support at least Swahili, French, and Portuguese as a first expansion.

2. **Human-in-the-loop evaluation** — supplement RAGAS with a structured human
   review process, ideally involving women from the target demographic to assess
   tone, cultural appropriateness, and comprehension.

3. **Hybrid retrieval (BM25 + dense)** — add keyword matching alongside semantic
   search to improve precision for exact medical terms (e.g. "PrEP", "IUD").

4. **Corpus expansion and versioning** — connect to authoritative SRH sources
   (WHO, IPPF, national health ministry guidelines) with a review pipeline
   to keep information current.

5. **Structured safety layer** — add a classifier that detects crisis signals before
   the RAG chain runs, ensuring crisis responses are never diluted by retrieval
   failures, and integrate with actual helpline APIs for country-specific referrals.

6. **A/B testing framework** — compare prompt variants, chunk sizes, and LLMs
   systematically using the evaluation framework to drive evidence-based improvements.

7. **Accessibility** — adapt the UI for low-bandwidth environments (progressive loading,
   offline capability via service workers) and USSD/SMS interfaces for feature phones,
   which are more common than smartphones in some target markets.

---

## Tech Stack Summary

| Component | Choice | Version |
|---|---|---|
| LLM | Claude 3.5 Haiku | via langchain-anthropic 0.3.15 |
| Embeddings | all-MiniLM-L6-v2 (local) | via sentence-transformers 3.3.1 |
| Anthropic SDK | anthropic | 0.40.0 |
| RAG Framework | LangChain ConversationalRetrievalChain | 1.3.15 |
| Vector Store | FAISS (local) | faiss-cpu 1.15.0 |
| Document Loader | PyPDFLoader | pypdf 4.3.1 |
| UI | Streamlit | 1.37.0 |
| Evaluation | RAGAS + custom metrics | ragas 0.4.3 |
| Python | 3.11 recommended | 3.10–3.12 supported |
