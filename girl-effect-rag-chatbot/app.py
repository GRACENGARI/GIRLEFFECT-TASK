"""
Streamlit Chat UI — Amara: Sexual & Reproductive Health Guide
Run: streamlit run app.py
Requires GOOGLE_API_KEY in .env — get free key at https://aistudio.google.com/app/apikey
"""

import os
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from rag_pipeline import initialise_pipeline

st.set_page_config(
    page_title="Amara – Health Guide",
    page_icon="💜",
    layout="centered",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.stApp { background-color: #fdf6ff; }
.user-bubble {
    background-color: #e8d5f5; border-radius: 18px 18px 4px 18px;
    padding: 12px 16px; margin: 6px 0 6px 15%;
    color: #2d1b47; font-size: 15px; line-height: 1.5;
}
.amara-bubble {
    background-color: #ffffff; border: 1px solid #d9b8f5;
    border-radius: 18px 18px 18px 4px; padding: 12px 16px;
    margin: 6px 15% 6px 0; color: #2d1b47; font-size: 15px; line-height: 1.5;
}
.amara-name { font-weight: 700; color: #7b2fa0; font-size: 13px; margin-bottom: 4px; }
.stTextInput > div > div > input { border-radius: 24px; border: 2px solid #b07ed6; padding: 10px 16px; }
.stButton > button { border-radius: 24px; background-color: #7b2fa0; color: white; border: none; padding: 10px 24px; font-weight: 600; }
.stButton > button:hover { background-color: #6a2589; }
.header-title { font-size: 2rem; font-weight: 800; color: #7b2fa0; text-align: center; padding-top: 20px; }
.header-subtitle { font-size: 1rem; color: #6c757d; text-align: center; margin-top: -8px; }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 💜 About Amara")
    st.markdown("""
**Amara** is your personal sexual and reproductive health guide.

She's here to answer your questions in a safe, private, and
non-judgmental space — like a knowledgeable older sister.

**Topics she can help with:**
- 🌸 Puberty & body changes
- 🩸 Periods & menstruation
- 💊 Contraception options
- 🧪 STIs & HIV
- 💑 Consent & healthy relationships
- 🤰 Pregnancy & options
- 🧠 Mental health & wellbeing
- 🏥 Accessing healthcare
    """)
    st.divider()
    st.markdown("**Need urgent help?**")
    st.markdown(
        "If you're in a crisis, please reach out to a local helpline "
        "or go to your nearest health facility."
    )
    st.divider()
    if st.button("🗑️ Clear conversation"):
        st.session_state.messages = []
        st.cache_resource.clear()
        st.rerun()

    st.markdown("<small>Powered by Gemini 1.5 Flash + FAISS RAG</small>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown('<div class="header-title">💜 Amara</div>', unsafe_allow_html=True)
st.markdown('<div class="header-subtitle">Your Sexual &amp; Reproductive Health Guide</div>', unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

# ---------------------------------------------------------------------------
# Load pipeline
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_pipeline():
    return initialise_pipeline()

if not os.getenv("GOOGLE_API_KEY"):
    st.error(
        "**GOOGLE_API_KEY not set.** "
        "Add it to your `.env` file: `GOOGLE_API_KEY=AIza...` "
        "then restart the app. "
        "Get a free key at [aistudio.google.com/app/apikey](https://aistudio.google.com/app/apikey)."
    )
    st.stop()

with st.spinner("Getting Amara ready…"):
    chain = load_pipeline()

# ---------------------------------------------------------------------------
# Welcome message
# ---------------------------------------------------------------------------
if not st.session_state.messages:
    st.session_state.messages.append({
        "role": "amara",
        "content": (
            "Hi there! I'm **Amara** 👋 — your sexual and reproductive health guide. "
            "I'm here to answer your questions honestly and without judgment. "
            "Everything you ask stays between us. 💜\n\nWhat would you like to know today?"
        ),
        "sources": [],
    })

# ---------------------------------------------------------------------------
# Render chat
# ---------------------------------------------------------------------------
for msg in st.session_state.messages:
    if msg["role"] == "user":
        st.markdown(f'<div class="user-bubble">{msg["content"]}</div>', unsafe_allow_html=True)
    else:
        st.markdown(
            f'<div class="amara-bubble"><div class="amara-name">Amara 💜</div>{msg["content"]}</div>',
            unsafe_allow_html=True,
        )
        if msg.get("sources"):
            with st.expander("📄 Source chunks retrieved", expanded=False):
                for i, doc in enumerate(msg["sources"], 1):
                    st.markdown(f"**Chunk {i}:**")
                    st.caption(doc.page_content[:400] + ("…" if len(doc.page_content) > 400 else ""))

# ---------------------------------------------------------------------------
# Input
# ---------------------------------------------------------------------------
st.markdown("<br>", unsafe_allow_html=True)

with st.form(key="chat_form", clear_on_submit=True):
    col1, col2 = st.columns([5, 1])
    with col1:
        user_input = st.text_input("message", placeholder="Ask me anything about your health…", label_visibility="collapsed")
    with col2:
        submitted = st.form_submit_button("Send 💬")

if len(st.session_state.messages) <= 1:
    st.markdown("**Try asking:**")
    suggested = [
        "What is puberty?",
        "How do I use a condom?",
        "What are STI symptoms?",
        "What if I miss my pill?",
        "What is consent?",
    ]
    cols = st.columns(len(suggested))
    for col, s in zip(cols, suggested):
        with col:
            if st.button(s, key=s, use_container_width=True):
                user_input = s
                submitted = True

# ---------------------------------------------------------------------------
# Process
# ---------------------------------------------------------------------------
if submitted and user_input.strip():
    st.session_state.messages.append({"role": "user", "content": user_input.strip(), "sources": []})
    with st.spinner("Amara is thinking…"):
        try:
            result = chain.invoke({"question": user_input.strip()})
            answer = result["answer"]
            sources = result.get("source_documents", [])
        except Exception as e:
            answer = "I'm sorry, I ran into a problem. Please try again or speak to a healthcare provider. 💜"
            sources = []
            st.error(f"Error: {e}")
    st.session_state.messages.append({"role": "amara", "content": answer, "sources": sources})
    st.rerun()
