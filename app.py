import streamlit as st
import os
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from utils.llm import (
    generate_answer,
    is_llm_available,
    is_qwen_available,
)
from utils.confidence import compute_confidence

load_dotenv()

CHROMA_DIR = "chroma_db"
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
RETRIEVAL_K = 3

# IMPORTANT: this must match at both index-build time and query time.
# Cosine distance requires normalized embedding vectors for the
# relevance-score math (1 - cosine_distance) to be valid.
COLLECTION_METADATA = {"hnsw:space": "cosine"}

# Page Title
st.set_page_config(
    page_title="Turf Booking Knowledge Assistant",
    page_icon="📚",
    layout="wide"
)

# ---------------- Cached resources ----------------
# Cache the embedding model so it isn't reloaded on every rerun / question,
# and so `embeddings` is always available even if the user asks a question
# without re-uploading a PDF in the current session.
#
# FIX: normalize_embeddings=True is required so that the cosine-distance
# relevance formula Chroma/LangChain uses internally produces valid,
# non-negative, interpretable scores in the 0-1 range.


@st.cache_resource
def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name=EMBED_MODEL_NAME,
        encode_kwargs={"normalize_embeddings": True}
    )


embeddings = get_embeddings()

# ---------------- Company Logo ----------------
st.image("tachyon_logo.jpeg", width=180)

# ---------------- Sidebar ----------------
st.sidebar.title("📚 About Project")

st.sidebar.markdown("""
### Turf Booking Knowledge Assistant

This application allows users to:

- 📄 Upload a Turf Booking PDF
- ✂️ Split the document into chunks
- 🧠 Generate embeddings
- 💾 Store embeddings in ChromaDB
- ❓ Ask questions about the document
- 🔍 Retrieve top-3 relevant chunks via semantic search
- 🤖 Generate a synthesized answer using an Open Source LLM

---
### 🛠 Technologies Used

- Streamlit
- LangChain
- PyPDFLoader
- Hugging Face Embeddings
- ChromaDB
- Groq (Cloud LLM)
- Qwen via Ollama (Local LLM)

---
### 📌 Instructions

1. Upload a Turf Booking PDF.
2. Wait until processing is complete.
3. Select the LLM (Groq or Qwen).
4. Enter your question.
5. Click **Ask** to retrieve information.
""")

# ---------------- LLM Selection ----------------
llm_provider = st.sidebar.selectbox(
    "🤖 Select LLM",
    ["Groq", "Qwen"]
)

# ---------------- LLM Status ----------------
if llm_provider == "Groq":
    if not is_llm_available():
        st.sidebar.warning(
            "⚠️ GROQ_API_KEY not found.\n\n"
            "Please configure your Groq API Key."
        )

elif llm_provider == "Qwen":
    if not is_qwen_available():
        st.sidebar.warning(
            "⚠️ Qwen (Ollama) is not running.\n\n"
            "Please start Ollama first."
        )

if not is_llm_available():
    st.sidebar.warning(
        "⚠️ GROQ_API_KEY not set. The app will fall back to showing the "
        "raw retrieved chunk instead of an LLM-generated answer.\n\n"
        "Get a free key at console.groq.com and set it as an environment "
        "variable or in a `.env` file."
    )

# ---------------- Main Page ----------------

st.title("📚 Turf Booking Knowledge Assistant")

st.markdown("""
### AI-Powered PDF Question Answering System

Upload a Turf Booking PDF, process it using **RAG (Retrieval-Augmented Generation)**,
and ask questions to retrieve relevant information from the document.
""")

st.divider()

# Upload PDF(s)
uploaded_files = st.file_uploader(
    "Upload Turf Booking PDF(s)",
    type=["pdf"],
    accept_multiple_files=True
)

# Initialize chat history
if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []

# Track whether a vector DB exists for this session (either just built,
# or already persisted on disk from a previous run).
if "db_ready" not in st.session_state:
    st.session_state["db_ready"] = os.path.isdir(CHROMA_DIR) and bool(os.listdir(CHROMA_DIR))

if uploaded_files:

    with st.spinner("📄 Processing PDF(s)... Please wait..."):

        os.makedirs("uploads", exist_ok=True)

        all_chunks = []
        total_pages = 0
        total_size = 0

        for uploaded_file in uploaded_files:

            file_path = os.path.join(
                "uploads",
                uploaded_file.name
            )

            with open(file_path, "wb") as f:
                f.write(uploaded_file.getbuffer())

            loader = PyPDFLoader(file_path)
            documents = loader.load()

            total_pages += len(documents)
            total_size += uploaded_file.size

            # Chunking strategy:
            # - chunk_size=500 keeps a rule and its conditions/exceptions
            #   together in most cases.
            # - chunk_overlap=100 preserves context continuity at boundaries.
            # - Explicit separators prefer paragraph/sentence boundaries
            #   over arbitrary character cuts.
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=500,
                chunk_overlap=100,
                separators=["\n\n", "\n", ". ", " ", ""]
            )

            chunks = text_splitter.split_documents(documents)

            all_chunks.extend(chunks)

        # FIX: collection_metadata explicitly sets cosine distance for the
        # HNSW index. This must be set at creation time — Chroma bakes the
        # distance metric into the collection and it cannot be changed
        # later by just re-instantiating Chroma() at query time.
        vector_db = Chroma.from_documents(
            documents=all_chunks,
            embedding=embeddings,
            persist_directory=CHROMA_DIR,
            collection_metadata=COLLECTION_METADATA
        )

        st.session_state["db_ready"] = True

    st.success("✅ All PDF files uploaded successfully!")

    st.write("### Uploaded Files")

    for uploaded_file in uploaded_files:
        st.write(f"📄 {uploaded_file.name}")

    st.write(f"📂 Total Files: {len(uploaded_files)}")
    st.write(f"📏 Total Size: {round(total_size / 1024, 2)} KB")
    st.write(f"📃 Total Pages: {total_pages}")
    st.write(f"📦 Total Chunks: {len(all_chunks)}")

    st.success("✅ Embedding model loaded successfully.")
    st.success("✅ Documents saved to ChromaDB successfully.")

# Question Box
question = st.text_input(
    "Ask a question about the document"
)

# Ask Button
if st.button("Ask"):

    if not st.session_state["db_ready"]:
        st.warning("Please upload at least one PDF first.")

    elif question.strip() == "":
        st.warning("Please enter a question.")

    else:
        # Load existing ChromaDB (embeddings is always available now via
        # st.cache_resource, so this works even without a fresh upload).
        #
        # FIX: collection_metadata must match what was used at creation
        # time. Passing it here again is harmless if the collection
        # already exists, but keeps behavior consistent if this is ever
        # the first call to create the collection.
        vector_db = Chroma(
            persist_directory=CHROMA_DIR,
            embedding_function=embeddings,
            collection_metadata=COLLECTION_METADATA
        )

        # Retrieve top-3 relevant chunks with relevance scores
        results = vector_db.similarity_search_with_relevance_scores(
            question,
            k=RETRIEVAL_K
        )

        confidence = compute_confidence(results)

        if confidence["level"] == "not_found":
            st.error("❌ Information Not Found")

            st.info("""
We couldn't find a relevant answer in the uploaded PDF.

Try the following:
- Ask your question using different words.
- Use keywords available in the PDF.
- Make sure the uploaded PDF contains the required information.
""")

        else:
            top_chunks = [doc for doc, _ in results]

            # Generate the final answer using the Open Source LLM over the
            # top-3 retrieved chunks, instead of just showing chunk #1 raw.
            llm_result = generate_answer(
    question=question,
    chunks=top_chunks,
    provider=llm_provider,
)

            best_doc = top_chunks[0]
            page_number = best_doc.metadata.get("page", 0) + 1

            with st.container(border=True):

                st.subheader("🤖 AI Answer")

                st.markdown(llm_result["answer"])

                if not llm_result["used_llm"]:
                    with st.expander("📄 Most relevant retrieved chunk"):
                        st.write(best_doc.page_content)

                # Display Confidence Score
                pct = confidence["confidence_pct"]
                if confidence["level"] == "high":
                    st.success(f"🟢 Confidence Score: {pct}%")
                elif confidence["level"] == "medium":
                    st.warning(f"🟡 Confidence Score: {pct}%")
                else:
                    st.error(f"🔴 Confidence Score: {pct}%")

                with st.expander("ℹ️ How is this score calculated?"):
                    st.markdown(f"""
This score is the **average semantic relevance** across the top **{RETRIEVAL_K}**
retrieved chunks (cosine similarity between your question and each chunk's
embedding, from ChromaDB).

- Top single-chunk score: `{round(confidence['top_score'] * 100, 2)}%`
- Average across top {RETRIEVAL_K}: `{pct}%`

It reflects how closely the retrieved *content* matches your question,
not a guarantee that the generated answer is factually perfect - always
cross-check important details (e.g. cancellation deadlines, fees) against
the source document.
""")

                # Display source pages for all retrieved chunks
                pages = sorted({d.metadata.get("page", 0) + 1 for d in top_chunks})
                st.caption(f"📄 Source Page(s): {', '.join(map(str, pages))}")

            # Save Chat History
            st.session_state["chat_history"].append({
                "question": question,
                "answer": llm_result["answer"],
                "page": ", ".join(map(str, pages)),
                "confidence": pct
            })

# Clear Chat Button
if st.button("🗑️ Clear Chat"):
    st.session_state["chat_history"] = []
    st.success("Chat history cleared successfully!")

# ---------------- Chat History ----------------

if st.session_state["chat_history"]:

    st.divider()
    st.subheader("💬 Chat History")

    for i, chat in enumerate(st.session_state["chat_history"], start=1):

        with st.expander(f"Question {i}: {chat['question']}"):

            st.write(chat["answer"])
            st.caption(f"📄 Source Page(s): {chat['page']} | Confidence: {chat['confidence']}%")

    # ---------------- Download Chat History ----------------

    chat_text = ""

    for chat in st.session_state["chat_history"]:
        chat_text += f"Question: {chat['question']}\n"
        chat_text += f"Answer: {chat['answer']}\n"
        chat_text += f"Source Page(s): {chat['page']}\n"
        chat_text += f"Confidence: {chat['confidence']}%\n"
        chat_text += "-" * 60 + "\n"

    st.download_button(
        label="📥 Download Chat History",
        data=chat_text,
        file_name="chat_history.txt",
        mime="text/plain"
    )

    st.divider()

st.markdown("""
<div style='text-align: center; color: gray; font-size: 14px;'>

Developed by <b>Sai Tejaswini</b><br><br>

📚 Turf Booking Knowledge Assistant<br>

Built with ❤️ using Streamlit • LangChain • Hugging Face • ChromaDB • Groq (Llama 3)

</div>
""", unsafe_allow_html=True)