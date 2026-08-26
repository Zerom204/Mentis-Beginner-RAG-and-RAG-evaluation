import streamlit as st
from ingest import DocumentIngestor
from vector_store import add_documents_to_db
from rag_pipeline import answer_query, DEFAULT_MODEL

# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="Local NotebookLM",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Local AI Study Assistant")

# ==========================================
# SESSION STATE
# ==========================================

if "messages" not in st.session_state:
    st.session_state.messages = []

# Stores chunks created during the latest ingestion
if "ingested_chunks" not in st.session_state:
    st.session_state.ingested_chunks = []

# Stores the chunks retrieved for the latest question
if "retrieved_chunks" not in st.session_state:
    st.session_state.retrieved_chunks = []

# Stores metadata of retrieved chunks
if "retrieved_sources" not in st.session_state:
    st.session_state.retrieved_sources = []


# ==========================================
# HELPER FUNCTION
# ==========================================

def get_document_text(doc):
    """
    Extract text from a LangChain Document.
    """
    if hasattr(doc, "page_content"):
        return doc.page_content

    if isinstance(doc, dict):
        return doc.get("page_content", str(doc))

    return str(doc)


def get_document_metadata(doc):
    """
    Extract metadata from a LangChain Document.
    """
    if hasattr(doc, "metadata"):
        return doc.metadata

    if isinstance(doc, dict):
        return doc.get("metadata", {})

    return {}


# ==========================================
# SIDEBAR: SOURCE INGESTION
# ==========================================

with st.sidebar:

    st.header("1. Add Sources")

    st.write("Paste a YouTube Video or Playlist link:")

    youtube_url = st.text_input(
        "YouTube URL",
        placeholder="https://youtube.com/..."
    )

    if st.button("Process & Add to Database"):

        if youtube_url.strip():

            with st.spinner(
                "Downloading transcripts and creating chunks..."
            ):

                try:

                    ingestor = DocumentIngestor()

                    # --------------------------------------
                    # STEP 1: INGEST + CHUNK
                    # --------------------------------------

                    docs = ingestor.ingest_youtube(youtube_url)

                    if docs:

                        # Save chunks to session state
                        st.session_state.ingested_chunks = docs

                        # --------------------------------------
                        # STEP 2: SAVE TO CHROMADB
                        # --------------------------------------

                        chunks_added = add_documents_to_db(docs)

                        st.success(
                            f"Success! Added {chunks_added} chunks "
                            f"to the database."
                        )

                    else:

                        st.session_state.ingested_chunks = []

                        st.error(
                            "Could not find any transcripts "
                            "for that link."
                        )

                except Exception as e:

                    st.error(f"Error while processing source: {e}")

        else:

            st.warning("Please enter a URL first.")


# ==========================================
# MAIN PAGE
# ==========================================

st.header("2. Ask Your Lectures")

st.caption(
    f"Currently using local model: `{DEFAULT_MODEL}`"
)


# ==========================================
# CHUNK INSPECTION
# ==========================================

if st.session_state.ingested_chunks:

    st.subheader("📦 Document Chunking")

    st.write(
        f"Total chunks created: "
        f"**{len(st.session_state.ingested_chunks)}**"
    )

    with st.expander(
        "🔍 View all chunks created during ingestion",
        expanded=False
    ):

        for i, doc in enumerate(
            st.session_state.ingested_chunks,
            start=1
        ):

            text = get_document_text(doc)
            metadata = get_document_metadata(doc)

            title = metadata.get(
                "title",
                metadata.get("source", "Unknown Source")
            )

            st.markdown(
                f"### Chunk {i}"
            )

            st.caption(
                f"Source: {title}"
            )

            # Show metadata
            if metadata:

                with st.expander(
                    f"Metadata - Chunk {i}",
                    expanded=False
                ):

                    st.json(metadata)

            # Show actual chunk
            st.text_area(
                f"Chunk {i} content",
                text,
                height=180,
                key=f"ingested_chunk_{i}"
            )

            st.divider()


# ==========================================
# CHAT HISTORY
# ==========================================

for msg in st.session_state.messages:

    with st.chat_message(msg["role"]):

        st.markdown(msg["content"])


# ==========================================
# USER QUESTION
# ==========================================

if prompt := st.chat_input(
    "Ask a question about your videos..."
):

    # --------------------------------------
    # USER MESSAGE
    # --------------------------------------

    st.session_state.messages.append(
        {
            "role": "user",
            "content": prompt
        }
    )

    with st.chat_message("user"):

        st.markdown(prompt)


    # --------------------------------------
    # RAG PIPELINE
    # --------------------------------------

    with st.chat_message("assistant"):

        with st.spinner(
            "Searching database and thinking..."
        ):

            try:

                # ==================================
                # CALL RAG PIPELINE
                # ==================================

                result = answer_query(
                    prompt,
                    model_name=DEFAULT_MODEL
                )

                answer = result["answer"]

                sources = result.get(
                    "sources",
                    []
                )

                context_texts = result.get(
                    "context_texts",
                    []
                )


                # ==================================
                # SAVE RETRIEVED CHUNKS
                # ==================================

                st.session_state.retrieved_chunks = (
                    context_texts
                )

                st.session_state.retrieved_sources = (
                    sources
                )


                # ==================================
                # DISPLAY ANSWER
                # ==================================

                st.markdown("### 🤖 Answer")

                st.markdown(answer)


                # ==================================
                # SOURCES
                # ==================================

                st.markdown("### 🔗 Sources")

                if not sources:

                    st.write(
                        "No specific source chunks retrieved."
                    )

                else:

                    seen_sources = set()

                    for meta in sources:

                        title = meta.get(
                            "title",
                            "Unknown Title"
                        )

                        url = meta.get(
                            "source",
                            "#"
                        )

                        source_key = f"{title}|{url}"

                        if source_key not in seen_sources:

                            st.markdown(
                                f"- [{title}]({url})"
                            )

                            seen_sources.add(
                                source_key
                            )


                # ==================================
                # RETRIEVED CHUNKS
                # ==================================

                st.markdown(
                    "### 🔎 Retrieved Context"
                )

                st.caption(
                    f"{len(context_texts)} chunks were "
                    f"retrieved and provided to the LLM."
                )


                if context_texts:

                    for i, context in enumerate(
                        context_texts,
                        start=1
                    ):

                        with st.expander(
                            f"📄 Retrieved Chunk {i}",
                            expanded=False
                        ):

                            st.write(context)

                            # Try to show matching metadata
                            if (
                                i <= len(sources)
                                and sources[i - 1]
                            ):

                                source_meta = (
                                    sources[i - 1]
                                )

                                st.caption(
                                    "Metadata"
                                )

                                st.json(
                                    source_meta
                                )

                else:

                    st.warning(
                        "The retriever did not return "
                        "any context chunks."
                    )


                # ==================================
                # DEBUG INFORMATION
                # ==================================

                with st.expander(
                    "🛠️ RAG Debug Information",
                    expanded=False
                ):

                    st.write(
                        "**Question:**"
                    )

                    st.code(prompt)

                    st.write(
                        "**Model:**"
                    )

                    st.code(DEFAULT_MODEL)

                    st.write(
                        "**Number of retrieved chunks:**"
                    )

                    st.code(str(len(context_texts)))

                    st.write(
                        "**Number of source metadata entries:**"
                    )

                    st.code(str(len(sources)))


                # ==================================
                # SAVE ASSISTANT RESPONSE
                # ==================================

                response_text = answer

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": response_text
                    }
                )


            except Exception as e:

                st.error(
                    f"Error while generating answer: {e}"
                )