import os
from dotenv import load_dotenv
import streamlit as st
from groq import Groq

from youtube_transcript_api import YouTubeTranscriptApi
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS




load_dotenv()

groq_api_key = os.getenv("GROQ_API_KEY")

if not groq_api_key:
    st.error("GROQ_API_KEY not found in .env file")
    st.stop()

client = Groq(api_key=groq_api_key)




st.set_page_config(
    page_title="YouTube Chatbot",
    page_icon="🎥",
    layout="wide"
)

st.title("🎥 YouTube Chatbot")
st.write("Whats your mind saying? Tell me")



video_id = st.text_input(
    "Enter the YouTube Video ID",
    placeholder="e.g. SwQhKFMxmDY"
)




if st.button("Load Video"):

    if not video_id:
        st.warning("Please enter a YouTube Video ID.")
    else:

        with st.spinner("my brain is braining!!"):

            try:

                transcript = YouTubeTranscriptApi().fetch(video_id)

                transcript_text = " ".join(
                    chunk.text for chunk in transcript
                )

                document = Document(
                    page_content=transcript_text
                )

                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=1000,
                    chunk_overlap=200
                )

                docs = splitter.split_documents([document])

                embeddings = HuggingFaceEmbeddings(
                    model_name="sentence-transformers/all-MiniLM-L6-v2"
                )

                vectorstore = FAISS.from_documents(
                    docs,
                    embeddings
                )

                st.session_state.retriever = vectorstore.as_retriever(
                    search_kwargs={"k": 4}
                )

                st.success("✅ Video loaded successfully!")

            except Exception as e:
                st.error(f"Error loading video: {str(e)}")




question = st.text_input(
    "So... what are we investigating today?",
    placeholder="Summarize the video"
)




if question:

    if "retriever" not in st.session_state:
        st.warning("⚠️ Please load a video first.")
        st.stop()

    with st.spinner("Searching transcript..."):

        docs = st.session_state.retriever.invoke(question)

        context = "\n\n".join(
            doc.page_content
            for doc in docs
        )

    prompt = f"""
You are a helpful AI assistant.

Answer ONLY using the provided transcript context.

If the answer cannot be found in the context, reply exactly:

I could not find that information in the video.

Transcript Context:
{context}

Question:
{question}

Answer:
"""

    with st.spinner("Generating answer..."):

        try:

            response = client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[
                    {
                        "role": "system",
                        "content": "You answer questions only from the provided transcript."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=0.3,
                max_tokens=1024
            )

            answer = response.choices[0].message.content

            st.subheader("Answer")
            st.write(answer)

        except Exception as e:
            st.error(f"Generation Error: {str(e)}")