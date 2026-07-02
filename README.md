# YouTube RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot that allows users to ask questions about any YouTube video. The application extracts the video's transcript, indexes it using vector embeddings, retrieves the most relevant transcript segments, and generates context-aware answers using the Groq Llama 3.3 70B model.

## Features

- Extracts transcripts from YouTube videos
- Semantic search using Sentence Transformers
- FAISS vector database for fast retrieval
- Retrieval-Augmented Generation (RAG) pipeline
- Groq-powered Llama 3.3 70B for answer generation
- Streamlit-based user interface
- Context-aware question answering

## Tech Stack

- Python
- Streamlit
- Groq API
- Llama 3.3 70B Versatile
- LangChain
- FAISS
- Sentence Transformers
- Hugging Face Embeddings
- YouTube Transcript API

## Project Structure

```
YT Chatbot/
│
├── app.py
├── requirements.txt
├── .env
├── .gitignore
└── README.md
```

## Installation

Clone the repository.

```bash
git clone https://github.com/granthx/RAG_yt_chatbot.git
```

Navigate to the project directory.

```bash
cd RAG_yt_chatbot
```

Create a virtual environment.

```bash
python -m venv .venv
```

Activate the virtual environment.

Windows

```bash
.venv\Scripts\activate
```

macOS/Linux

```bash
source .venv/bin/activate
```

Install the required dependencies.

```bash
pip install -r requirements.txt
```

## Environment Variables

Create a `.env` file in the project root.

```env
GROQ_API_KEY=your_groq_api_key
```

## Running the Application

```bash
streamlit run app.py
```

## How It Works

1. Enter a YouTube video ID.
2. The application fetches the video's transcript.
3. The transcript is divided into smaller chunks.
4. Sentence Transformers generate embeddings for each chunk.
5. FAISS stores the embeddings for efficient similarity search.
6. Relevant transcript chunks are retrieved based on the user's question.
7. The retrieved context is sent to Groq's Llama 3.3 70B model.
8. The model generates an answer grounded in the transcript.

## Architecture

```
YouTube Video
      │
      ▼
Transcript Extraction
      │
      ▼
Text Splitting
      │
      ▼
Sentence Transformers Embeddings
      │
      ▼
FAISS Vector Store
      │
User Question
      ▼
Retriever
      │
Relevant Context
      │
      ▼
Groq Llama 3.3 70B
      │
      ▼
Generated Answer
```

## Future Improvements

- Support YouTube URLs in addition to video IDs
- Display transcript timestamps
- Stream responses
- Multi-video knowledge base
- Chat history
- Citation of transcript chunks
- Support multilingual transcripts

## License

This project is intended for educational and learning purposes.
