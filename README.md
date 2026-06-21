# Document Q&A Bot (RAG)

A command-line (and optional web) chatbot that answers questions about your
own PDF, DOCX, and TXT files using Retrieval-Augmented Generation (RAG). It
retrieves the most relevant passages from your documents, hands them to
Google's Gemini model as grounding context, and returns an answer with
source + page citations — instead of relying on the model's general
training knowledge, which would risk hallucination.

## How it works

```
 Custom Documents (PDF/DOCX/TXT)
            |
            v
   Extract text + page metadata
            |
            v
   Recursive chunking (with overlap)
            |
            v
   Embed chunks --> ChromaDB (persisted to disk)
            |
            v
User question --> embed --> similarity search --> top-k chunks
            |
            v
   Grounded prompt (context + strict instructions)
            |
            v
        Gemini LLM
            |
            v
   Answer + (source, page) citations
```

## Project structure

```
document-qa-bot/
├── .env.example        # template for your API key
├── .gitignore
├── README.md
├── requirements.txt
├── data/                # put your source documents here
├── db/                  # ChromaDB persists its index here (created by ingest.py)
├── src/
│   ├── config.py        # all constants (chunk size, model names, paths)
│   ├── ingest.py         # extraction + chunking + embedding + indexing
│   ├── query.py          # retrieval + grounded prompt + generation
│   └── main.py           # interactive CLI
└── streamlit_app.py      # optional bonus web UI
```

## Setup

1. **Create and activate a virtual environment** (from the project root):

   ```bash
   python -m venv venv
   # macOS/Linux
   source venv/bin/activate
   # Windows
   venv\Scripts\activate
   ```

2. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

3. **Get a Gemini API key** from Google AI Studio, then create your `.env`
   file:

   ```bash
   cp .env.example .env
   ```

   Open `.env` and replace `your_api_key_here` with your real key.

4. **Add your documents** to the `data/` folder (4-5 files: at least one PDF,
   plus DOCX/TXT as you like). See `data/README.md`.

## Usage

1. **Index your documents** (run once, and again whenever `data/` changes):

   ```bash
   python -m src.ingest
   ```

2. **Ask questions** via the command line:

   ```bash
   python -m src.main
   ```

3. **(Bonus) Run the web UI instead:**

   ```bash
   streamlit run streamlit_app.py
   ```

## Design decisions

- **Chunking:** Text is split recursively on paragraph breaks, then line
  breaks, then spaces (never on an arbitrary character count) with a
  default chunk size of 1000 characters and 200 characters of overlap, so
  context isn't lost across a cut boundary.
- **Vector store:** ChromaDB persists to `./db` so documents are embedded
  only once; the bot loads instantly on every subsequent run without
  re-calling the embeddings API.
- **Hallucination control:** The system prompt explicitly restricts the
  model to the retrieved context and instructs it to say "I cannot find the
  answer in the provided documents" when nothing relevant is retrieved.
- **Citations:** Every chunk carries its source file name and page number
  through chunking, retrieval, and into the final prompt, so the model can
  cite `(source_file, Page X)` next to the facts it states.

## Limitations / possible improvements

- DOCX files don't carry native page numbers in their XML, so DOCX
  citations report `Page: 1` (the whole document). A future version could
  approximate pages by rendering to PDF first.
- Retrieval uses plain top-k similarity; a stretch goal would be adding a
  similarity-score threshold to discard weakly-related chunks.
- No automated test suite is included; manual testing was done against
  sample PDFs/DOCX/TXT files during development.
