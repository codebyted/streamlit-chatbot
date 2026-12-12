# 📚 RAG Document Assistant (AIU Student Handbook)

A Streamlit chatbot that answers questions about a PDF, such as the AIU Student Handbook,
using Retrieval-Augmented Generation (RAG):

1. **Extract** text from the uploaded PDF (with OCR for scanned pages).
2. **Chunk** the text into overlapping word windows.
3. **Embed** each chunk with OpenAI embeddings and store it in a local ChromaDB database.
4. **Retrieve** the chunks closest to your question.
5. **Answer** with an OpenAI chat model that may only use the retrieved chunks, citing pages.

## Features

- PDF upload with automatic OCR fallback for scanned documents (Tesseract)
- Adjustable chunk size, overlap and number of retrieved chunks
- Choice of chat and embedding models
- "Exam mode" for short answers
- Retrieved context and a confidence score shown under every answer
- Quick-question and quick-contact buttons
- Correct / incorrect feedback on each answer

## Requirements

- Python 3.10 or newer
- An OpenAI API key (entered in the app, never stored in the code)
- For scanned PDFs only: [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) and
  [Poppler](https://poppler.freedesktop.org/) on your PATH
  - Windows: install both, then add their `bin` folders to PATH
  - macOS: `brew install tesseract poppler`
  - Ubuntu: `sudo apt install tesseract-ocr poppler-utils`

## Run locally

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run chatbotv5.py
```

Then:

1. Paste your OpenAI API key in the left column.
2. Upload the handbook PDF (`Student Handbook- AIU- Final Approved Copy - July 2022.pdf` is included).
3. Click **Build Index** and wait for it to finish.
4. Ask questions in the chat on the right.

## Deploy on Streamlit Community Cloud

Point the app at `chatbotv5.py`. `requirements.txt` installs the Python packages and
`packages.txt` installs Tesseract and Poppler for OCR.

## Files

| File | Purpose |
| --- | --- |
| `chatbotv5.py` | The Streamlit app |
| `chat_botv5.ipynb` | Google Colab version of the same app |
| `tests/` | Unit tests for chunking, cleaning and confidence scoring |
| `requirements.txt` / `packages.txt` | Python and system dependencies |

## Tests

```bash
pip install pytest
pytest
```
