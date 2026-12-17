# PolicyGuard — Multimodal Legal Redline & RAG Inspector

PolicyGuard is a zero-framework Retrieval-Augmented Generation (RAG) web application that audits Terms of Service and Privacy Policies on a deterministic 100-point consumer risk rubric, highlights risky clauses in a redline viewer, and answers questions in any language via text or voice.

## Key Features
- **Custom RAG Engine:** Pure-Python tokenization, Unicode/n-gram matching, and cosine similarity retrieval built from scratch.
- **Weighted 100-Point Risk Rubric:** Scores 7 consumer-risk categories (forced arbitration, no-refund auto-renewal, liability caps, unilateral changes, data sharing, IP licenses, and fee changes) deterministically.
- **Multimodal Input:** Accepts pasted text, `.pdf` / `.txt` files, screenshots/photos of contracts (via Groq Vision), and voice recordings/audio files (via Groq Whisper).
- **Multilingual Translation & Q&A:** Automatically detects document language, translates full clauses on demand, and returns audits and chat answers in the user's chosen language.
- **Custom Client-Server Architecture:** Multi-threaded Python backend (`ThreadingHTTPServer`) paired with a custom HTML/CSS/JS three-column workspace.

## Run Locally
1. Install the optional PDF support (the server itself needs no other packages):
   ```bash
   python -m pip install pypdf
   ```
2. Get a free API key from the [Groq Console](https://console.groq.com) and set it as an environment variable (never commit it to the repo):
   ```bash
   # macOS / Linux
   export GROQ_API_KEY="your_key_here"

   # Windows (PowerShell)
   $env:GROQ_API_KEY="your_key_here"
   ```
3. Start the server:
   ```bash
   python server.py
   ```
4. Open http://127.0.0.1:8000 in your browser. Use the `PORT` environment variable to change the port.

## Other Versions
- `app.py` — Streamlit version: `pip install streamlit`, then `streamlit run app.py`
- `tos-explainer.py` — command-line version: `pip install groq`, then `python tos-explainer.py`

## Security
API keys are read from the `GROQ_API_KEY` environment variable (or Streamlit secrets for `app.py`). Never hard-code keys in source files. The server listens on `127.0.0.1` only.
