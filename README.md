# Ask your documents

**Live demo:** https://ask-your-docs-demo.streamlit.app/

A small AI chatbot that answers questions about a set of documents and shows which document and passage each answer came from. If the documents don't cover a question, it says "I couldn't find that in the documents." instead of guessing.

The bundled documents (an employee handbook, a rental and returns policy, and a customer FAQ) belong to **Kestrel Bike Rentals, a fictional business**.

## Run it

You need Python 3.12 and a free Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey). In PowerShell, from the project folder:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env     # only if you have no .env yet
notepad .env                    # replace the placeholder with your key
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The app opens at `http://localhost:8501`. Never commit `.env`; git is set to ignore it. When deployed, set `GEMINI_API_KEY` in Streamlit's secrets instead.

Run the tests, which need no key and use no quota:

```powershell
.\.venv\Scripts\python.exe -m pytest
```

## How it works

Each document is split into short passages at its headings, and every passage is turned into a list of numbers (an "embedding") that captures its meaning. This happens once and is cached. Your question is turned into numbers the same way, the 4 closest passages are picked, and Gemini is told to answer from those alone, citing them by number. No vector database is needed for a set of documents this small.

| File | Job |
|---|---|
| `app.py` | The web page and question limits |
| `rag.py` | Splitting documents and finding the closest passages |
| `gemini.py` | All calls to Google: key, embeddings, answers, retries |
| `docs/` | The sample documents |
| `tests/` | Offline tests |

**Models.** Answers use `gemini-3.5-flash-lite`, with `gemini-flash-latest` as the fallback. In testing, `gemini-flash-latest` returned "503 unavailable" on every try while Flash-Lite answered correctly. Embeddings use `gemini-embedding-2`, with `gemini-embedding-001` as the fallback. Busy errors are tried up to 3 times before the fallback is used. The model names are at the top of `gemini.py`.

## Limits

- **Answers can be wrong.** Open the cited passage to check. Refusing unanswerable questions depends on the model following its instructions.
- **Only 4 passages per question**, so a question that draws on many parts of the documents may get a partial answer.
- **No conversation memory.** Each question is answered on its own.
- **Question limits:** 500 characters per question, 20 per browser session, 150 per day across all visitors. Refreshing the page resets the session count. The daily count is held in memory, so it resets if the app restarts, and "day" follows the server's clock.
- **Free tier:** the service can be busy or run out of quota, and Google may use what you type to improve its products. Don't enter personal information.
- **Models change.** `gemini-flash-latest` points to whatever Google currently chooses, and `gemini-embedding-001` is due to shut down on 14 May 2028.
