"""The web page. Run it with: streamlit run app.py"""

import re
import threading
from datetime import date
from pathlib import Path

import streamlit as st
from google.genai import errors

import gemini
import rag

# Limits that protect the free quota. Change the numbers here.
MAX_QUESTION_CHARS = 500
MAX_QUESTIONS_PER_SESSION = 20
MAX_QUESTIONS_PER_DAY = 150  # shared by all visitors

DOCS_FOLDER = Path(__file__).parent / "docs"


@st.cache_resource
def daily_counter() -> dict:
    """One counter shared by every visitor, kept while the app is running."""
    return {"lock": threading.Lock(), "counts": {}}  # counts is keyed by date


def use_one_question() -> str | None:
    """Count a question against both limits. Returns a message if one is hit."""
    if st.session_state.asked >= MAX_QUESTIONS_PER_SESSION:
        return (
            f"You've asked {MAX_QUESTIONS_PER_SESSION} questions, which is the limit "
            "for one visit to this demo. Thanks for trying it!"
        )
    counter = daily_counter()
    today = date.today()
    with counter["lock"]:  # stops two visitors taking the last slot at once
        used = counter["counts"].get(today, 0)
        if used >= MAX_QUESTIONS_PER_DAY:
            return "The demo's daily limit is reached, please try again tomorrow."
        counter["counts"][today] = used + 1
    st.session_state.asked += 1
    return None


@st.cache_resource
def get_client(api_key: str):
    return gemini.make_client(api_key)


@st.cache_resource(show_spinner="Reading the documents...")
def build_index(api_key: str, model: str):
    """Split and embed the documents once per model; later visitors reuse it."""
    passages = rag.load_passages(DOCS_FOLDER)
    return passages, gemini.embed_passages(get_client(api_key), passages, model)


def plain(text: str) -> str:
    """Stop Streamlit from reading dollar amounts as maths formulas."""
    return text.replace("$", "\\$")


def friendly_error(error: Exception) -> str:
    # API errors are already logged by gemini.py. For anything else, print only
    # the error's type: full error text could contain the key.
    if isinstance(error, errors.APIError):
        if error.code in (429, 503):
            return "The AI service is busy right now. Please try again in a minute."
        if error.code in (400, 401, 403):
            return "The AI service rejected the request. If you run this app, check your API key."
        if error.code == 404:
            return "The AI model wasn't found. If you run this app, check the model names in gemini.py."
    else:
        print(f"Error while answering: {type(error).__name__}", flush=True)
    return "Something went wrong while contacting the AI service. Please try again."


def answer_question(api_key: str, question: str) -> dict:
    client = get_client(api_key)

    def search(model: str):
        # Documents and question are embedded by the same model.
        passages, vectors = build_index(api_key, model)
        return passages, rag.top_matches(gemini.embed_question(client, question, model), vectors)

    passages, matches = gemini.with_fallback(
        gemini.EMBEDDING_MODEL, gemini.FALLBACK_EMBEDDING_MODEL, search
    )
    found = [passages[i] for i, _ in matches]
    return {"question": question, "answer": gemini.answer(client, question, found), "passages": found}


def show_result(result: dict) -> None:
    st.markdown(f"**Q: {plain(result['question'])}**")
    st.markdown(plain(result["answer"]))
    if gemini.NOT_FOUND in result["answer"]:
        return

    # Find which passage numbers the answer cites, e.g. [1] or [1, 3].
    cited = set()
    for group in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", result["answer"]):
        cited.update(int(n) for n in group.split(","))
    numbered = list(enumerate(result["passages"], start=1))
    sources = [(n, p) for n, p in numbered if n in cited]
    if sources:
        st.caption("Sources (open one to check the answer):")
    else:
        sources = numbered
        st.caption("The answer cited no passage. These are the ones it was given:")
    for number, passage in sources:
        with st.expander(f"[{number}] {passage.document}: {passage.section}"):
            st.markdown(plain(passage.text))


def show_sidebar() -> None:
    with st.sidebar:
        st.header("Sample documents")
        for path in sorted(DOCS_FOLDER.glob("*.md")):
            title = path.read_text(encoding="utf-8").splitlines()[0].lstrip("# ")
            st.markdown(f"- {title}")
        st.header("How this works")
        st.markdown(
            "The documents are split into short passages. Your question is matched "
            f"to the {rag.TOP_K} closest ones, and Google's Gemini answers using "
            "only those, citing them by number. If the answer isn't there, it says so."
        )
        st.info(
            "This demo uses Google's free tier, where Google may use what you type "
            "to improve its products. Don't enter personal information."
        )


def main() -> None:
    st.set_page_config(page_title="Ask your documents", page_icon="🚲")
    st.session_state.setdefault("asked", 0)
    st.session_state.setdefault("history", [])
    show_sidebar()

    st.title("Ask your documents")
    st.write(
        "Questions about **Kestrel Bike Rentals (fictional sample)**. "
        "Try: *How much is an e-bike for a day?*"
    )

    api_key = gemini.get_api_key()
    if not api_key:
        st.error("No API key found. Add GEMINI_API_KEY to your .env file (see README).")
        st.stop()

    with st.form("ask"):
        question = st.text_area(f"Your question (up to {MAX_QUESTION_CHARS} characters)").strip()
        submitted = st.form_submit_button("Ask")

    if submitted:
        if not question:
            st.warning("Type a question first.")
        elif len(question) > MAX_QUESTION_CHARS:
            st.warning(
                f"That question is {len(question)} characters. Please shorten it "
                f"to {MAX_QUESTION_CHARS} or fewer."
            )
        elif limit_message := use_one_question():
            st.warning(limit_message)
        else:
            try:
                with st.spinner("Looking in the documents..."):
                    st.session_state.history.insert(0, answer_question(api_key, question))
            except Exception as error:  # never show a crash page to a visitor
                st.error(friendly_error(error))

    for result in st.session_state.history:
        show_result(result)
        st.divider()


main()
