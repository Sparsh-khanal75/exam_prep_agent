import os

import requests
import streamlit as st

API = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="Exam Prep Agent", page_icon="📘", layout="wide")
st.title("📘 Exam Prep Agent")


def api(method: str, path: str, **kw):
    try:
        r = requests.request(method, f"{API}{path}", timeout=300, **kw)
    except requests.ConnectionError:
        st.error("Can't reach the backend. Start it with `uvicorn backend.main:app --port 8000`.")
        st.stop()
    if not r.ok:
        st.error(r.json().get("detail", r.text))
        return None
    return r.json()


# ---------- sidebar: notes ----------
with st.sidebar:
    st.header("Your notes")
    health = api("get", "/health")
    if health and not health["ollama"]:
        st.warning("Ollama isn't running - start it with `ollama serve`.")

    pdf = st.file_uploader("Upload a PDF", type="pdf")
    if pdf and st.button("Add to notes"):
        with st.spinner("Reading and indexing..."):
            res = api("post", "/documents/upload", files={"file": (pdf.name, pdf.getvalue(), "application/pdf")})
        if res:
            st.success(f"Added {res['name']} ({res['chunks']} chunks)")

    docs = api("get", "/documents") or []
    for d in docs:
        c1, c2 = st.columns([4, 1])
        c1.write(f"{d['name']}  \n<small>{d['chunks']} chunks</small>", unsafe_allow_html=True)
        if c2.button("✕", key=f"del-{d['name']}"):
            api("delete", f"/documents/{d['name']}")
            st.rerun()

    names = [d["name"] for d in docs]
    scope = st.selectbox("Search in", ["All notes"] + names)
    document = None if scope == "All notes" else scope

ask_tab, quiz_tab, cards_tab, progress_tab = st.tabs(["Ask", "Quiz", "Flashcards", "Progress"])

# ---------- Q&A ----------
with ask_tab:
    q = st.text_input("Ask a question about your notes")
    if st.button("Ask", disabled=not q):
        with st.spinner("Thinking..."):
            res = api("post", "/qa/ask", json={"question": q, "document": document})
        if res:
            st.markdown(res["answer"])
            with st.expander("Sources"):
                for s in res["sources"]:
                    st.markdown(f"**[{s['id']}] {s['source']}, page {s['page']}** (score {s['score']})")
                    st.caption(s["snippet"] + "...")

# ---------- quiz ----------
with quiz_tab:
    c1, c2 = st.columns([3, 1])
    topic = c1.text_input("Quiz topic", key="quiz_topic")
    n = c2.number_input("Questions", 1, 15, 5, key="quiz_n")
    if st.button("Generate quiz", disabled=not topic):
        with st.spinner("Writing questions..."):
            res = api("post", "/quiz", json={"topic": topic, "n": n, "document": document})
        if res:
            st.session_state.quiz = res
            st.session_state.submitted = False

    quiz = st.session_state.get("quiz")
    if quiz:
        with st.form("quiz_form"):
            picks = []
            for i, item in enumerate(quiz["questions"]):
                picks.append(st.radio(f"**{i + 1}. {item['question']}**", item["options"],
                                      index=None, key=f"q{i}"))
            done = st.form_submit_button("Submit")

        if done and not st.session_state.submitted:
            score = sum(p == item["options"][item["answer"]]
                        for p, item in zip(picks, quiz["questions"]))
            total = len(quiz["questions"])
            api("post", "/progress", json={"topic": quiz["topic"], "score": score, "total": total})
            st.session_state.submitted = True
            st.session_state.score = (score, total, picks)

        if st.session_state.get("submitted"):
            score, total, picks = st.session_state.score
            st.subheader(f"Score: {score}/{total}")
            for i, (p, item) in enumerate(zip(picks, quiz["questions"]), 1):
                right = item["options"][item["answer"]]
                mark = "✅" if p == right else "❌"
                st.markdown(f"{mark} **Q{i}** - answer: {right}")
                if item.get("explanation"):
                    st.caption(item["explanation"])

# ---------- flashcards ----------
with cards_tab:
    c1, c2 = st.columns([3, 1])
    topic = c1.text_input("Flashcard topic", key="card_topic")
    n = c2.number_input("Cards", 1, 15, 8, key="card_n")
    if st.button("Make flashcards", disabled=not topic):
        with st.spinner("Making cards..."):
            res = api("post", "/flashcards", json={"topic": topic, "n": n, "document": document})
        if res:
            st.session_state.cards = res["cards"]
            st.session_state.card_i = 0
            st.session_state.flipped = False

    cards = st.session_state.get("cards")
    if cards:
        i = st.session_state.card_i
        card = cards[i]
        st.caption(f"Card {i + 1} of {len(cards)}")
        with st.container(border=True):
            st.markdown(f"### {card['back'] if st.session_state.flipped else card['front']}")
        b1, b2, b3 = st.columns(3)
        if b1.button("← Prev", disabled=i == 0):
            st.session_state.card_i -= 1
            st.session_state.flipped = False
            st.rerun()
        if b2.button("Flip"):
            st.session_state.flipped = not st.session_state.flipped
            st.rerun()
        if b3.button("Next →", disabled=i == len(cards) - 1):
            st.session_state.card_i += 1
            st.session_state.flipped = False
            st.rerun()

# ---------- progress ----------
with progress_tab:
    prog = api("get", "/progress")
    if not prog or not prog["topics"]:
        st.info("Take a quiz to start tracking progress.")
    else:
        if prog["weak_topics"]:
            st.warning("Revise: " + ", ".join(prog["weak_topics"]))
        st.subheader("By topic")
        st.dataframe(prog["topics"], width="stretch")
        st.subheader("Recent quizzes")
        st.dataframe(prog["history"], width="stretch")
