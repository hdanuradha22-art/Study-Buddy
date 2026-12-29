import math
import streamlit as st
from dotenv import load_dotenv
from google import genai
import os
import random
from pydantic import BaseModel

class QuizQuestion(BaseModel):
    question: str
    options: list[str]
    correct_index: int  # position of the right option, starting at 0

class Quiz(BaseModel):
    questions: list[QuizQuestion]

key = os.environ.get("GEMINI_API_KEY") or st.secrets["GEMINI_API_KEY"]
client = genai.Client(api_key=key)

def embed(texts):
    numbers = []
    for text in texts:
        response = client.models.embed_content(model="gemini-embedding-2", contents=text)
        numbers.append(response.embeddings[0].values)
    return numbers

def similarity(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))

@st.cache_resource  # runs once, then reuses the result on every rerun
def load_notes():
    with open("notes.txt") as f:
        chunks = [c.strip() for c in f.read().split("\n\n") if c.strip()]
    return chunks, embed(chunks)

def answer(question, history, chunks, chunk_numbers):
    recent = history[-6:]  # the last 3 back-and-forths is enough

    # Search with the previous question too, so "its" has something to point at
    earlier = [m["text"] for m in recent if m["role"] == "user"]
    search_text = " ".join(earlier[-1:] + [question])
    question_numbers = embed([search_text])[0]

    ranked = sorted(
        range(len(chunks)),
        key=lambda i: similarity(question_numbers, chunk_numbers[i]),
        reverse=True,
    )
    notes = "\n\n".join(f"[Chunk {i + 1}]\n{chunks[i]}" for i in ranked[:3])
    conversation = "\n".join(f"{m['role']}: {m['text']}" for m in recent)

    prompt = (
        "Answer the question using only these notes. "
        "Say which chunk numbers you used. "
        "If the notes don't cover it, say so.\n\n"
        f"{notes}\n\nConversation so far:\n{conversation}\n\nQuestion: {question}"
    )
    response = client.models.generate_content(model="gemini-3.5-flash-lite", contents=prompt)
    return response.text

def make_quiz(chunks):
    picked = random.sample(chunks, min(3, len(chunks)))  # a few chunks, so each quiz differs
    prompt = (
        "Write 3 multiple-choice questions with 4 options each, using only these notes. "
        "correct_index is the position of the right option, starting at 0.\n\n"
        + "\n\n".join(picked)
    )
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config={"response_mime_type": "application/json", "response_schema": Quiz},
    )
    return Quiz.model_validate_json(response.text)

st.title("Study Buddy")
chunks, chunk_numbers = load_notes()
with st.sidebar:
    st.header("Quiz me")
    if st.button("New quiz"):
        with st.spinner("Writing questions..."):
            st.session_state.quiz = make_quiz(chunks)
            st.session_state.quiz_id = st.session_state.get("quiz_id", 0) + 1

    if "quiz" in st.session_state:
        questions = st.session_state.quiz.questions
        picks = []
        for n, q in enumerate(questions):
            key = f"quiz{st.session_state.quiz_id}_q{n}"  # fresh answers for each new quiz
            picks.append(st.radio(q.question, q.options, index=None, key=key))

        if st.button("Check answers"):
            score = 0
            for q, pick in zip(questions, picks):
                right = q.options[q.correct_index]
                if pick == right:
                    score += 1
                else:
                    st.write(f"✗ {q.question} The answer is: {right}")
            st.success(f"You got {score} out of {len(questions)}.")
st.caption(f"Loaded {len(chunks)} chunks from your notes.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["text"])

question = st.chat_input("Ask about your notes")
if question:
    st.session_state.messages.append({"role": "user", "text": question})
    st.chat_message("user").write(question)
    with st.spinner("Searching your notes..."):
                reply = answer(question, st.session_state.messages[:-1], chunks, chunk_numbers)
    st.session_state.messages.append({"role": "assistant", "text": reply})
    st.chat_message("assistant").write(reply)