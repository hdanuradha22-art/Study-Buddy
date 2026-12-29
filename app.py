import math
import streamlit as st
from dotenv import load_dotenv
from google import genai
import os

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

st.title("Study Buddy")
chunks, chunk_numbers = load_notes()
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