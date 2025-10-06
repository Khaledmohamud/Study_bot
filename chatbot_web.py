import os
import json
import uuid
import streamlit as st
import subprocess
import threading
import time
from datetime import datetime
from config import EMBEDDINGS_DIR, FEEDBACK_DIR, TRAINING_TIME, REJECTION_THRESHOLD
from utils.embedder import Embedder
from utils.indexer import Indexer
from utils.parser import extract_text
from numpy import dot
from numpy.linalg import norm

st.set_page_config(page_title="Course Assistant", layout="wide")
embedder = Embedder()

# === State Setup ===
if "page" not in st.session_state:
    st.session_state.page = "home"
if "selected_course" not in st.session_state:
    st.session_state.selected_course = None
if "selected_chat" not in st.session_state:
    st.session_state.selected_chat = None
if "chat_sessions" not in st.session_state:
    st.session_state.chat_sessions = {}
if "embedding_cache" not in st.session_state:
    st.session_state.embedding_cache = {}
if "file_messages" not in st.session_state:
    st.session_state.file_messages = {}

# === Utilities ===
def list_courses():
    ignore = {"faiss_index", "__pycache__", ".DS_Store"}
    return [c for c in os.listdir(EMBEDDINGS_DIR) if os.path.isdir(os.path.join(EMBEDDINGS_DIR, c)) and c not in ignore]

def cosine_similarity(a, b):
    return dot(a, b) / (norm(a) * norm(b))

def load_index(course_name):
    indexer = Indexer()
    indexer.load_index(course_name)
    return indexer

def run_ollama(prompt, model="python-bot"):
    try:
        result = subprocess.run(
            ["ollama", "run", model],
            input=prompt.encode("utf-8"),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE
        )
        return result.stdout.decode("utf-8").strip()
    except Exception as e:
        return f"[❌] Error running model: {e}"

def generate_chat_title(initial_msg):
    prompt = f"Suggest a short, clear title for a student question like:\n\"{initial_msg}\"\n\nAnswer with just the title:"
    return run_ollama(prompt, model="qwen2:0.5b")[:40].strip()

def log_feedback(course, query, response, label):
    os.makedirs(FEEDBACK_DIR, exist_ok=True)
    with open(os.path.join(FEEDBACK_DIR, f"{course}_training_data.jsonl"), "a", encoding="utf-8") as f:
        json.dump({"query": query, "response": response, "label": label}, f)
        f.write("\n")

def log_rejection(course, query):
    os.makedirs(FEEDBACK_DIR, exist_ok=True)
    with open(os.path.join(FEEDBACK_DIR, "rejections.jsonl"), "a", encoding="utf-8") as f:
        json.dump({"course": course, "query": query}, f)
        f.write("\n")

def summarize_file(file):
    os.makedirs("uploads", exist_ok=True)
    filepath = os.path.join("uploads", file.name)
    with open(filepath, "wb") as f:
        f.write(file.getbuffer())
    raw_text = extract_text(filepath)
    prompt = f"Summarize this document for a student:\n\n{raw_text[:1000]}"
    return run_ollama(prompt)

def background_scheduler():
    while True:
        now = datetime.now().strftime("%H:%M")
        if now == TRAINING_TIME:
            os.system("python3 train_model.py")
            time.sleep(60)
        time.sleep(10)

# === Pages ===
def show_course_selector():
    st.title("📚 Select a Course")
    for course in list_courses():
        if st.button(course.title()):
            st.session_state.selected_course = course
            st.session_state.page = "chat"
            if course not in st.session_state.chat_sessions:
                st.session_state.chat_sessions[course] = {}
            st.rerun()

def show_chat_interface(course_name):
    indexer = load_index(course_name)
    chats = st.session_state.chat_sessions[course_name]

    with st.sidebar:
        st.markdown(f"### 📁 `{course_name}` Chats")
        for chat_id, meta in chats.items():
            if st.button(meta["name"], key=chat_id):
                st.session_state.selected_chat = chat_id
                st.rerun()

        if st.button("➕ New Chat"):
            new_id = str(uuid.uuid4())
            chats[new_id] = {"name": "Untitled", "history": []}
            st.session_state.selected_chat = new_id
            st.rerun()

        if st.session_state.selected_chat:
            current_name = chats[st.session_state.selected_chat]["name"]
            new_name = st.text_input("📝 Rename chat:", value=current_name, key="rename_chat")
            chats[st.session_state.selected_chat]["name"] = new_name

        if st.button("⬅️ Back to Courses"):
            st.session_state.page = "home"
            st.session_state.selected_chat = None
            st.rerun()

    if not st.session_state.selected_chat:
        st.info("Select or start a chat from the sidebar.")
        return

    chat_data = chats[st.session_state.selected_chat]
    chat_id = st.session_state.selected_chat
    st.title(f"💬 {chat_data['name']}")

    for user, bot in chat_data["history"]:
        with st.chat_message("user"):
            st.markdown(user)
        with st.chat_message("assistant"):
            st.markdown(bot)

    # === File Upload In-Chat (Fixed One-Time Behavior)
    with st.expander("📎 Upload a file for summary (PDF/DOCX/TXT)"):
        uploaded = st.file_uploader("Upload a file to get a summary", type=["pdf", "docx", "txt","pptx"], key=f"file_upload_{chat_id}")
        if uploaded:
            file_key = f"{chat_id}_{uploaded.name}"
            if file_key not in st.session_state.file_messages:
                with st.spinner("Summarizing..."):
                    summary = summarize_file(uploaded)
                with st.chat_message("assistant"):
                    st.markdown(f"📄 Summary of `{uploaded.name}`:\n\n{summary}")
                st.session_state.chat_sessions[course_name][chat_id]["history"].append((f"[Uploaded file: {uploaded.name}]", summary))
                st.session_state.file_messages[file_key] = True
                st.rerun()

    # === Chat Input ===
    user_query = st.chat_input("Ask something about this course...")
    if user_query:
        with st.chat_message("user"):
            st.markdown(user_query)

        if len(user_query.strip()) < 3 or not any(c.isalpha() for c in user_query):
            st.warning("Please enter a meaningful question.")
            return

        with st.spinner("Thinking..."):
            if user_query in st.session_state.embedding_cache:
                query_vec = st.session_state.embedding_cache[user_query]
            else:
                query_vec = embedder.encode([user_query])
                st.session_state.embedding_cache[user_query] = query_vec

            results = indexer.search(query_vec.reshape(1, -1), top_k=1)
            best_chunk = results[0]["chunk"]
            distance = results[0]["distance"]

            is_rejected = distance > REJECTION_THRESHOLD

            if is_rejected:
                log_rejection(course_name, user_query)
                response = "⚠️ I'm sorry, this answer doesn't appear to be supported by the course content."
                with st.chat_message("assistant"):
                    st.markdown(response)
                chat_data["history"].append((user_query, response))
                st.rerun()
                return

            context_snippets = chat_data["history"][-4:]
            conversation = ""
            for u, a in context_snippets:
                conversation += f"User: {u.strip()}\nAssistant: {a.strip()}\n"
            conversation += f"User: {user_query.strip()}\n"

            prompt = f"""Course: {course_name}

Conversation:
{conversation}
Answer:"""

            response = run_ollama(prompt)

            response_vec = embedder.encode([response])
            context_vec = embedder.encode([best_chunk])
            similarity = cosine_similarity(response_vec[0], context_vec[0])

            if similarity < 0.25:
                response = "⚠️ I'm sorry, this answer doesn't appear to be supported by the course content."
                skip_feedback = True
            else:
                skip_feedback = False

        with st.chat_message("assistant"):
            st.markdown(response)

        chat_data["history"].append((user_query, response))

        if not skip_feedback:
            with st.expander("Was this helpful?"):
                col1, col2 = st.columns(2)
                with col1:
                    if st.button("👍", key=f"up_{len(chat_data['history'])}"):
                        log_feedback(course_name, user_query, response, 1)
                        st.success("Feedback saved.")
                with col2:
                    if st.button("👎", key=f"down_{len(chat_data['history'])}"):
                        log_feedback(course_name, user_query, response, 0)
                        st.info("Marked for review.")

        if chat_data["name"] == "Untitled" and len(chat_data["history"]) == 1:
            chat_data["name"] = generate_chat_title(user_query)

        st.rerun()

# === Router ===
if st.session_state.page == "home":
    show_course_selector()
elif st.session_state.page == "chat":
    show_chat_interface(st.session_state.selected_course)

# === Background Trainer ===
threading.Thread(target=background_scheduler, daemon=True).start()
