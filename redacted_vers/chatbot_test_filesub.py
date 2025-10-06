import os
import json
import re
import readline
import subprocess
import threading
import time
from datetime import datetime
from numpy import dot
from numpy.linalg import norm
from config import EMBEDDINGS_DIR, PROCESSED_DATA_DIR, FEEDBACK_DIR, REJECTION_THRESHOLD, TRAINING_TIME
from utils.embedder import Embedder
from utils.indexer import Indexer
from utils.parser import extract_text

# Ensure feedback directory exists
os.makedirs(FEEDBACK_DIR, exist_ok=True)

def list_courses():
    ignore = {"faiss_index", "__pycache__", ".DS_Store"}
    return [
        c for c in os.listdir(EMBEDDINGS_DIR)
        if os.path.isdir(os.path.join(EMBEDDINGS_DIR, c)) and c not in ignore
    ]

def load_index(course_name):
    indexer = Indexer()
    indexer.load_index(course_name)
    return indexer

def run_ollama_model(prompt, model="python-bot"):
    try:
        result = subprocess.run(
            ["ollama", "run", model],
            input=prompt.encode('utf-8'),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE
        )
        return result.stdout.decode('utf-8').strip()
    except Exception as e:
        return f"[❌] Error running Ollama model: {e}"

def log_feedback(course, query, response, label):
    log_entry = {
        "query": query,
        "response": response,
        "label": label
    }
    feedback_file = os.path.join(FEEDBACK_DIR, f"{course}_training_data.jsonl")
    with open(feedback_file, 'a', encoding='utf-8') as f:
        f.write(json.dumps(log_entry) + "\n")

def log_rejection(course, query):
    rejection_file = os.path.join(FEEDBACK_DIR, "rejections.jsonl")
    entry = {
        "course": course,
        "query": query,
        "response": "This question is outside the scope of the course."
    }
    with open(rejection_file, 'a', encoding='utf-8') as f:
        f.write(json.dumps(entry) + "\n")

def cosine_similarity(a, b):
    return dot(a, b) / (norm(a) * norm(b))

def background_scheduler():
    while True:
        now = datetime.now().strftime("%H:%M")
        if now == TRAINING_TIME:
            print(f"\n[🕓] Scheduled time hit ({TRAINING_TIME}). Launching model update...")
            os.system("python3 train_model.py")
            time.sleep(60)
        time.sleep(10)

def upload_related_file(file_path, embedder, indexer, course_name):
    if not os.path.exists(file_path) or not os.path.isfile(file_path):
        print("[❌] File not found or invalid path.")
        return

    file_name = os.path.basename(file_path)
    text = extract_text(file_path)

    if not text.strip():
        print("[⚠️] No valid content extracted from the file.")
        return

    chunks = text.strip().split("\n\n")
    vectors = embedder.encode(chunks)

    indexer.index.add(vectors)
    indexer.text_chunks.extend(chunks)
    indexer.metadata.extend([{
        "file_name": file_name,
        "source": "upload",
        "course": course_name,
        "chunk_index": i
    } for i in range(len(chunks))])

    print(f"[✅] Uploaded and embedded {len(chunks)} chunks from '{file_name}' for this session.")

def chatbot():
    courses = list_courses()
    if not courses:
        print("[❌] No courses available.")
        return

    print("Available Courses:")
    for i, course in enumerate(courses):
        print(f"{i+1}. {course}")
    try:
        idx = int(input("Select course by number: ")) - 1
        course = courses[idx]
    except (ValueError, IndexError):
        print("[❌] Invalid course selection.")
        return

    print(f"[🎯] Chatbot loaded for course: {course}")
    indexer = load_index(course)
    embedder = Embedder()

    while True:
        query = input("\n💬 You: ").strip()
        if query.lower() in {"exit", "quit"}:
            break

        if not query:
            print("[❌] You must enter a question.")
            continue

        if query.lower() == "/upload":
            path = input("Enter full path to document related to this course: ").strip()
            upload_related_file(path, embedder, indexer, course)
            continue

        query_vec = embedder.encode([query])
        results = indexer.search(query_vec.reshape(1, -1), top_k=1)

        best_match = results[0]
        best_text = best_match['chunk']
        distance = best_match['distance']

        if distance > REJECTION_THRESHOLD:
            print("[⚠️] Query is too far from course content. Asking model to decline respectfully...")
            best_text = "[No relevant course material found.]"
            log_rejection(course, query)

        prompt = f"Course: {course}\n\nContext:\n{best_text}\n\nQuestion:\n{query}\nAnswer:"
        response = run_ollama_model(prompt)

        response_vec = embedder.encode([response])
        context_vec = embedder.encode([best_text])
        sim = cosine_similarity(response_vec[0], context_vec[0])

        if sim < 0.72:
            print("[⚠️] Response does not align with course material. Attempting restructure...")

            retry_prompt = f"Course: {course}\n\nContext:\n{best_text}\n\nQuestion:\n{query}\n\nThe previous answer did not align well with the course content. Please rephrase or restructure your answer to better match the context."
            retry_response = run_ollama_model(retry_prompt)

            retry_vec = embedder.encode([retry_response])
            retry_sim = cosine_similarity(retry_vec[0], context_vec[0])

            if retry_sim < 0.72:
                print("\n[🚫] Rephrased response still does not align. Final rejection.")
                response = "I'm sorry, this answer does not appear to be supported by the course content and cannot be trusted."
            else:
                print("\n🤖 Rephrased Response:")
                response = retry_response
        else:
            print(f"\n🤖 {response}")

        feedback = input("\n👍 Was this helpful? (y/n): ").strip().lower()
        if feedback == 'y':
            log_feedback(course, query, response, 1)
            print("[✅] Logged as helpful.")
        elif feedback == 'n':
            log_feedback(course, query, response, 0)
            print("[✖️] Logged as unhelpful. Regenerating...\n")
            new_response = run_ollama_model(prompt)

            new_response_vec = embedder.encode([new_response])
            new_sim = cosine_similarity(new_response_vec[0], context_vec[0])
            if new_sim < 0.72:
                new_response = "I'm sorry, this answer does not appear to be supported by the course content and cannot be trusted."

            print(f"🤖 {new_response}")
            feedback_2 = input("\n👍 Was this better? (y/n): ").strip().lower()
            log_feedback(course, query, new_response, 1 if feedback_2 == 'y' else 0)
        else:
            print("[ℹ️] Skipped logging.")

if __name__ == "__main__":
    threading.Thread(target=background_scheduler, daemon=True).start()
    chatbot()

