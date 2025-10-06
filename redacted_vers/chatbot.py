import os
import json
import re
import readline  # Enables arrow key history in terminal
import subprocess
from config import EMBEDDINGS_DIR, PROCESSED_DATA_DIR, FEEDBACK_DIR, REJECTION_THRESHOLD
from utils.embedder import Embedder
from utils.indexer import Indexer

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
        query_vec = embedder.encode([query])
        results = indexer.search(query_vec.reshape(1, -1), top_k=1)

        best_match = results[0]
        best_text = best_match['chunk']
        distance = best_match['distance']

        # Handle out-of-scope query with model response
        if distance > REJECTION_THRESHOLD:
            print("[⚠️] Query is too far from course content. Asking model to decline respectfully...")
            best_text = "[No relevant course material found.]"

        # Construct the prompt (context + question)
        #prompt = f"Context:\n{best_text}\n\nQuestion:\n{query}\nAnswer:"
        prompt = f"Context:\n{best_text}\n\nQuestion:\n{query}\nAnswer:"
        response = run_ollama_model(prompt)
        print(f"\n🤖 {response}")

        # Feedback loop
        feedback = input("\n👍 Was this helpful? (y/n): ").strip().lower()
        if feedback == 'y':
            log_feedback(course, query, response, 1)
            print("[✅] Logged as helpful.")
        elif feedback == 'n':
            log_feedback(course, query, response, 0)
            print("[✖️] Logged as unhelpful. Regenerating...\n")
            new_response = run_ollama_model(prompt)
            print(f"🤖 {new_response}")
            feedback_2 = input("\n👍 Was this better? (y/n): ").strip().lower()
            log_feedback(course, query, new_response, 1 if feedback_2 == 'y' else 0)
        else:
            print("[ℹ️] Skipped logging.")

if __name__ == "__main__":
    chatbot()
