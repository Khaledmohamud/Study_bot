import os
import json
import time
import csv
from datetime import datetime
from utils.embedder import Embedder
from utils.indexer import Indexer
from utils.parser import extract_text
from config import EMBEDDINGS_DIR, FEEDBACK_DIR, REJECTION_THRESHOLD
from streamlit_app import run_ollama

# === Setup ===
COURSE = "python"
embedder = Embedder()
indexer = Indexer()
indexer.load_index(COURSE)
chat_history = []

# === Load test cases ===
with open("test_queries.json", "r", encoding="utf-8") as f:
    test_cases = json.load(f)

# === Quality Grading Function ===
def grade_quality(distance):
    if distance < 0.30:
        return "A"
    elif distance <= 0.60:
        return "B"
    else:
        return "C"

# === Simulate chat context ===
def simulate_chat_conversation(user_query):
    context_snippets = chat_history[-4:]
    convo = ""
    for u, a in context_snippets:
        convo += f"User: {u.strip()}\nAssistant: {a.strip()}\n"
    convo += f"User: {user_query.strip()}\n"
    return convo

# === Evaluate Tests ===
results = []
response_times = []

for case in test_cases:
    query = case["query"]
    expected = case["expected"]

    vec = embedder.encode([query])
    search_result = indexer.search(vec.reshape(1, -1), top_k=1)
    distance = search_result[0]["distance"]
    quality = grade_quality(distance)
    chunk = search_result[0]["chunk"]
    is_rejected = distance > REJECTION_THRESHOLD

    if is_rejected:
        model_response = "⚠️ I'm sorry, this answer doesn't appear to be supported by the course content."
        got = "reject"
        elapsed = 0.0
    else:
        prompt = f"Course: {COURSE}\n\nConversation:\n{simulate_chat_conversation(query)}\nAnswer:"
        t0 = time.time()
        model_response = run_ollama(prompt)
        elapsed = round(time.time() - t0, 2)
        got = "accept"
        chat_history.append((query, model_response))
        response_times.append(elapsed)

    passed = got == expected
    results.append({
        "id": case["id"],
        "type": case["type"],
        "query": query,
        "expected": expected,
        "got": got,
        "distance": round(distance, 3),
        "quality": quality,
        "result": "PASS" if passed else "FAIL",
        "response": model_response.strip(),
        "time_sec": elapsed
    })

# === File Upload Test ===
dummy_file = "test_upload.txt"
with open(dummy_file, "w") as f:
    f.write("Python is a popular programming language used for data science, web development, and automation.")

summary = extract_text(dummy_file)
summary_prompt = f"Summarize this document for a student:\n\n{summary[:1000]}"
summary_response = run_ollama(summary_prompt)
os.remove(dummy_file)

results.append({
    "id": "F1",
    "query": "[Uploaded file]",
    "type": "file_upload",
    "expected": "summary",
    "got": "summary",
    "distance": "",
    "quality": "",
    "result": "PASS" if summary_response else "FAIL",
    "response": summary_response[:60] + "...",
    "time_sec": 0.0
})

# === Feedback Test ===
log_test = {
    "query": "Test feedback logging",
    "response": "This is a test response.",
    "label": 1
}
log_path = os.path.join(FEEDBACK_DIR, f"{COURSE}_training_data.jsonl")
with open(log_path, "a", encoding="utf-8") as f:
    f.write(json.dumps(log_test) + "\n")
log_success = os.path.exists(log_path)

results.append({
    "id": "FB1",
    "query": "Test feedback logging",
    "type": "feedback",
    "expected": "logged",
    "got": "logged" if log_success else "not_logged",
    "distance": "",
    "quality": "",
    "result": "PASS" if log_success else "FAIL",
    "response": "Feedback JSONL write test",
    "time_sec": 0.0
})

# === Save Reports ===
csv_path = "chatbot_eval.csv"
md_path = "chatbot_eval.md"

with open(csv_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

with open(md_path, "w", encoding="utf-8") as f:
    f.write(f"# Chatbot Evaluation Report ({datetime.now().strftime('%Y-%m-%d')})\n\n")
    f.write("| ID | Type | Query | Expected | Got | Distance | Quality | Result | Time (s) |\n")
    f.write("|----|------|-------|----------|-----|----------|---------|--------|----------|\n")
    for r in results:
        f.write(f"| {r['id']} | {r['type']} | {r['query']} | {r['expected']} | {r['got']} | {r['distance']} | {r['quality']} | {r['result']} | {r['time_sec']} |\n")
    f.write("\n---\n")
    passed = sum(1 for r in results if r["result"] == "PASS")
    total = len(results)
    f.write(f"**Total Tests:** {total}  \n")
    f.write(f"**Passed:** {passed}  \n")
    f.write(f"**Accuracy:** {round((passed/total)*100, 2)}%  \n")
    if response_times:
        f.write(f"**Avg Response Time (on-topic only):** {round(sum(response_times)/len(response_times), 2)} sec  \n")

    # === Average Distance (Accepted Only) ===
    accepted_distances = [r["distance"] for r in results if isinstance(r["distance"], float)]
    if accepted_distances:
        avg_distance = round(sum(accepted_distances) / len(accepted_distances), 3)
        f.write(f"**Avg Distance (accepted):** {avg_distance}  \n")
        print(f"📏 Avg Distance (accepted): {avg_distance}")
    else:
        f.write("**Avg Distance (accepted):** N/A  \n")
        print("📏 No accepted queries to calculate avg distance.")

print(f"\n✅ Evaluation complete.\n📄 Markdown: {md_path}\n📊 CSV: {csv_path}")
