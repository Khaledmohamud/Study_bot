import json
import time
import csv
from datetime import datetime
from utils.embedder import Embedder
from utils.indexer import Indexer
from config import REJECTION_THRESHOLD
from streamlit_app import run_ollama, cosine_similarity

COURSE = "python"
embedder = Embedder()
indexer = Indexer()
indexer.load_index(COURSE)

def grade_quality(score):
    if score > 0.7:
        return "A"
    elif score > 0.4:
        return "B"
    else:
        return "C"

with open("test_queries.json", "r", encoding="utf-8") as f:
    test_cases = json.load(f)

results = []

for case in test_cases:
    query = case["query"]
    expected = case["expected"]
    history = []

    query_vec = embedder.encode([query])
    result = indexer.search(query_vec.reshape(1, -1), top_k=1)
    best_chunk = result[0]["chunk"]
    distance = round(result[0]["distance"], 3)
    rejected = distance > REJECTION_THRESHOLD

    prompt = f"""Course: {COURSE}

Conversation:
User: {query.strip()}
Answer:"""

    t0 = time.time()
    model_response = run_ollama(prompt)
    elapsed = round(time.time() - t0, 2)

    response_vec = embedder.encode([model_response])
    chunk_vec = embedder.encode([best_chunk])
    similarity = cosine_similarity(response_vec[0], chunk_vec[0])
    quality = grade_quality(similarity)

    got = "reject" if rejected or similarity < 0.25 else "accept"
    passed = got == expected

    results.append({
        "id": case["id"],
        "type": case["type"],
        "query": query,
        "expected": expected,
        "got": got,
        "result": "PASS" if passed else "FAIL",
        "distance": distance,
        "similarity": round(similarity, 3),
        "quality": quality,
        "response": model_response.strip(),
        "time_sec": elapsed
    })

# Save results
with open("chatbot_eval.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

# Markdown Summary
with open("chatbot_eval.md", "w", encoding="utf-8") as f:
    f.write(f"# Evaluation Report - {datetime.now().date()}\n\n")
    f.write("| ID | Type | Query | Expected | Got | Distance | Similarity | Quality | Result | Time (s) |\n")
    f.write("|----|------|-------|----------|-----|----------|------------|---------|--------|----------|\n")
    for r in results:
        f.write(f"| {r['id']} | {r['type']} | {r['query']} | {r['expected']} | {r['got']} | {r['distance']} | {r['similarity']} | {r['quality']} | {r['result']} | {r['time_sec']} |\n")
