import json
import time
import csv
from datetime import datetime
from utils.embedder import Embedder
from utils.indexer import Indexer
from streamlit_app import run_ollama  # Adjust if you moved the function

COURSE = "python"
embedder = Embedder()
indexer = Indexer()
indexer.load_index(COURSE)

def grade_quality(distance):
    if distance < 0.30:
        return "A"
    elif distance <= 0.60:
        return "B"
    else:
        return "C"

with open("test_queries.json", "r", encoding="utf-8") as f:
    test_cases = json.load(f)

results = []

for case in test_cases:
    query = case["query"]
    expected = case["expected"]

    vec = embedder.encode([query])
    search_result = indexer.search(vec.reshape(1, -1), top_k=1)
    distance = round(search_result[0]["distance"], 3)
    quality = grade_quality(distance)

    t0 = time.time()
    prompt = f"User: {query}\nAnswer:"
    model_response = run_ollama(prompt)
    elapsed = round(time.time() - t0, 2)

    got = "accept" if model_response.strip() else "reject"
    passed = got == expected

    results.append({
        "id": case["id"],
        "type": case["type"],
        "query": query,
        "expected": expected,
        "got": got,
        "distance": distance,
        "quality": quality,
        "result": "PASS" if passed else "FAIL",
        "response": model_response.strip(),
        "time_sec": elapsed
    })

with open("chatbot_eval_baseline.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

with open("chatbot_eval_baseline.md", "w", encoding="utf-8") as f:
    f.write(f"# Baseline Evaluation Report ({datetime.now().strftime('%Y-%m-%d')})\n\n")
    f.write("| ID | Type | Query | Expected | Got | Distance | Quality | Result | Time (s) |\n")
    f.write("|----|------|-------|----------|-----|----------|---------|--------|----------|\n")
    for r in results:
        f.write(f"| {r['id']} | {r['type']} | {r['query']} | {r['expected']} | {r['got']} | {r['distance']} | {r['quality']} | {r['result']} | {r['time_sec']} |\n")
    passed = sum(1 for r in results if r["result"] == "PASS")
    total = len(results)
    f.write("\n---\n")
    f.write(f"**Total Tests:** {total}  \n")
    f.write(f"**Passed:** {passed}  \n")
    f.write(f"**Accuracy:** {round((passed/total)*100, 2)}%  \n")
    f.write(f"**Avg Response Time:** {round(sum(r['time_sec'] for r in results) / total, 2)} sec  \n")

print("✅ Baseline evaluation completed.")
