import os
import json
from config import FEEDBACK_DIR

def update_training_data(course_name):
    feedback_path = os.path.join(FEEDBACK_DIR, f"{course_name}_training_data.jsonl")
    training_path = os.path.join("training", f"{course_name}_ollama_training.jsonl")
    os.makedirs("training", exist_ok=True)

    # Load existing training entries
    existing = set()
    if os.path.exists(training_path):
        with open(training_path, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    entry = json.loads(line)
                    key = (entry["prompt"].strip(), entry["completion"].strip())
                    existing.add(key)
                except:
                    continue

    # Load new feedback and filter for label==1
    additions = []
    if os.path.exists(feedback_path):
        with open(feedback_path, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    entry = json.loads(line)
                    if entry.get("label") != 1:
                        continue
                    key = (f"Question: {entry['query'].strip()}", entry["response"].strip())
                    if key not in existing:
                        additions.append({
                            "prompt": key[0],
                            "completion": key[1]
                        })
                        existing.add(key)
                except:
                    continue

    if additions:
        with open(training_path, 'a', encoding='utf-8') as f:
            for entry in additions:
                f.write(json.dumps(entry) + "\n")
        print(f"[✅] Appended {len(additions)} new entries to training data.")
    else:
        print("[ℹ️] No new approved feedback to add.")

if __name__ == "__main__":
    course = input("Enter course name to update training set: ").strip().lower().replace(" ", "_")
    update_training_data(course)

