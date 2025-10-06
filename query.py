import os
import sys
import json
from config import EMBEDDINGS_DIR
from utils.embedder import Embedder
from utils.indexer import Indexer


def list_courses():
    courses = [d for d in os.listdir(EMBEDDINGS_DIR)
               if os.path.isdir(os.path.join(EMBEDDINGS_DIR, d))]
    return courses


def load_index_for_course(course_name):
    index_path = os.path.join(EMBEDDINGS_DIR, course_name, "faiss.index")
    metadata_path = os.path.join(EMBEDDINGS_DIR, course_name, "metadata.json")

    if not os.path.exists(index_path) or not os.path.exists(metadata_path):
        print("[❌] No index found for this course.")
        sys.exit(1)

    indexer = Indexer()
    indexer.load_index(course_name)
    return indexer


def main():
    courses = list_courses()
    if not courses:
        print("[⚠️] No courses available.")
        return

    print("Available Courses:")
    for i, c in enumerate(courses, 1):
        print(f"{i}. {c}")

    try:
        choice = int(input("Select course by number: ")) - 1
        if choice < 0 or choice >= len(courses):
            raise ValueError
    except ValueError:
        print("[❌] Invalid choice.")
        return

    course = courses[choice]
    print(f"[🎯] Using course: {course}")

    indexer = load_index_for_course(course)
    embedder = Embedder()

    while True:
        query = input("\n🔎 Enter query (or 'exit' to quit): ").strip()
        if query.lower() == 'exit':
            break

        query_vector = embedder.encode([query])
        results = indexer.search(query_vector)

        print("\n📚 Top Results:")
        for r in results:
            print(f"\n[📄] {r['metadata']['file_name']} (distance={r['distance']:.4f})")
            print(f"{r['chunk'][:500]}...\n")


if __name__ == "__main__":
    main()
