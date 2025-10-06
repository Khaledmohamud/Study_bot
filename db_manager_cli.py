import os
import shutil
import getpass
import subprocess
import time
import re
from config import EMBEDDINGS_DIR, RAW_DATA_DIR, ADMIN_PASSWORD, PROCESSED_DATA_DIR, FAILED_ENTRIES_DIR
from utils.parser import extract_text
from utils.embedder import Embedder
from utils.indexer import Indexer


def list_courses():
    ignore = {"faiss_index", "__pycache__", ".DS_Store"}
    return [
        c for c in os.listdir(EMBEDDINGS_DIR)
        if os.path.isdir(os.path.join(EMBEDDINGS_DIR, c)) and c not in ignore
    ]

def create_course(course_name, source_folder):
    course_embed_path = os.path.join(EMBEDDINGS_DIR, course_name)
    course_processed_path = os.path.join(PROCESSED_DATA_DIR, f"{course_name}.txt")

    os.makedirs(course_embed_path, exist_ok=True)
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)

    chunks = []
    metadata = []

    with open(course_processed_path, 'w', encoding='utf-8') as out_file:
        for file in os.listdir(source_folder):
            full_path = os.path.join(source_folder, file)
            if not os.path.isfile(full_path):
                continue
            text = extract_text(full_path)
            if not text.strip():
                continue

            out_file.write(f"### BEGIN FILE: {file}\n")
            out_file.write(text.strip() + "\n")
            out_file.write(f"### END FILE: {file}\n\n")

            chunks.append(text.strip())
            metadata.append({
                "file_name": file,
                "course": course_name,
                "path": full_path
            })

    if chunks:
        embedder = Embedder()
        vectors = embedder.encode(chunks)
        indexer = Indexer()
        indexer.add_to_index(vectors, chunks, metadata)
        indexer.save_index(course_name)

    print(f"[✅] Course '{course_name}' created and indexed.")

def delete_course(course_name):
    password = getpass.getpass("Enter admin password to delete this course: ")
    if password != ADMIN_PASSWORD:
        print("[❌] Incorrect password. Deletion aborted.")
        return

    embed_path = os.path.join(EMBEDDINGS_DIR, course_name)
    processed_path = os.path.join(PROCESSED_DATA_DIR, f"{course_name}.txt")

    shutil.rmtree(embed_path, ignore_errors=True)
    if os.path.exists(processed_path):
        os.remove(processed_path)

    print(f"[🗑️] Course '{course_name}' deleted.")

def edit_course(course_name):
    os.makedirs(FAILED_ENTRIES_DIR, exist_ok=True)
    course_processed_path = os.path.join(PROCESSED_DATA_DIR, f"{course_name}.txt")
    temp_path = os.path.join(PROCESSED_DATA_DIR, f"temp_{course_name}.txt")

    if not os.path.exists(course_processed_path):
        print("[❌] Processed file does not exist.")
        return

    shutil.copy2(course_processed_path, temp_path)

    with open(temp_path, 'r', encoding='utf-8') as f:
        content = f.read()

    tags = re.findall(r"### BEGIN FILE: (.*?)\n", content)
    if not tags:
        print("[⚠️] No tagged sections found.")
        return

    print("\n1. Edit a section")
    print("2. Add a file")
    print("3. Delete a section")
    print("4. Cancel")

    choice = input("Choose an option: ")

    if choice == '1':
        for i, tag in enumerate(tags):
            print(f"{i+1}. {tag}")
        try:
            idx = int(input("Enter number of section to edit: ")) - 1
            if idx < 0 or idx >= len(tags):
                raise ValueError
        except ValueError:
            print("[❌] Invalid selection. Please enter a valid number.")
            os.remove(temp_path)
            return
        tag = tags[idx]
        section_temp = os.path.join(PROCESSED_DATA_DIR, "section_edit.txt")

        with open(temp_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()

        with open(section_temp, 'w', encoding='utf-8') as out:
            inside = False
            for line in lines:
                if line.strip() == f"### BEGIN FILE: {tag}":
                    inside = True
                    out.write(line)
                    continue
                if inside and line.strip() == f"### END FILE: {tag}":
                    out.write(line)
                    break
                if inside:
                    out.write(line)

        subprocess.call(["nano", section_temp])

        with open(section_temp, 'r', encoding='utf-8') as edited:
            edited_block = edited.read()

        with open(temp_path, 'r', encoding='utf-8') as original:
            original_text = original.read()

        pattern = f"### BEGIN FILE: {tag}.*?### END FILE: {tag}"
        updated_text = re.sub(pattern, edited_block.strip(), original_text, flags=re.DOTALL)

        with open(temp_path, 'w', encoding='utf-8') as out:
            out.write(updated_text.strip() + "\n")
        os.remove(section_temp)

    elif choice == '2':
         new_file = os.path.expanduser(input("Enter full path of file to add: ").strip())
         if not os.path.exists(new_file) or not os.path.isfile(new_file):
            print("[❌] That is not a valid file.")
            os.remove(temp_path)
            return

         text = extract_text(new_file)
         file_name = os.path.basename(new_file)

         with open(temp_path, 'r', encoding='utf-8') as f:
            if f"### BEGIN FILE: {file_name}" in f.read():
                print(f"[⚠️] File '{file_name}' already exists in the database.")
                os.remove(temp_path)
                return

         if not text.strip():
            print("[❌] No extractable content found in the file.")
            os.remove(temp_path)
            return

         with open(temp_path, 'a', encoding='utf-8') as out:
            out.write(f"\n### BEGIN FILE: {file_name}\n")
            out.write(text.strip() + "\n")
            out.write(f"### END FILE: {file_name}\n")

         print(f"[+] '{file_name}' added to course. Changes staged.")


    elif choice == '3':
        for i, tag in enumerate(tags):
            print(f"{i+1}. {tag}")
        try:
            idx = int(input("Enter number of section to delete: ")) - 1
            if idx < 0 or idx >= len(tags):
                raise ValueError
        except ValueError:
            print("[❌] Invalid selection. Please enter a valid number.")
            os.remove(temp_path)
            return
        tag = tags[idx]

        with open(temp_path, 'r', encoding='utf-8') as original:
            original_text = original.read()

        pattern = f"### BEGIN FILE: {tag}.*?### END FILE: {tag}\\n?"
        updated_text = re.sub(pattern, "", original_text, flags=re.DOTALL)

        with open(temp_path, 'w', encoding='utf-8') as out:
            out.write(updated_text.strip() + "\n")

        print("[-] Section deleted.")

    else:
        os.remove(temp_path)
        return

    # Compare temp and original files
    with open(temp_path, 'r', encoding='utf-8') as tf, open(course_processed_path, 'r', encoding='utf-8') as of:
        if tf.read().strip() == of.read().strip():
            print("[ℹ️] No changes detected. Edit cancelled.")
            os.remove(temp_path)
            return

    password = getpass.getpass("Enter admin password to re-index course: ")
    if password != ADMIN_PASSWORD:
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        failed_path = os.path.join(FAILED_ENTRIES_DIR, f"{course_name}_failed_{timestamp}.txt")
        shutil.move(temp_path, failed_path)
        print(f"[❌] Incorrect password. Changes saved to {failed_path}")
        return

    shutil.move(temp_path, course_processed_path)

    with open(course_processed_path, 'r', encoding='utf-8') as f:
        processed_text = f.read()

    blocks = re.findall(r"### BEGIN FILE: (.*?)\n(.*?)### END FILE: .*?\n", processed_text, flags=re.DOTALL)
    chunks = []
    metadata = []
    for file_name, content in blocks:
        chunks.append(content.strip())
        metadata.append({
            "file_name": file_name.strip(),
            "course": course_name,
            "path": f"(processed entry)"
        })

    embedder = Embedder()
    vectors = embedder.encode(chunks)
    indexer = Indexer()
    indexer.add_to_index(vectors, chunks, metadata)
    indexer.save_index(course_name)

    print(f"[🔄] Course '{course_name}' re-indexed.")

def run_manager():
    while True:
        print("\n=== Vector DB Manager ===")
        print("1. View Courses")
        print("2. Create New Course")
        print("3. Edit Course")
        print("4. Delete Course (Admin)")
        print("5. Exit")

        choice = input("Choose an option: ")

        if choice == '1':
            courses = list_courses()
            print("\nCourses:")
            for course in courses:
                print(f" - {course}")

        elif choice == '2':
            name = input("Enter new course name: ").strip().lower().replace(" ", "_")
            folder = input("Enter full path to source folder: ").strip()
            if not os.path.exists(folder):
                print("[❌] Folder does not exist.")
            else:
                create_course(name, folder)

        elif choice == '3':
            name = input("Enter course name to edit: ").strip().lower().replace(" ", "_")
            edit_course(name)

        elif choice == '4':
            name = input("Enter course name to delete: ").strip().lower().replace(" ", "_")
            delete_course(name)

        elif choice == '5':
            break

        else:
            print("[❌] Invalid option.")


if __name__ == "__main__":
    run_manager()
