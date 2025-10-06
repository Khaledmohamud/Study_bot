import os
import shutil
import streamlit as st
import getpass
from utils.parser import extract_text
from utils.embedder import Embedder
from utils.indexer import Indexer
from config import (
    EMBEDDINGS_DIR, PROCESSED_DATA_DIR, FAILED_ENTRIES_DIR,
    ADMIN_PASSWORD
)

st.set_page_config(page_title="Vector DB Manager", layout="wide", page_icon="📚")
embedder = Embedder()

def list_courses():
    ignore = {"faiss_index", "__pycache__", ".DS_Store"}
    return [c for c in os.listdir(EMBEDDINGS_DIR) if os.path.isdir(os.path.join(EMBEDDINGS_DIR, c)) and c not in ignore]

def get_course_path(course_name):
    return os.path.join(PROCESSED_DATA_DIR, f"{course_name}.txt")

def parse_course_sections(course_name):
    path = get_course_path(course_name)
    if not os.path.exists(path): return {}
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()
    import re
    matches = re.findall(r"### BEGIN FILE: (.*?)\n(.*?)### END FILE: .*?\n", content, re.DOTALL)
    return {name.strip(): body.strip() for name, body in matches}

def save_course_sections(course_name, section_map):
    temp_path = os.path.join(PROCESSED_DATA_DIR, f"temp_{course_name}.txt")
    with open(temp_path, "w", encoding="utf-8") as out:
        for name, body in section_map.items():
            out.write(f"### BEGIN FILE: {name}\n{body.strip()}\n### END FILE: {name}\n\n")
    return temp_path

def reindex_course(course_name, section_map):
    chunks = list(section_map.values())
    metadata = [{"file_name": name, "course": course_name, "path": f"(web edited)"} for name in section_map]

    vectors = embedder.encode(chunks)
    indexer = Indexer()
    indexer.add_to_index(vectors, chunks, metadata)
    indexer.save_index(course_name)

def password_check():
    return st.text_input("Enter admin password:", type="password") == ADMIN_PASSWORD

# === Sidebar Navigation ===
st.sidebar.title("📘 Vector DB Manager")
page = st.sidebar.radio("Actions", ["📂 View/Edit Courses", "➕ Create Course", "🗑️ Delete Course", "🔄 Re-index Course"])

# === View/Edit ===
if page == "📂 View/Edit Courses":
    st.title("🛠️ Course Content Editor")
    courses = list_courses()
    selected_course = st.selectbox("Select a course to manage", courses)

    if selected_course:
        section_map = parse_course_sections(selected_course)
        section_names = list(section_map.keys())

        selected_section = st.selectbox("Choose section to edit", section_names)
        content = section_map[selected_section]
        new_content = st.text_area(f"Editing {selected_section}", value=content, height=300)

        st.write("### Actions:")
        col1, col2, col3 = st.columns(3)

        with col1:
            if st.button("💾 Save Changes"):
                if password_check():
                    section_map[selected_section] = new_content
                    temp_path = save_course_sections(selected_course, section_map)
                    shutil.move(temp_path, get_course_path(selected_course))
                    reindex_course(selected_course, section_map)
                    st.success("Changes saved & re-indexed.")
                else:
                    st.error("❌ Incorrect password.")

        with col2:
            if st.button("➕ Add Section"):
                uploaded_file = st.file_uploader("Upload new file", type=["pdf", "docx", "txt"], key="add_file")
                if uploaded_file and password_check():
                    name = uploaded_file.name
                    content = extract_text(uploaded_file)
                    if name not in section_map:
                        section_map[name] = content.strip()
                        temp_path = save_course_sections(selected_course, section_map)
                        shutil.move(temp_path, get_course_path(selected_course))
                        reindex_course(selected_course, section_map)
                        st.success(f"{name} added & indexed.")
                    else:
                        st.warning("Section already exists.")

        with col3:
            if st.button("🗑️ Delete Section"):
                if password_check():
                    section_map.pop(selected_section, None)
                    temp_path = save_course_sections(selected_course, section_map)
                    shutil.move(temp_path, get_course_path(selected_course))
                    reindex_course(selected_course, section_map)
                    st.warning(f"{selected_section} removed.")
                else:
                    st.error("❌ Incorrect password.")

# === Create ===
elif page == "➕ Create Course":
    st.title("➕ Create a New Course")
    course_name = st.text_input("New course name:")
    folder_path = st.text_input("Full path to source folder:")

    if st.button("Create Course"):
        if not os.path.isdir(folder_path):
            st.error("Invalid folder path.")
        else:
            chunks, metadata = [], []
            processed_path = get_course_path(course_name)
            os.makedirs(os.path.join(EMBEDDINGS_DIR, course_name), exist_ok=True)

            with open(processed_path, "w", encoding="utf-8") as out:
                for file in os.listdir(folder_path):
                    full = os.path.join(folder_path, file)
                    if os.path.isfile(full):
                        content = extract_text(full)
                        if content.strip():
                            out.write(f"### BEGIN FILE: {file}\n{content.strip()}\n### END FILE: {file}\n\n")
                            chunks.append(content.strip())
                            metadata.append({
                                "file_name": file,
                                "course": course_name,
                                "path": full
                            })

            if chunks:
                vectors = embedder.encode(chunks)
                indexer = Indexer()
                indexer.add_to_index(vectors, chunks, metadata)
                indexer.save_index(course_name)
                st.success(f"Course '{course_name}' created and indexed.")

# === Delete ===
elif page == "🗑️ Delete Course":
    st.title("🗑️ Delete a Course")
    courses = list_courses()
    selected_course = st.selectbox("Choose course to delete", courses)

    if st.button("Confirm Delete"):
        if password_check():
            shutil.rmtree(os.path.join(EMBEDDINGS_DIR, selected_course), ignore_errors=True)
            if os.path.exists(get_course_path(selected_course)):
                os.remove(get_course_path(selected_course))
            st.warning(f"'{selected_course}' has been deleted.")
        else:
            st.error("❌ Incorrect password.")

# === Reindex ===
elif page == "🔄 Re-index Course":
    st.title("🔄 Re-index a Course")
    courses = list_courses()
    selected_course = st.selectbox("Select course to re-index", courses)

    if st.button("Re-index Now"):
        if password_check():
            section_map = parse_course_sections(selected_course)
            reindex_course(selected_course, section_map)
            st.success(f"Course '{selected_course}' re-indexed.")
        else:
            st.error("❌ Incorrect password.")
