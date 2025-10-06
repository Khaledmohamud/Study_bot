import tkinter as tk
from tkinter import filedialog, simpledialog, messagebox, scrolledtext
import os
import getpass
from config import EMBEDDINGS_DIR, RAW_DATA_DIR, ADMIN_PASSWORD, PROCESSED_DATA_DIR, FAILED_ENTRIES_DIR
from utils.parser import extract_text
from utils.embedder import Embedder
from utils.indexer import Indexer
import shutil
import re
import time


class VectorDBManagerGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Vector DB Manager")
        self.main_frame = tk.Frame(root)
        self.main_frame.pack(fill="both", expand=True)
        self.build_main_menu()

    def clear_frame(self):
        for widget in self.main_frame.winfo_children():
            widget.destroy()

    def build_main_menu(self):
        self.clear_frame()

        tk.Label(self.main_frame, text="Vector DB Manager", font=("Helvetica", 18)).pack(pady=10)

        tk.Button(self.main_frame, text="View Courses", command=self.view_courses, width=30).pack(pady=5)
        tk.Button(self.main_frame, text="Create New Course", command=self.create_course, width=30).pack(pady=5)
        tk.Button(self.main_frame, text="Edit Course", command=self.edit_course_menu, width=30).pack(pady=5)
        tk.Button(self.main_frame, text="Delete Course", command=self.delete_course, width=30).pack(pady=5)
        tk.Button(self.main_frame, text="Exit", command=self.root.quit, width=30).pack(pady=20)

    def list_courses(self):
        ignore = {"faiss_index", "__pycache__", ".DS_Store"}
        return [c for c in os.listdir(EMBEDDINGS_DIR) if os.path.isdir(os.path.join(EMBEDDINGS_DIR, c)) and c not in ignore]

    def view_courses(self):
        self.clear_frame()

        tk.Label(self.main_frame, text="Courses:", font=("Helvetica", 16)).pack(pady=10)
        courses = self.list_courses()
        for course in courses:
            tk.Label(self.main_frame, text=course).pack()

        tk.Button(self.main_frame, text="Back", command=self.build_main_menu).pack(pady=20)

    def create_course(self):
        self.clear_frame()

        tk.Label(self.main_frame, text="Create New Course", font=("Helvetica", 16)).pack(pady=10)

        tk.Label(self.main_frame, text="Course Name:").pack()
        name_entry = tk.Entry(self.main_frame)
        name_entry.pack(pady=5)

        def pick_folder():
            folder = filedialog.askdirectory()
            folder_entry.delete(0, tk.END)
            folder_entry.insert(0, folder)

        tk.Button(self.main_frame, text="Select Source Folder", command=pick_folder).pack(pady=5)
        folder_entry = tk.Entry(self.main_frame, width=50)
        folder_entry.pack(pady=5)

        def submit():
            name = name_entry.get().strip().lower().replace(" ", "_")
            folder = folder_entry.get().strip()
            if not os.path.exists(folder):
                messagebox.showerror("Error", "Folder does not exist.")
                return
            self.create_course_logic(name, folder)
            messagebox.showinfo("Success", f"Course '{name}' created.")
            self.build_main_menu()

        tk.Button(self.main_frame, text="Create", command=submit).pack(pady=10)
        tk.Button(self.main_frame, text="Back", command=self.build_main_menu).pack(pady=10)

    def create_course_logic(self, course_name, source_folder):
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
                metadata.append({"file_name": file, "course": course_name, "path": full_path})

        if chunks:
            embedder = Embedder()
            vectors = embedder.encode(chunks)
            indexer = Indexer()
            indexer.add_to_index(vectors, chunks, metadata)
            indexer.save_index(course_name)

    def edit_course_menu(self):
        self.clear_frame()

        tk.Label(self.main_frame, text="Select Course to Edit", font=("Helvetica", 16)).pack(pady=10)
        courses = self.list_courses()
        course_var = tk.StringVar()
        course_dropdown = tk.OptionMenu(self.main_frame, course_var, *courses)
        course_dropdown.pack(pady=10)

        def select_course():
            course = course_var.get()
            if course:
                self.edit_course(course)

        tk.Button(self.main_frame, text="Edit", command=select_course).pack(pady=10)
        tk.Button(self.main_frame, text="Back", command=self.build_main_menu).pack(pady=10)

    def edit_course(self, course_name):
        self.clear_frame()
        course_path = os.path.join(PROCESSED_DATA_DIR, f"{course_name}.txt")

        if not os.path.exists(course_path):
            messagebox.showerror("Error", "Processed file does not exist.")
            self.build_main_menu()
            return

        with open(course_path, 'r', encoding='utf-8') as f:
            self.content = f.read()

        self.sections = re.findall(r"### BEGIN FILE: (.*?)\n(.*?)### END FILE: .*?\n", self.content, flags=re.DOTALL)
        self.course_name = course_name

        tk.Label(self.main_frame, text=f"Editing: {course_name}", font=("Helvetica", 16)).pack(pady=10)

        self.section_listbox = tk.Listbox(self.main_frame, width=50)
        for section, _ in self.sections:
            self.section_listbox.insert(tk.END, section)
        self.section_listbox.pack(pady=5)

        tk.Button(self.main_frame, text="Edit Section", command=self.edit_section).pack(pady=5)
        tk.Button(self.main_frame, text="Delete Section", command=self.delete_section).pack(pady=5)
        tk.Button(self.main_frame, text="Add Section", command=self.add_section).pack(pady=5)
        tk.Button(self.main_frame, text="Back", command=self.build_main_menu).pack(pady=20)

    def edit_section(self):
        selection = self.section_listbox.curselection()
        if not selection:
            messagebox.showerror("Error", "No section selected.")
            return

        idx = selection[0]
        section_name, section_content = self.sections[idx]

        edit_window = tk.Toplevel(self.root)
        edit_window.title(f"Editing {section_name}")

        text_area = scrolledtext.ScrolledText(edit_window, width=80, height=20)
        text_area.pack(padx=10, pady=10)
        text_area.insert(tk.END, section_content.strip())

        def save_edit():
            new_content = text_area.get("1.0", tk.END).strip()
            self.sections[idx] = (section_name, new_content)
            self.save_course()
            edit_window.destroy()

        tk.Button(edit_window, text="Save Changes", command=save_edit).pack(pady=5)

    def delete_section(self):
        selection = self.section_listbox.curselection()
        if not selection:
            messagebox.showerror("Error", "No section selected.")
            return
        idx = selection[0]
        self.sections.pop(idx)
        self.save_course()
        self.edit_course(self.course_name)

    def add_section(self):
        file_path = filedialog.askopenfilename()
        if not file_path:
            return

        text = extract_text(file_path)
        file_name = os.path.basename(file_path)
        self.sections.append((file_name, text.strip()))
        self.save_course()
        self.edit_course(self.course_name)

    def save_course(self):
        password = simpledialog.askstring("Admin", "Enter admin password:", show='*')
        if password != ADMIN_PASSWORD:
            messagebox.showerror("Error", "Incorrect password.")
            return

        out_path = os.path.join(PROCESSED_DATA_DIR, f"{self.course_name}.txt")
        with open(out_path, 'w', encoding='utf-8') as out:
            for name, content in self.sections:
                out.write(f"### BEGIN FILE: {name}\n{content}\n### END FILE: {name}\n\n")

        chunks = [content.strip() for _, content in self.sections]
        metadata = [{"file_name": name.strip(), "course": self.course_name, "path": "(processed entry)"} for name, _ in self.sections]

        embedder = Embedder()
        vectors = embedder.encode(chunks)
        indexer = Indexer()
        indexer.add_to_index(vectors, chunks, metadata)
        indexer.save_index(self.course_name)

        messagebox.showinfo("Success", f"Course '{self.course_name}' updated and re-indexed.")

    def delete_course(self):
        self.clear_frame()

        tk.Label(self.main_frame, text="Select Course to Delete", font=("Helvetica", 16)).pack(pady=10)
        courses = self.list_courses()
        course_var = tk.StringVar()
        course_dropdown = tk.OptionMenu(self.main_frame, course_var, *courses)
        course_dropdown.pack(pady=10)

        def confirm_delete():
            course = course_var.get()
            if not course:
                return
            password = simpledialog.askstring("Admin", "Enter admin password:", show='*')
            if password != ADMIN_PASSWORD:
                messagebox.showerror("Error", "Incorrect password.")
                return
            embed_path = os.path.join(EMBEDDINGS_DIR, course)
            processed_path = os.path.join(PROCESSED_DATA_DIR, f"{course}.txt")

            shutil.rmtree(embed_path, ignore_errors=True)
            if os.path.exists(processed_path):
                os.remove(processed_path)

            messagebox.showinfo("Deleted", f"Course '{course}' deleted.")
            self.build_main_menu()

        tk.Button(self.main_frame, text="Delete", command=confirm_delete).pack(pady=10)
        tk.Button(self.main_frame, text="Back", command=self.build_main_menu).pack(pady=10)


if __name__ == "__main__":
    root = tk.Tk()
    app = VectorDBManagerGUI(root)
    root.mainloop()
