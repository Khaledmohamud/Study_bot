import os
from utils.parser import extract_text

def process_folder(input_folder, output_file):
    supported_exts = {'.pdf', '.docx', '.txt'}
    extracted_docs = []

    for filename in os.listdir(input_folder):
        file_path = os.path.join(input_folder, filename)

        # Skip non-files
        if not os.path.isfile(file_path):
            continue

        # Extract text
        print(f"\n[PROCESSING] {filename}")
        text = extract_text(file_path)

        if text.strip():
            extracted_docs.append(f"--- {filename} ---\n{text.strip()}\n")

    if extracted_docs:
        output_path = os.path.join("data", "processed", output_file)
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        with open(output_path, "w", encoding="utf-8") as f:
            f.write("\n\n".join(extracted_docs))

        print(f"\n✅ All extracted text saved to: {output_path}")
    else:
        print("\n⚠️ No text extracted from the folder.")

if __name__ == "__main__":
    input_folder = input("📁 Enter the full path to the folder with your files: ").strip()
    output_name = input("📝 Enter a name for the output .txt file (e.g., 'combined.txt'): ").strip()

    if not output_name.endswith(".txt"):
        output_name += ".txt"

    if not os.path.exists(input_folder):
        print("❌ Folder does not exist. Please check the path and try again.")
    else:
        process_folder(input_folder, output_name)
