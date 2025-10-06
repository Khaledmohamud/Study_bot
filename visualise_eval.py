import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Load evaluation results
df = pd.read_csv("chatbot_eval_baseline.csv")

# Convert to numeric
df['time_sec'] = pd.to_numeric(df['time_sec'], errors='coerce')
df['distance'] = pd.to_numeric(df['distance'], errors='coerce')

# Create output directory
output_dir = "findings_baseline"
os.makedirs(output_dir, exist_ok=True)

# === 1. PASS/FAIL Breakdown ===
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x='result', hue='result', palette='Set2', legend=False)
plt.title("Test Result Breakdown (PASS/FAIL)")
plt.xlabel("Result")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig(f"{output_dir}/pass_fail_count.png")
plt.close()

# === 2. Pass/Fail by Type ===
plt.figure(figsize=(8, 4))
sns.countplot(data=df, x='type', hue='result', palette='Set1')
plt.title("Pass/Fail by Test Type")
plt.xlabel("Test Type")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig(f"{output_dir}/result_by_type.png")
plt.close()

# === 3. Distance Histogram ===
plt.figure(figsize=(6, 4))
sns.histplot(df['distance'].dropna(), bins=15, kde=True, color='skyblue')
plt.title("Vector DB Distance (Accepted Queries)")
plt.xlabel("Distance")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig(f"{output_dir}/distance_histogram.png")
plt.close()

# === 4. Response Time Histogram ===
plt.figure(figsize=(6, 4))
sns.histplot(df['time_sec'].dropna(), bins=15, kde=True, color='lightgreen')
plt.title("Model Response Times")
plt.xlabel("Time (seconds)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig(f"{output_dir}/response_time_histogram.png")
plt.close()

# === 5. Quality Grade Pie Chart ===
plt.figure(figsize=(6, 6))
quality_counts = df['quality'].value_counts()
plt.pie(quality_counts, labels=quality_counts.index, autopct='%1.1f%%', colors=sns.color_palette('pastel'))
plt.title("Response Quality Grades (A/B/C)")
plt.tight_layout()
plt.savefig(f"{output_dir}/quality_pie_chart.png")
plt.close()

# === 6. Save Failed Cases to TXT ===
failed_df = df[df["result"] == "FAIL"]
txt_path = os.path.join(output_dir, "failed_cases.txt")

with open(txt_path, "w", encoding="utf-8") as f:
    for _, row in failed_df.iterrows():
        f.write(f"=== TEST #{row['id']} ===\n")
        f.write(f"Type: {row['type']}\n")
        f.write(f"Query: {row['query']}\n")
        f.write(f"Expected: {row['expected']}\n")
        f.write(f"Got: {row['got']}\n")
        f.write(f"Distance: {row['distance']}\n")
        f.write(f"Quality: {row['quality']}\n\n")
        f.write("Full Response:\n")
        f.write(str(row['response']).strip() + "\n")
        f.write("-" * 40 + "\n\n")

print("✅ Visualizations complete.")
print(f"📁 All files saved in: {output_dir}/")
print(f"🛑 Failed cases written to: {txt_path}")
