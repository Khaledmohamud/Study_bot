import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Load CSVs
df_baseline = pd.read_csv("chatbot_eval_baseline.csv")
df_main = pd.read_csv("chatbot_eval.csv")

# Filter accepted queries only
baseline_accepted = df_baseline[df_baseline["got"] == "accept"]
main_accepted = df_main[df_main["got"] == "accept"]

# Create output folders
baseline_dir = "baseline_findings"
main_dir = "main_findings"
os.makedirs(baseline_dir, exist_ok=True)
os.makedirs(main_dir, exist_ok=True)

# === INDIVIDUAL HISTOGRAMS ===
plt.figure(figsize=(6, 4))
sns.histplot(baseline_accepted["distance"], kde=True, bins=20, color="red")
plt.title("Baseline: Distance of Accepted Queries")
plt.xlabel("Vector Distance")
plt.ylabel("Query Count")
plt.tight_layout()
plt.savefig(f"{baseline_dir}/baseline_accepted_histogram.png")
plt.close()

plt.figure(figsize=(6, 4))
sns.histplot(main_accepted["distance"], kde=True, bins=20, color="green")
plt.title("Upgraded: Distance of Accepted Queries")
plt.xlabel("Vector Distance")
plt.ylabel("Query Count")
plt.tight_layout()
plt.savefig(f"{main_dir}/upgraded_accepted_histogram.png")
plt.close()

# === INDIVIDUAL BOXPLOTS ===
plt.figure(figsize=(4, 6))
sns.boxplot(y=baseline_accepted["distance"], color="red")
plt.title("Baseline: Distance Spread")
plt.ylabel("Distance")
plt.tight_layout()
plt.savefig(f"{baseline_dir}/baseline_boxplot.png")
plt.close()

plt.figure(figsize=(4, 6))
sns.boxplot(y=main_accepted["distance"], color="green")
plt.title("Upgraded: Distance Spread")
plt.ylabel("Distance")
plt.tight_layout()
plt.savefig(f"{main_dir}/upgraded_boxplot.png")
plt.close()

# === COMBINED HISTOGRAM ===
plt.figure(figsize=(8, 4))
sns.histplot(baseline_accepted["distance"], color="red", label="Baseline", kde=True, bins=20)
sns.histplot(main_accepted["distance"], color="green", label="Upgraded", kde=True, bins=20)
plt.title("Accepted Query Distance Comparison")
plt.xlabel("Vector Distance")
plt.ylabel("Query Count")
plt.legend()
plt.tight_layout()
plt.savefig(f"{baseline_dir}/accepted_distance_comparison.png")
plt.close()

# === COMBINED BOXPLOT ===
plt.figure(figsize=(6, 4))
combined_df = pd.concat([
    baseline_accepted[["distance"]].assign(System="Baseline"),
    main_accepted[["distance"]].assign(System="Upgraded")
])
sns.boxplot(data=combined_df, x="System", y="distance", palette="Set2")
plt.title("Distance Spread of Accepted Queries")
plt.tight_layout()
plt.savefig(f"{main_dir}/accepted_distance_boxplot.png")
plt.close()

# === Save data tables ===
baseline_accepted.to_csv(f"{baseline_dir}/accepted_queries.csv", index=False)
main_accepted.to_csv(f"{main_dir}/accepted_queries.csv", index=False)

print("✅ Full visualizations saved.")
print(f"📁 Baseline outputs in: {baseline_dir}/")
print(f"📁 Main outputs in: {main_dir}/")
