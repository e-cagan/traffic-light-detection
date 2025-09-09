import pandas as pd
import matplotlib.pyplot as plt

# Load the validation results CSV
# Format: Class,Images,Instances,Box-P,Box-R,Box-F1,mAP50,mAP50-95
df = pd.read_csv("results.csv")

# Select metrics including Box-F1
metrics = ["Box-P", "Box-R", "Box-F1", "mAP50", "mAP50-95"]

# Create a grouped bar chart
plt.figure(figsize=(12, 6))
bar_width = 0.15
x = range(len(df))

for i, metric in enumerate(metrics):
    plt.bar(
        [p + i * bar_width for p in x],
        df[metric],
        width=bar_width,
        label=metric
    )

# Set x-axis ticks and labels
plt.xticks([p + bar_width * (len(metrics) - 1) / 2 for p in x], df["Class"])
plt.ylabel("Score")
plt.ylim(0, 1.1)  # metrics are between 0 and 1
plt.title("Traffic Light Detection - Validation Metrics")
plt.legend()
plt.grid(axis="y", linestyle="--", alpha=0.6)

# Save and show
plt.tight_layout()
plt.savefig("val_metrics.png", dpi=300)
plt.show()
