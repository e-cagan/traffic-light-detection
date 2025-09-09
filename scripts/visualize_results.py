import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Load CSVs
det_df = pd.read_csv("detections.csv")      # frame_idx,time_s,class,conf,x1,y1,x2,y2
frame_df = pd.read_csv("frame_status.csv")  # frame_idx,time_s,status,raw_class,raw_conf

# Basic cleaning / typing
# Strip whitespace in column names and values
det_df.columns = [c.strip() for c in det_df.columns]
frame_df.columns = [c.strip() for c in frame_df.columns]

for col in ("class",):
    if col in det_df.columns:
        det_df[col] = det_df[col].astype(str).str.strip()

for col in ("status", "raw_class"):
    if col in frame_df.columns:
        frame_df[col] = frame_df[col].astype(str).str.strip()

# Coerce numerics
for col in ("conf", "time_s", "x1", "y1", "x2", "y2"):
    if col in det_df.columns:
        det_df[col] = pd.to_numeric(det_df[col], errors="coerce")

for col in ("time_s", "raw_conf"):
    if col in frame_df.columns:
        frame_df[col] = pd.to_numeric(frame_df[col], errors="coerce")

# Drop obvious empty rows
det_df = det_df.dropna(subset=["conf", "time_s"])
frame_df = frame_df.dropna(subset=["time_s"])

# Sort by time
det_df = det_df.sort_values("time_s").reset_index(drop=True)
frame_df = frame_df.sort_values("time_s").reset_index(drop=True)

# Detection-level plots
# 1) Confidence distribution per class
if not det_df.empty:
    plt.figure(figsize=(8, 5))
    for cls, group in det_df.groupby("class"):
        # Skip NaN conf just in case
        vals = group["conf"].dropna()
        if len(vals):
            plt.hist(vals, bins=20, alpha=0.5, label=cls)
    plt.xlabel("Confidence")
    plt.ylabel("Count")
    plt.title("Detection Confidence Distribution")
    plt.legend()
    plt.tight_layout()
    Path("plots").mkdir(exist_ok=True)
    plt.savefig("plots/conf_hist_per_class.png", dpi=150)
    plt.close()

# 2) Number of detections per class
if not det_df.empty:
    plt.figure(figsize=(6, 4))
    det_df["class"].value_counts().plot(kind="bar")
    plt.title("Total Detections per Class")
    plt.xlabel("Class")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig("plots/det_count_per_class.png", dpi=150)
    plt.close()

# Frame-level plots
# (comment out ffill if you don't want propagation)
if "status" in frame_df.columns:
    frame_df["status"] = frame_df["status"].replace({"nan": np.nan})
    frame_df["status"] = frame_df["status"].fillna("UNK")

# Map statuses to numeric codes for plotting
status_order = ["STOP", "READY", "GO", "UNK"]
status_to_code = {s: i for i, s in enumerate(status_order)}
code_to_status = {i: s for s, i in status_to_code.items()}

frame_df["status_code"] = frame_df["status"].map(status_to_code).fillna(status_to_code["UNK"]).astype(int)

# 3) Timeline of statuses (as codes)
if not frame_df.empty:
    plt.figure(figsize=(12, 3))
    # Use a step-like scatter so we don't hit categorical issues
    plt.scatter(frame_df["time_s"], frame_df["status_code"], s=10, alpha=0.7)
    plt.yticks(list(code_to_status.keys()), [code_to_status[i] for i in code_to_status.keys()])
    plt.title("Frame Status Over Time")
    plt.xlabel("Time (s)")
    plt.ylabel("Status")
    plt.tight_layout()
    plt.savefig("plots/status_timeline.png", dpi=150)
    plt.close()

# 4) Raw confidence over time per chosen status
if "raw_conf" in frame_df.columns:
    plt.figure(figsize=(10, 4))
    for st, group in frame_df.groupby("status"):
        vals = group.dropna(subset=["raw_conf"])
        if not vals.empty:
            plt.plot(vals["time_s"], vals["raw_conf"], label=st)
    plt.title("Frame-level Raw Confidence Over Time")
    plt.xlabel("Time (s)")
    plt.ylabel("Confidence")
    plt.legend()
    plt.tight_layout()
    plt.savefig("plots/raw_conf_timeline.png", dpi=150)
    plt.close()

print("Saved plots under ./plots/")
