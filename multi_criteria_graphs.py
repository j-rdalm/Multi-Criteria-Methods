import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import re
import os
from matplotlib.patches import Patch

# Create output folder next to this script
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGES_DIR = os.path.join(SCRIPT_DIR, "images")
os.makedirs(IMAGES_DIR, exist_ok=True)

# -----------------------------
# Data input (as provided)
# -----------------------------
data = {
    'TASK': [
        'A-1', 'A-2', 'A-3', 'A-4', 'A-5', 'A-6', 'A-7', 'A-8', 'A-9', 'A-10',
        'B-11', 'B-12', 'B-13', 'B-14', 'B-15',
        'C-16', 'C-17', 'C-18', 'C-19',
        'D-20', 'D-21', 'D-22', 'D-23',
        'E-24', 'E-25', 'E-26',
        'F-27', 'F-28', 'F-29', 'F-30',
        'G-31', 'G-32', 'G-33', 'G-34', 'G-35',
        'H-36', 'H-37', 'H-38', 'H-39'
    ],

    'TOPSIS': [
        61.9, 85.7, 71.4, 26.2, 35.7, 23.8, 52.4, 50.0, 88.1, 38.1,
        9.5, 81.0, 78.6, 59.5, 11.9, 83.3, 28.6, 73.8, 47.6, 16.7,
        76.2, 14.3, 92.9, 69.0, 7.1, 4.8, 90.5, 33.3, 21.4, 42.9,
        45.2, 2.4, 19.0, 31.0, 40.5, 54.8, 66.7, 57.1, 64.3
    ],

    'VIKOR': [
        69.0, 83.3, 81.0, 23.8, 28.6, 14.3, 50.0, 57.1, 90.5, 33.3,
        11.9, 78.6, 61.9, 54.8, 9.5, 76.2, 26.2, 85.7, 45.2, 31.0,
        73.8, 16.7, 92.9, 64.3, 7.1, 4.8, 88.1, 35.7, 21.4, 42.9,
        47.6, 2.4, 19.0, 40.5, 52.4, 59.5, 71.4, 38.1, 66.7
    ],

    'PROMETHEE': [
        76.2, 90.5, 59.5, 26.2, 42.9, 33.3, 64.3, 47.6, 85.7, 50.0,
        7.1, 61.9, 69.0, 73.8, 21.4, 83.3, 14.3, 71.4, 54.8, 38.1,
        66.7, 19.0, 88.1, 57.1, 9.5, 4.8, 78.6, 52.4, 16.7, 45.2,
        23.8, 2.4, 11.9, 28.6, 31.0, 35.7, 81.0, 40.5, 61.9
    ],

    'Fuzzy TOPSIS': [
        66.7, 92.9, 88.1, 52.4, 33.3, 31.0, 71.4, 78.6, 81.0, 61.9,
        42.9, 11.9, 38.1, 50.0, 9.5, 83.3, 19.0, 85.7, 28.6, 35.7,
        14.3, 4.8, 73.8, 40.5, 26.2, 2.4, 69.0, 57.1, 47.6, 23.8,
        16.7, 7.1, 45.2, 21.4, 54.8, 59.5, 64.3, 76.2, 90.5
    ],

    'ELECTRE': [
        71.4, 85.7, 61.9, 19.0, 35.7, 28.6, 52.4, 50.0, 81.0, 38.1,
        4.8, 66.7, 64.3, 54.8, 26.2, 83.3, 16.7, 76.2, 45.2, 31.0,
        69.0, 23.8, 81.0, 57.1, 11.9, 7.1, 78.6, 40.5, 14.3, 42.9,
        21.4, 2.4, 9.5, 21.4, 33.3, 47.6, 73.8, 31.0, 59.5
    ]
}

df = pd.DataFrame(data)
methods = ['TOPSIS', 'VIKOR', 'PROMETHEE', 'ELECTRE', 'Fuzzy TOPSIS']

# -----------------------------
# Sort tasks by ID (A-1, A-2, ..., A-10, ...)
# -----------------------------
def task_sort_key(task_id: str):
    m = re.match(r"^([A-Z]+)-(\d+)$", str(task_id).strip())
    if not m:
        return ("Z", 10**9)
    return (m.group(1), int(m.group(2)))

df = df.sort_values("TASK", key=lambda s: s.map(task_sort_key)).reset_index(drop=True)

# -----------------------------
# Category colors (same palette)
# -----------------------------
task_colors = {
    'A': '#E74C3C',
    'B': '#3498DB',
    'C': '#2ECC71',
    'D': '#F39C12',
    'E': '#9B59B6',
    'F': '#F1C40F',
    'G': '#1ABC9C',
    'H': '#34495E',
    'I': '#95A5A6'
}
df["Category"] = df["TASK"].str[0]
row_colors = df["Category"].map(task_colors).tolist()

# Summary metrics
df["Mean"] = df[methods].mean(axis=1)
df["Std"]  = df[methods].std(axis=1)

# Legend (category)
category_legend_elements = [
    Patch(facecolor=task_colors['A'], label='A: Assembly/Tightening'),
    Patch(facecolor=task_colors['B'], label='B: Cable Routing'),
    Patch(facecolor=task_colors['C'], label='C: Positioning'),
    Patch(facecolor=task_colors['D'], label='D: Insulation'),
    Patch(facecolor=task_colors['E'], label='E: Quality control'),
    Patch(facecolor=task_colors['F'], label='F: Welding'),
    Patch(facecolor=task_colors['G'], label='G: Filling Operations'),
    Patch(facecolor=task_colors['H'], label='H: Controls'),
    Patch(facecolor=task_colors['I'], label='I: Installation'),
]



# =============================================================================
# (a) Heatmap — independent figure
# =============================================================================
fig = plt.figure(figsize=(18, 6))
ax = fig.add_subplot(111)

heatmap_data = df[methods].to_numpy().T  # (4, n_tasks)
im = ax.imshow(heatmap_data, aspect='auto', vmin=0, vmax=100, cmap='RdYlGn_r')

ax.set_yticks(range(len(methods)))
ax.set_yticklabels(['TOPSIS', 'VIKOR', 'PROMETHEE', 'ELECTRE', 'Fuzzy TOPSIS'], fontsize=10)
ax.set_xticks(range(len(df)))
ax.set_xticklabels(df['TASK'], rotation=90, fontsize=8)
#ax.set_title('Heatmap of normalized scores (R nom)', fontsize=13, fontweight='bold', pad=10)
ax.set_xlabel('Task ID', fontsize=10)

cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
cbar.set_label('Risk score (%)', rotation=270, labelpad=18)

# Separators between categories
for i in range(1, len(df)):
    if df.loc[i, "Category"] != df.loc[i-1, "Category"]:
        ax.axvline(i - 0.5, color="black", linewidth=0.6, alpha=0.5)

plt.tight_layout()
plt.savefig(os.path.join(IMAGES_DIR, "heatmap.png"), dpi=150, bbox_inches="tight")
plt.close()


# =============================================================================
# (b) Parallel coordinates — independent figure (NO THRESHOLD VERSION)
# =============================================================================
fig = plt.figure(figsize=(12, 6))
ax = fig.add_subplot(111)

x_pos = np.arange(len(methods))
top_n = 12  # number of tasks to display

# --- OPTION 1: Only top N tasks by mean (CURRENT ACTIVE) ---
to_show = df.nlargest(top_n, "Mean").reset_index(drop=True)

# --- OPTION 2: (OLD LOGIC WITH THRESHOLD) ---
# threshold = 80
# candidate = df[(df[methods] >= threshold).any(axis=1)]
# top_mean  = df.nlargest(top_n, "Mean")
# to_show   = pd.concat([candidate, top_mean]).drop_duplicates(subset=["TASK"]).reset_index(drop=True)

# --- OPTION 3: Show ALL tasks (not recommended if too many) ---
# to_show = df.copy()

# =============================================================================
# Plot lines
# =============================================================================
for _, row in to_show.iterrows():
    ax.plot(
        x_pos,
        [row[m] for m in methods],
        linewidth=2,
        alpha=0.7,
        color=task_colors[row["Category"]],
    )

# =============================================================================
# Axes formatting
# =============================================================================
ax.set_xticks(x_pos)
ax.set_xticklabels(['TOPSIS', 'VIKOR', 'PROMETHEE', 'ELECTRE', 'Fuzzy TOPSIS'], fontsize=10)
ax.set_ylabel('Normalized Risk Score (%)', fontsize=10)
ax.grid(True, axis='y', alpha=0.25)
ax.set_ylim(0, 105)

# =============================================================================
# Legend (only categories present in plotted data)
# =============================================================================
category_labels = {
    'A': 'A: Assembly/Tightening',
    'B': 'B: Cable Routing',
    'C': 'C: Positioning',
    'D': 'D: Insulation',
    'E': 'E: Quality control',
    'F': 'F: Welding',
    'G': 'G: Filling Operations',
    'H': 'H: Controls',
    'I': 'I: Installation',
}

present_cats = sorted(to_show["Category"].unique())
legend_handles = [
    Patch(facecolor=task_colors[c], label=category_labels.get(c, c))
    for c in present_cats
]

ax.legend(handles=legend_handles, loc='upper left',
          bbox_to_anchor=(1.02, 1.0), frameon=False, fontsize=9)

# =============================================================================
# Save figure
# =============================================================================
plt.tight_layout()
plt.savefig(os.path.join(IMAGES_DIR, "parallel_coordinates_no_threshold.png"),
            dpi=150, bbox_inches="tight")
plt.close()

# =============================================================================
# (c) Mean vs variability scatter — independent figure
# =============================================================================
fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111)

ax.scatter(df["Mean"], df["Std"], c=row_colors, s=140, alpha=0.75,
           edgecolors='black', linewidth=0.8)

ax.set_xlabel('Mean risk score across methods (%)', fontsize=10)
ax.set_ylabel('Standard deviation across methods', fontsize=10)
#ax.set_title('Method agreement: central tendency vs disagreement', fontsize=13, fontweight='bold', pad=10)
ax.grid(True, alpha=0.25)
ax.set_xlim(0, 100)

# annotate ALL points
for _, row in df.iterrows():
    ax.annotate(row["TASK"], 
                (row["Mean"], row["Std"]),
                fontsize=8,
                xytext=(6, 6),
                textcoords='offset points',
                alpha=0.9)

ax.legend(handles=category_legend_elements, loc='upper left',
          bbox_to_anchor=(1.02, 1.0), frameon=False, fontsize=9)

plt.tight_layout()
plt.savefig(os.path.join(IMAGES_DIR, "scatter_mean_std.png"), dpi=150, bbox_inches="tight")
plt.close()


# =============================================================================
# (d) Category mean scores by method — independent figure
# =============================================================================
fig = plt.figure(figsize=(12, 6))
ax = fig.add_subplot(111)

cats = sorted(df["Category"].unique())
x = np.arange(len(cats))
width = 0.18

for i, method in enumerate(methods):
    vals = [df.loc[df["Category"] == c, method].mean() for c in cats]
    ax.bar(x + (i - 1.5)*width, vals, width, label=method, alpha=0.85)

ax.set_xlabel('Task category', fontsize=10)
ax.set_ylabel('Mean normalized risk score (%)', fontsize=10)
#ax.set_title('Category-level mean scores by MCDM method', fontsize=13, fontweight='bold', pad=10)
ax.set_xticks(x)
ax.set_xticklabels(cats, fontsize=10)
ax.grid(True, axis='y', alpha=0.25)
ax.set_ylim(0, 100)
ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1.0), frameon=False, fontsize=9)

plt.tight_layout()
plt.savefig(os.path.join(IMAGES_DIR, "category_bar.png"), dpi=150, bbox_inches="tight")
plt.close()


# =============================================================================
# (e) Radar chart (spider) — additional figure
#     Radar of category-level mean scores by method
# =============================================================================
# Compute category means
cat_means = df.groupby("Category")[methods].mean().reindex(cats)

# Radar setup
N = len(cats)
angles = np.linspace(0, 2*np.pi, N, endpoint=False).tolist()
angles += angles[:1]  # close the loop

fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, polar=True)

# Axis labels
ax.set_theta_offset(np.pi / 2)
ax.set_theta_direction(-1)
ax.set_xticks(angles[:-1])
ax.set_xticklabels(cats, fontsize=11)

# Radial scale
ax.set_ylim(0, 100)
ax.set_yticks([20, 40, 60, 80, 100])
ax.set_yticklabels(['20', '40', '60', '80', '100'], fontsize=9)
ax.grid(True, alpha=0.25)

# Plot each method as one polygon
for method in methods:
    values = cat_means[method].tolist()
    values += values[:1]  # close loop
    ax.plot(angles, values, linewidth=2, label=method)
    ax.fill(angles, values, alpha=0.08)

#ax.set_title('Radar chart: category-level mean risk scores by method',fontsize=13, fontweight='bold', pad=20)
ax.legend(loc='upper left', bbox_to_anchor=(1.05, 1.05), frameon=False)

plt.tight_layout()
plt.savefig(os.path.join(IMAGES_DIR, "radar_category.png"), dpi=150, bbox_inches="tight")
plt.close()

# =============================================================================
# (g) Radar chart invertido: eixos = tarefas, linhas = métodos
# =============================================================================
tasks = df["TASK"].tolist()
N = len(tasks)

angles = np.linspace(0, 2*np.pi, N, endpoint=False).tolist()
angles += angles[:1]  # fechar loop

fig = plt.figure(figsize=(18, 12))
ax = fig.add_subplot(111, polar=True)

ax.set_theta_offset(np.pi / 2)
ax.set_theta_direction(-1)

# Eixos = tarefas
ax.set_xticks(angles[:-1])
ax.set_xticklabels(tasks, fontsize=7)

# Escala radial
ax.set_ylim(0, 100)
ax.set_yticks([20, 40, 60, 80, 100])
ax.set_yticklabels(['20', '40', '60', '80', '100'], fontsize=9)
ax.grid(True, alpha=0.25)

# Linhas = métodos
for method in methods:
    values = df[method].tolist()
    values += values[:1]
    ax.plot(angles, values, linewidth=2, alpha=0.85, label=method)
    ax.fill(angles, values, alpha=0.06)

#ax.set_title('Radar chart: tarefas nos eixos, métodos como linhas',fontsize=14, fontweight='bold', pad=25)

ax.legend(loc='upper left', bbox_to_anchor=(1.05, 1.05), frameon=False, fontsize=10)

plt.tight_layout()
plt.savefig(os.path.join(IMAGES_DIR, "radar_tasks.png"), dpi=150, bbox_inches="tight")
plt.close()




# -----------------------------
# Statistics (clean printout)
# -----------------------------
print("="*80)
print("SUMMARY STATISTICS")
print("="*80)

print("\nCorrelation matrix (Pearson):")
print(df[methods].corr().round(3))

print("\nTop 10 tasks by mean score:")
print(df[["TASK", "Mean", "Std"]].sort_values("Mean", ascending=False).head(10).to_string(index=False))

print("\nTop 10 tasks by disagreement (Std):")
print(df[["TASK", "Mean", "Std"]].sort_values("Std", ascending=False).head(10).to_string(index=False))