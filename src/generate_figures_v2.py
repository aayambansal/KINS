"""Generate all scientific figures for the NeurIPS paper — v2 with 23 models."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import os

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
    'font.size': 9,
    'axes.labelsize': 10,
    'axes.titlesize': 10,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'legend.fontsize': 7,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05,
    'axes.linewidth': 0.8,
})

OUTDIR = os.path.expanduser("~/Desktop/VStudio/#research-repos/abstention-work/paper/figures")
os.makedirs(OUTDIR, exist_ok=True)

# Colors (colorblind-friendly)
C_FAMILIES = {
    'qwen': '#2166ac', 'qwen3': '#4393c3', 'qwen3-moe': '#92c5de',
    'mistral': '#b2182b', 'smollm': '#1b7837', 'olmo': '#d95f02',
    'falcon': '#e7298a', 'falcon-mamba': '#984ea3',
    'deepseek': '#ff7f00', 'yi': '#a65628',
}
C_PROBE = '#2166ac'
C_ENCODER = '#4393c3'
C_PROMPTED = '#d6604d'
C_BASELINE = '#999999'

# ═══════════════════════════════════════════════════════════════
# FIGURE 1: Scaling curve — ALL 23 models
# ═══════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(5.5, 3.2))

models = [
    # (name, params_B, exact%, family)
    ("SmolLM2-0.36B", 0.36, 94.9, "smollm"),
    ("Qwen2.5-0.5B", 0.49, 99.0, "qwen"),
    ("Qwen3-0.6B", 0.60, 93.9, "qwen3"),
    ("OLMo-2-1B", 1.48, 92.9, "olmo"),
    ("Qwen2.5-1.5B", 1.54, 96.0, "qwen"),
    ("SmolLM2-1.7B", 1.71, 93.9, "smollm"),
    ("Qwen3-1.7B", 1.72, 93.9, "qwen3"),
    ("DS-R1-Qwen-1.5B", 1.78, 92.9, "deepseek"),
    ("Qwen2.5-3B", 3.09, 94.9, "qwen"),
    ("Qwen3-4B", 4.02, 98.0, "qwen3"),
    ("Mistral-7B", 7.25, 96.0, "mistral"),
    ("Falcon-Mamba-7B", 7.27, 98.0, "falcon-mamba"),
    ("Falcon3-7B", 7.46, 97.0, "falcon"),
    ("Qwen2.5-7B", 7.62, 100.0, "qwen"),
    ("DS-R1-Llama-8B", 8.03, 87.9, "deepseek"),
    ("Qwen3-8B", 8.19, 93.9, "qwen3"),
    ("Yi-1.5-9B", 8.83, 92.9, "yi"),
    ("Falcon3-10B", 10.3, 94.9, "falcon"),
    ("Qwen2.5-14B", 14.8, 99.0, "qwen"),
    ("Qwen3-14B", 14.8, 94.9, "qwen3"),
    ("Qwen3-30B-A3B", 30.5, 97.0, "qwen3-moe"),
    ("Qwen2.5-32B", 32.8, 93.9, "qwen"),
    ("Qwen3-32B", 32.8, 96.0, "qwen3"),
]

for name, params, acc, family in models:
    marker = 'D' if family == 'falcon-mamba' else 'o'
    ax.scatter(params, acc, c=C_FAMILIES[family], s=45, zorder=5,
              edgecolors='white', linewidth=0.4, marker=marker)

# Label key points
labels = {
    "Qwen2.5-7B": (8, 6), "SmolLM2-0.36B": (5, -12),
    "Qwen2.5-0.5B": (-35, 6), "Qwen2.5-32B": (5, -12),
    "Falcon-Mamba-7B": (-55, -12), "DS-R1-Llama-8B": (5, -12),
}
for name, params, acc, family in models:
    short = name.replace("2.5-","").replace("2-","").replace("-7B","")
    if name in labels:
        ax.annotate(name, (params, acc), fontsize=5.5, textcoords="offset points",
                    xytext=labels[name], color='#444444')

ax.axhline(y=76.8, color=C_PROMPTED, linestyle='--', linewidth=0.7, alpha=0.6)
ax.axhline(y=96.0, color=C_ENCODER, linestyle=':', linewidth=0.7, alpha=0.6)

ax.set_xscale('log')
ax.set_xlabel('Parameters (billions)')
ax.set_ylabel('Exact action match (%)')
ax.set_ylim(85, 102)
ax.set_xlim(0.2, 50)

# Legend
families_shown = ['qwen', 'qwen3', 'qwen3-moe', 'mistral', 'falcon', 'falcon-mamba', 'smollm', 'olmo', 'deepseek', 'yi']
handles = [mpatches.Patch(color=C_FAMILIES[f], label=f.replace('-',' ').title()) for f in families_shown]
handles.extend([
    plt.Line2D([0],[0], color=C_PROMPTED, linestyle='--', linewidth=0.7, label='GPT-4o-mini prompted (76.8%)'),
    plt.Line2D([0],[0], color=C_ENCODER, linestyle=':', linewidth=0.7, label='DeBERTa-v3-base (96.0%)'),
])
ax.legend(handles=handles, loc='lower left', framealpha=0.9, ncol=3, columnspacing=0.8,
          fontsize=5.5, handlelength=1.5)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

fig.savefig(os.path.join(OUTDIR, 'scaling_curve.pdf'), format='pdf')
plt.close()
print("Fig 1: scaling_curve done (23 models)")


# ═══════════════════════════════════════════════════════════════
# FIGURE 2: Prompt sensitivity (bar chart)
# ═══════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(5.5, 2.5))

prompt_data = [
    ('Probe-guided', 100.0),
    ('Direct v1\n(temp=0.3)', 59.6),
    ('Direct v1\n(greedy)', 58.6),
    ('Direct v1\n(temp=0.7)', 57.6),
    ('Direct v2', 55.6),
    ('Direct v1\n(temp=1.0)', 55.6),
    ('Direct v3', 50.5),
]
names = [d[0] for d in prompt_data]
vals = [d[1] for d in prompt_data]
bar_colors = [C_PROBE] + [C_PROMPTED]*6

bars = ax.bar(range(len(prompt_data)), vals, color=bar_colors, edgecolor='white', linewidth=0.5, width=0.7)
for i, val in enumerate(vals):
    ax.text(i, val + 1.5, f'{val:.1f}%', ha='center', fontsize=6.5)

ax.set_xticks(range(len(prompt_data)))
ax.set_xticklabels(names, fontsize=6.5)
ax.set_ylabel('Exact action match (%)')
ax.set_ylim(0, 112)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

ax.annotate('', xy=(0, 105), xytext=(1, 105),
            arrowprops=dict(arrowstyle='<->', color='#333333', lw=0.8))
ax.text(0.5, 107.5, '+40.4pp', ha='center', fontsize=7, color='#333333', fontweight='bold')

fig.savefig(os.path.join(OUTDIR, 'prompt_sensitivity.pdf'), format='pdf')
plt.close()
print("Fig 2: prompt_sensitivity done")


# ═══════════════════════════════════════════════════════════════
# FIGURE 3: Learning curves (for appendix)
# ═══════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(5.5, 3.0))

lc_data = {
    'Qwen2.5-7B': {20: (83.6, 3.8), 30: (90.5, 2.9), 50: (92.7, 3.1), 75: (94.7, 1.6),
                    100: (97.2, 2.2), 125: (98.2, 1.0), 150: (98.2, 1.5), 175: (98.2, 0.8),
                    200: (98.6, 0.5), 204: (100.0, 0.0)},
    'Qwen2.5-0.5B': {20: (73.1, 9.4), 30: (82.6, 7.3), 50: (88.3, 2.3), 75: (91.3, 1.2),
                      100: (93.7, 2.1), 125: (94.9, 2.1), 150: (96.0, 0.9), 175: (96.8, 2.2),
                      200: (98.2, 1.2), 204: (99.0, 0.0)},
    'Mistral-7B': {20: (87.5, 2.4), 30: (91.1, 1.5), 50: (92.3, 1.9), 75: (93.1, 1.2),
                   100: (94.9, 0.9), 125: (95.2, 1.0), 150: (96.2, 0.8), 175: (95.6, 1.0),
                   200: (95.8, 0.8), 204: (96.0, 0.0)},
}
lc_colors = {'Qwen2.5-7B': '#2166ac', 'Qwen2.5-0.5B': '#4393c3', 'Mistral-7B': '#b2182b'}
lc_markers = {'Qwen2.5-7B': 'o', 'Qwen2.5-0.5B': 's', 'Mistral-7B': '^'}

for model, data in lc_data.items():
    ns = sorted(data.keys())
    means = [data[n][0] for n in ns]
    stds = [data[n][1] for n in ns]
    ax.plot(ns, means, color=lc_colors[model], marker=lc_markers[model], markersize=4, linewidth=1.2, label=model)
    ax.fill_between(ns, [m-s for m,s in zip(means,stds)], [m+s for m,s in zip(means,stds)],
                     alpha=0.12, color=lc_colors[model])

ax.axhline(y=76.8, color=C_PROMPTED, linestyle='--', linewidth=0.7, alpha=0.5)
ax.annotate('Best prompted (GPT-4o-mini)', (30, 78), fontsize=6, color=C_PROMPTED, alpha=0.7)

ax.set_xlabel('Training examples')
ax.set_ylabel('Exact action match (%)')
ax.set_ylim(65, 102)
ax.legend(loc='lower right', framealpha=0.9)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

fig.savefig(os.path.join(OUTDIR, 'learning_curves.pdf'), format='pdf')
plt.close()
print("Fig 3: learning_curves done")


# ═══════════════════════════════════════════════════════════════
# FIGURE 4: Signal hierarchy (horizontal bar)
# ═══════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(5.5, 2.4))

systems = [
    ('Hidden-state probe\n(Qwen2.5-7B)', 100.0, C_PROBE),
    ('Falcon-Mamba-7B\n(state-space model)', 98.0, '#984ea3'),
    ('DeBERTa-v3-base\n(encoder-only)', 96.0, C_ENCODER),
    ('GPT-4o-mini\n(prompted)', 76.8, C_PROMPTED),
    ('Qwen2.5-7B\n(prompted)', 54.5, '#f46d43'),
    ('TF-IDF\n(surface)', 45.5, C_BASELINE),
    ('Uniform random', 24.8, '#e0e0e0'),
]

names = [s[0] for s in systems]
vals = [s[1] for s in systems]
colors = [s[2] for s in systems]

bars = ax.barh(range(len(systems)), vals, color=colors, edgecolor='white', linewidth=0.5, height=0.65)
for i, (name, val, _) in enumerate(systems):
    ax.text(val + 0.8, i, f'{val:.1f}%', va='center', fontsize=7)

ax.set_yticks(range(len(systems)))
ax.set_yticklabels(names, fontsize=7)
ax.set_xlabel('Exact action match (%)')
ax.set_xlim(0, 110)
ax.invert_yaxis()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# Within-model gap annotation
ax.annotate('', xy=(54.5, 3.55), xytext=(100, 3.55),
            arrowprops=dict(arrowstyle='<->', color='#333333', lw=0.8))
ax.text(77, 3.8, '45.5pp within-model gap', ha='center', fontsize=6, color='#333333', style='italic')

fig.savefig(os.path.join(OUTDIR, 'gap_hierarchy.pdf'), format='pdf')
plt.close()
print("Fig 4: gap_hierarchy done")


# ═══════════════════════════════════════════════════════════════
# FIGURE 5: PCA dimensionality (for appendix)
# ═══════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(4.5, 2.8))

pca_data = {
    'Qwen2.5-7B': {3: 85.9, 5: 97.0, 10: 98.0, 25: 93.9, 50: 97.0, 100: 98.0, 200: 99.0},
    'Qwen2.5-0.5B': {3: 67.7, 5: 69.7, 10: 93.9, 25: 90.9, 50: 96.0, 100: 98.0, 200: 99.0},
    'Mistral-7B': {3: 89.9, 5: 92.9, 10: 92.9, 25: 94.9, 50: 94.9, 100: 96.0, 200: 96.0},
}

for model, data in pca_data.items():
    dims = sorted(data.keys())
    accs = [data[d] for d in dims]
    ax.plot(dims, accs, color=lc_colors[model], marker=lc_markers[model], markersize=4, linewidth=1.2, label=model)

ax.axhline(y=76.8, color=C_PROMPTED, linestyle='--', linewidth=0.7, alpha=0.5)
ax.set_xlabel('PCA dimensions')
ax.set_ylabel('Exact action match (%)')
ax.set_xscale('log')
ax.set_ylim(60, 102)
ax.legend(loc='lower right', framealpha=0.9)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

fig.savefig(os.path.join(OUTDIR, 'pca_analysis.pdf'), format='pdf')
plt.close()
print("Fig 5: pca_analysis done")


# ═══════════════════════════════════════════════════════════════
# FIGURE 6: Architecture diagram (probe-guided pipeline)
# ═══════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(6.5, 1.8))
ax.set_xlim(0, 10)
ax.set_ylim(0, 2.0)
ax.axis('off')

box = dict(boxstyle='round,pad=0.25', facecolor='#f5f5f5', edgecolor='#666666', linewidth=0.8)
hl = dict(boxstyle='round,pad=0.25', facecolor='#d1e5f0', edgecolor='#2166ac', linewidth=1.0)
act = dict(boxstyle='round,pad=0.25', facecolor='#fddbc7', edgecolor='#d6604d', linewidth=0.8)
arr = dict(arrowstyle='->', color='#444444', lw=1.0)
arr_hl = dict(arrowstyle='->', color='#2166ac', lw=1.2)

ax.text(0.7, 1.0, 'Query', fontsize=8, ha='center', va='center', bbox=box)
ax.annotate('', xy=(1.55, 1.0), xytext=(1.15, 1.0), arrowprops=arr)

ax.text(2.5, 1.0, 'Frozen LLM\n(forward pass)', fontsize=7.5, ha='center', va='center', bbox=box)
ax.annotate('', xy=(3.55, 1.0), xytext=(3.35, 1.0), arrowprops=arr)

ax.text(4.6, 1.0, 'Hidden states\n(last 4 layers)', fontsize=7.5, ha='center', va='center', bbox=hl)
ax.annotate('', xy=(5.7, 1.0), xytext=(5.5, 1.0), arrowprops=arr_hl)

ax.text(6.6, 1.0, 'Linear probe', fontsize=7.5, ha='center', va='center', bbox=hl)
ax.annotate('', xy=(7.55, 1.0), xytext=(7.25, 1.0), arrowprops=arr_hl)

ax.text(8.5, 1.4, 'Action\nselection', fontsize=7.5, ha='center', va='center', bbox=act, fontweight='bold')
ax.text(8.5, 0.5, 'Conditioned\ngeneration', fontsize=7, ha='center', va='center', bbox=box)
ax.annotate('', xy=(8.5, 0.78), xytext=(8.5, 1.1), arrowprops=arr)

fig.savefig(os.path.join(OUTDIR, 'architecture.pdf'), format='pdf')
plt.close()
print("Fig 6: architecture done")


print("\nAll 6 figures generated!")
