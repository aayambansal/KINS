"""Generate all scientific figures for the NeurIPS paper."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import os

# Publication style
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
    'font.size': 9,
    'axes.labelsize': 10,
    'axes.titlesize': 10,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'legend.fontsize': 7.5,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05,
    'axes.linewidth': 0.8,
    'axes.grid': False,
})

OUTDIR = os.path.expanduser("~/Desktop/VStudio/#research-repos/abstention-work/paper/figures")
os.makedirs(OUTDIR, exist_ok=True)

# Color palette (colorblind-friendly)
C_PROBE = '#2166ac'      # blue
C_ENCODER = '#4393c3'    # light blue
C_PROMPTED = '#d6604d'   # red
C_BASELINE = '#999999'   # gray
C_TRANSFER = '#762a83'   # purple
C_FAMILIES = {
    'qwen': '#2166ac',
    'qwen3': '#4393c3',
    'mistral': '#b2182b',
    'smollm': '#1b7837',
    'olmo': '#d95f02',
}

# ═══════════════════════════════════════════════════════════════
# FIGURE 1: Scaling curve (params vs accuracy, all 14 models)
# ═══════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(5.5, 3.2))

models = [
    ("SmolLM2-0.36B", 0.36, 94.9, "smollm"),
    ("Qwen2.5-0.5B", 0.49, 99.0, "qwen"),
    ("Qwen3-0.6B", 0.60, 93.9, "qwen3"),
    ("OLMo-2-1B", 1.48, 92.9, "olmo"),
    ("Qwen2.5-1.5B", 1.54, 96.0, "qwen"),
    ("SmolLM2-1.7B", 1.71, 93.9, "smollm"),
    ("Qwen3-1.7B", 1.72, 93.9, "qwen3"),
    ("Qwen2.5-3B", 3.09, 94.9, "qwen"),
    ("Qwen3-4B", 4.02, 98.0, "qwen3"),
    ("Mistral-7B", 7.25, 96.0, "mistral"),
    ("Qwen2.5-7B", 7.62, 100.0, "qwen"),
    ("Qwen3-8B", 8.19, 93.9, "qwen3"),
    ("Qwen2.5-14B", 14.77, 99.0, "qwen"),
    ("Qwen2.5-32B", 32.76, 93.9, "qwen"),
]

for name, params, acc, family in models:
    ax.scatter(params, acc, c=C_FAMILIES[family], s=60, zorder=5, edgecolors='white', linewidth=0.5)
    # Label select points
    if name in ["Qwen2.5-7B", "SmolLM2-0.36B", "Qwen2.5-0.5B", "Qwen2.5-32B", "OLMo-2-1B", "Qwen2.5-14B"]:
        offset = (5, 5) if acc > 95 else (5, -12)
        if name == "Qwen2.5-32B":
            offset = (5, -12)
        if name == "Qwen2.5-14B":
            offset = (-10, -14)
        ax.annotate(name.replace("2.5-","").replace("2-",""), (params, acc), 
                    fontsize=6.5, textcoords="offset points", xytext=offset, color='#333333')

# Reference lines
ax.axhline(y=76.8, color=C_PROMPTED, linestyle='--', linewidth=0.8, alpha=0.7, label='GPT-4o-mini prompted (76.8%)')
ax.axhline(y=96.0, color=C_ENCODER, linestyle=':', linewidth=0.8, alpha=0.7, label='DeBERTa-v3-base (96.0%)')
ax.axhline(y=45.5, color=C_BASELINE, linestyle='-.', linewidth=0.6, alpha=0.5, label='TF-IDF / majority class')

ax.set_xscale('log')
ax.set_xlabel('Parameters (billions)')
ax.set_ylabel('Exact action match (%)')
ax.set_ylim(40, 102)
ax.set_xlim(0.2, 50)

# Family legend
handles = [mpatches.Patch(color=C_FAMILIES[f], label=f.capitalize()) for f in ['qwen', 'qwen3', 'mistral', 'smollm', 'olmo']]
handles.extend([
    plt.Line2D([0],[0], color=C_PROMPTED, linestyle='--', linewidth=0.8, label='GPT-4o-mini prompted'),
    plt.Line2D([0],[0], color=C_ENCODER, linestyle=':', linewidth=0.8, label='DeBERTa-v3-base'),
])
ax.legend(handles=handles, loc='lower right', framealpha=0.9, ncol=2, columnspacing=1)

ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.set_title('Hidden-state probe accuracy vs. model size (nested CV)', fontsize=10, pad=8)

fig.savefig(os.path.join(OUTDIR, 'scaling_curve.pdf'), format='pdf')
fig.savefig(os.path.join(OUTDIR, 'scaling_curve.png'), format='png')
plt.close()
print("Fig 1: scaling_curve done")


# ═══════════════════════════════════════════════════════════════
# FIGURE 2: Learning curves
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

colors = {'Qwen2.5-7B': '#2166ac', 'Qwen2.5-0.5B': '#4393c3', 'Mistral-7B': '#b2182b'}
markers = {'Qwen2.5-7B': 'o', 'Qwen2.5-0.5B': 's', 'Mistral-7B': '^'}

for model, data in lc_data.items():
    ns = sorted(data.keys())
    means = [data[n][0] for n in ns]
    stds = [data[n][1] for n in ns]
    ax.plot(ns, means, color=colors[model], marker=markers[model], markersize=4, linewidth=1.2, label=model)
    ax.fill_between(ns, [m-s for m,s in zip(means,stds)], [m+s for m,s in zip(means,stds)],
                     alpha=0.15, color=colors[model])

ax.axhline(y=76.8, color=C_PROMPTED, linestyle='--', linewidth=0.7, alpha=0.6)
ax.annotate('GPT-4o-mini prompted', (30, 77.8), fontsize=6.5, color=C_PROMPTED, alpha=0.8)

ax.set_xlabel('Training examples')
ax.set_ylabel('Exact action match (%)')
ax.set_ylim(65, 102)
ax.legend(loc='lower right', framealpha=0.9)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.set_title('Probe learning curves: accuracy vs. training set size', fontsize=10, pad=8)

fig.savefig(os.path.join(OUTDIR, 'learning_curves.pdf'), format='pdf')
fig.savefig(os.path.join(OUTDIR, 'learning_curves.png'), format='png')
plt.close()
print("Fig 2: learning_curves done")


# ═══════════════════════════════════════════════════════════════
# FIGURE 3: Measurement-to-action gap (bar chart)
# ═══════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(5.5, 2.8))

systems = [
    ('Hidden-state\nprobe', 100.0, C_PROBE),
    ('DeBERTa-v3\n(encoder)', 96.0, C_ENCODER),
    ('Sentence\nembedding', 87.9, '#7fbf7b'),
    ('GPT-4o-mini\nprompted', 76.8, C_PROMPTED),
    ('Qwen-7B\nfeatures+XGB', 61.6, '#fdae61'),
    ('Qwen-7B\ndirect prompt', 54.5, '#f46d43'),
    ('TF-IDF', 45.5, C_BASELINE),
    ('Uniform\nrandom', 24.8, '#e0e0e0'),
]

names = [s[0] for s in systems]
vals = [s[1] for s in systems]
colors = [s[2] for s in systems]

bars = ax.barh(range(len(systems)), vals, color=colors, edgecolor='white', linewidth=0.5, height=0.7)

for i, (name, val, _) in enumerate(systems):
    ax.text(val + 1, i, f'{val:.1f}%', va='center', fontsize=7.5)

ax.set_yticks(range(len(systems)))
ax.set_yticklabels(names)
ax.set_xlabel('Exact action match (%)')
ax.set_xlim(0, 108)
ax.invert_yaxis()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.set_title('Signal hierarchy: surface text << semantics < hidden states', fontsize=10, pad=8)

# Add brace for "same model" annotation
ax.annotate('', xy=(54.5, 4.6), xytext=(100, 4.6),
            arrowprops=dict(arrowstyle='<->', color='#333333', lw=0.8))
ax.text(77, 4.85, 'same model, same queries', ha='center', fontsize=6.5, color='#333333', style='italic')

fig.savefig(os.path.join(OUTDIR, 'gap_hierarchy.pdf'), format='pdf')
fig.savefig(os.path.join(OUTDIR, 'gap_hierarchy.png'), format='png')
plt.close()
print("Fig 3: gap_hierarchy done")


# ═══════════════════════════════════════════════════════════════
# FIGURE 4: Prompt sensitivity (grouped bar)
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
    ax.text(i, val + 1.5, f'{val:.1f}%', ha='center', fontsize=7)

ax.set_xticks(range(len(prompt_data)))
ax.set_xticklabels(names, fontsize=7)
ax.set_ylabel('Exact action match (%)')
ax.set_ylim(0, 112)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.set_title('Prompt sensitivity: gap is robust across templates and temperatures', fontsize=10, pad=8)

# Add gap annotation
ax.annotate('', xy=(0, 100), xytext=(1, 100),
            arrowprops=dict(arrowstyle='<->', color='#333333', lw=0.8))
ax.text(0.5, 103, '+40.4pp gap', ha='center', fontsize=7.5, color='#333333', fontweight='bold')

fig.savefig(os.path.join(OUTDIR, 'prompt_sensitivity.pdf'), format='pdf')
fig.savefig(os.path.join(OUTDIR, 'prompt_sensitivity.png'), format='png')
plt.close()
print("Fig 4: prompt_sensitivity done")


# ═══════════════════════════════════════════════════════════════
# FIGURE 5: Architecture diagram (probe-guided control pipeline)
# ═══════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(6.5, 2.2))
ax.set_xlim(0, 10)
ax.set_ylim(0, 2.5)
ax.axis('off')

# Boxes
box_style = dict(boxstyle='round,pad=0.3', facecolor='#f0f0f0', edgecolor='#333333', linewidth=0.8)
highlight_style = dict(boxstyle='round,pad=0.3', facecolor='#d1e5f0', edgecolor='#2166ac', linewidth=1.2)
action_style = dict(boxstyle='round,pad=0.3', facecolor='#fddbc7', edgecolor='#d6604d', linewidth=0.8)

ax.text(0.8, 1.25, 'Query\n"Who won\nHamilton\'s\nelection?"', fontsize=7, ha='center', va='center',
        bbox=box_style)
ax.annotate('', xy=(1.7, 1.25), xytext=(1.4, 1.25),
            arrowprops=dict(arrowstyle='->', color='#333333', lw=1))

ax.text(2.7, 1.25, 'Frozen LLM\n(forward pass)', fontsize=7, ha='center', va='center',
        bbox=box_style)
ax.annotate('', xy=(3.7, 1.25), xytext=(3.6, 1.25),
            arrowprops=dict(arrowstyle='->', color='#333333', lw=1))

ax.text(4.8, 1.25, 'Hidden states\n(last 4 layers,\nlast token)', fontsize=7, ha='center', va='center',
        bbox=highlight_style)
ax.annotate('', xy=(5.9, 1.25), xytext=(5.7, 1.25),
            arrowprops=dict(arrowstyle='->', color='#2166ac', lw=1.2))

ax.text(6.8, 1.25, 'Linear probe\n(LogReg)', fontsize=7, ha='center', va='center',
        bbox=highlight_style)
ax.annotate('', xy=(7.7, 1.25), xytext=(7.6, 1.25),
            arrowprops=dict(arrowstyle='->', color='#2166ac', lw=1.2))

ax.text(8.8, 1.7, 'CHALLENGE\nPREMISE', fontsize=7, ha='center', va='center',
        bbox=action_style, fontweight='bold')
ax.annotate('', xy=(8.8, 1.35), xytext=(7.7, 1.25),
            arrowprops=dict(arrowstyle='->', color='#d6604d', lw=1))

ax.text(8.8, 0.7, 'Conditioned\ngeneration', fontsize=7, ha='center', va='center',
        bbox=box_style)
ax.annotate('', xy=(8.8, 0.95), xytext=(8.8, 1.35),
            arrowprops=dict(arrowstyle='->', color='#333333', lw=0.8))

# Title
ax.text(5, 2.3, 'Probe-Guided Control Pipeline', fontsize=10, ha='center', fontweight='bold')

fig.savefig(os.path.join(OUTDIR, 'architecture.pdf'), format='pdf')
fig.savefig(os.path.join(OUTDIR, 'architecture.png'), format='png')
plt.close()
print("Fig 5: architecture done")


# ═══════════════════════════════════════════════════════════════
# FIGURE 6: PCA analysis
# ═══════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(4.5, 3.0))

pca_data = {
    'Qwen2.5-7B': {3: 85.9, 5: 97.0, 10: 98.0, 25: 98.0, 50: 99.0, 100: 99.0, 200: 100.0},
    'Qwen2.5-0.5B': {3: 67.7, 5: 69.7, 10: 93.9, 25: 90.9, 50: 96.0, 100: 98.0, 200: 99.0},
    'Mistral-7B': {3: 89.9, 5: 92.9, 10: 92.9, 25: 94.9, 50: 94.9, 100: 96.0, 200: 96.0},
}

pca_colors = {'Qwen2.5-7B': '#2166ac', 'Qwen2.5-0.5B': '#4393c3', 'Mistral-7B': '#b2182b'}
pca_markers = {'Qwen2.5-7B': 'o', 'Qwen2.5-0.5B': 's', 'Mistral-7B': '^'}

for model, data in pca_data.items():
    dims = sorted(data.keys())
    accs = [data[d] for d in dims]
    color = pca_colors.get(model, '#333333')
    marker = pca_markers.get(model, 'o')
    ax.plot(dims, accs, color=color, marker=marker, markersize=4, linewidth=1.2, label=model)

ax.axhline(y=76.8, color=C_PROMPTED, linestyle='--', linewidth=0.7, alpha=0.6)
ax.annotate('GPT-4o-mini prompted', (3, 78), fontsize=6.5, color=C_PROMPTED, alpha=0.8)

ax.set_xlabel('PCA dimensions')
ax.set_ylabel('Exact action match (%)')
ax.set_xscale('log')
ax.set_ylim(60, 102)
ax.legend(loc='lower right', framealpha=0.9)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.set_title('Probe accuracy after PCA reduction', fontsize=10, pad=8)

fig.savefig(os.path.join(OUTDIR, 'pca_analysis.pdf'), format='pdf')
fig.savefig(os.path.join(OUTDIR, 'pca_analysis.png'), format='png')
plt.close()
print("Fig 6: pca_analysis done")


print("\nAll figures generated successfully!")
print(f"Output directory: {OUTDIR}")
