"""Final publication figures — generous padding, no text cutoff."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import os

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
    'font.size': 8,
    'axes.labelsize': 9,
    'axes.titlesize': 9,
    'xtick.labelsize': 7,
    'ytick.labelsize': 7,
    'legend.fontsize': 6,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.15,
    'axes.linewidth': 0.6,
})

OUTDIR = os.path.expanduser("~/Desktop/VStudio/#research-repos/abstention-work/paper/figures")
os.makedirs(OUTDIR, exist_ok=True)

FAM = {
    'qwen': '#2166ac', 'qwen3': '#4393c3', 'qwen3-moe': '#92c5de',
    'mistral': '#b2182b', 'smollm': '#1b7837', 'olmo': '#d95f02',
    'falcon': '#e7298a', 'falcon-mamba': '#984ea3',
    'deepseek': '#ff7f00', 'yi': '#a65628',
}
C_PROBE = '#2166ac'
C_ENCODER = '#4393c3'
C_PROMPTED = '#d6604d'
C_BASELINE = '#999999'

# ═══════════════════════════════════════════════════════════
# FIG 1: Scaling curve — 23 models, NeurIPS column width
# ═══════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(5.5, 3.5))

models = [
    ("SmolLM2-0.36B", 0.36, 94.9, "smollm"), ("Qwen2.5-0.5B", 0.49, 99.0, "qwen"),
    ("Qwen3-0.6B", 0.60, 93.9, "qwen3"), ("OLMo-2-1B", 1.48, 92.9, "olmo"),
    ("Qwen2.5-1.5B", 1.54, 96.0, "qwen"), ("SmolLM2-1.7B", 1.71, 93.9, "smollm"),
    ("Qwen3-1.7B", 1.72, 93.9, "qwen3"), ("DS-R1-Qwen-1.5B", 1.78, 92.9, "deepseek"),
    ("Qwen2.5-3B", 3.09, 94.9, "qwen"), ("Qwen3-4B", 4.02, 98.0, "qwen3"),
    ("Mistral-7B", 7.25, 96.0, "mistral"), ("Falcon-Mamba-7B", 7.27, 98.0, "falcon-mamba"),
    ("Falcon3-7B", 7.46, 97.0, "falcon"), ("Qwen2.5-7B", 7.62, 100.0, "qwen"),
    ("DS-R1-Llama-8B", 8.03, 87.9, "deepseek"), ("Qwen3-8B", 8.19, 93.9, "qwen3"),
    ("Yi-1.5-9B", 8.83, 92.9, "yi"), ("Falcon3-10B", 10.3, 94.9, "falcon"),
    ("Qwen2.5-14B", 14.8, 99.0, "qwen"), ("Qwen3-14B", 14.8, 94.9, "qwen3"),
    ("Qwen3-30B-A3B", 30.5, 97.0, "qwen3-moe"), ("Qwen2.5-32B", 32.8, 93.9, "qwen"),
    ("Qwen3-32B", 32.8, 96.0, "qwen3"),
]

for name, params, acc, family in models:
    mk = 'D' if family == 'falcon-mamba' else ('s' if 'moe' in family else 'o')
    ax.scatter(params, acc, c=FAM[family], s=40, zorder=5, edgecolors='white',
              linewidth=0.3, marker=mk)

# Key labels with safe offsets
labels_cfg = {
    "Qwen2.5-7B": (6, 4), "SmolLM2-0.36B": (6, -10),
    "Falcon-Mamba-7B": (-75, 4), "DS-R1-Llama-8B": (6, -10),
    "Qwen2.5-14B": (6, 4), "Qwen2.5-32B": (6, -10),
}
for name, params, acc, family in models:
    if name in labels_cfg:
        ax.annotate(name, (params, acc), fontsize=5, textcoords="offset points",
                    xytext=labels_cfg[name], color='#333333',
                    arrowprops=dict(arrowstyle='-', color='#aaaaaa', lw=0.3) if acc < 90 else None)

ax.axhline(y=76.8, color=C_PROMPTED, linestyle='--', linewidth=0.6, alpha=0.5)
ax.axhline(y=96.0, color=C_ENCODER, linestyle=':', linewidth=0.6, alpha=0.5)
ax.text(0.25, 77.8, 'GPT-4o-mini prompted', fontsize=5, color=C_PROMPTED, alpha=0.7)
ax.text(0.25, 96.8, 'DeBERTa-v3-base', fontsize=5, color=C_ENCODER, alpha=0.7)

ax.set_xscale('log')
ax.set_xlabel('Parameters (billions)')
ax.set_ylabel('Exact action match (%)')
ax.set_ylim(85, 102)
ax.set_xlim(0.2, 50)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# Compact legend
families_show = ['qwen', 'qwen3', 'qwen3-moe', 'mistral', 'falcon', 'falcon-mamba',
                 'smollm', 'olmo', 'deepseek', 'yi']
names_show = ['Qwen2.5', 'Qwen3', 'Qwen3-MoE', 'Mistral', 'Falcon3', 'Falcon-Mamba',
              'SmolLM2', 'OLMo-2', 'DeepSeek-R1', 'Yi-1.5']
handles = [mpatches.Patch(color=FAM[f], label=n) for f, n in zip(families_show, names_show)]
ax.legend(handles=handles, loc='lower left', framealpha=0.9, ncol=3,
          columnspacing=0.6, handlelength=1.2, fontsize=5, borderpad=0.4)

fig.tight_layout()
fig.savefig(os.path.join(OUTDIR, 'scaling_curve.pdf'), format='pdf')
plt.close()
print("Fig 1: scaling_curve")

# ═══════════════════════════════════════════════════════════
# FIG 2: Prompt sensitivity
# ═══════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(5.5, 2.6))
data = [('Probe-\nguided', 100.0, C_PROBE),
        ('v1\nt=0.3', 59.6, C_PROMPTED), ('v1\ngreedy', 58.6, C_PROMPTED),
        ('v1\nt=0.7', 57.6, C_PROMPTED), ('v2', 55.6, C_PROMPTED),
        ('v1\nt=1.0', 55.6, C_PROMPTED), ('v3', 50.5, C_PROMPTED)]
xs = range(len(data))
ax.bar(xs, [d[1] for d in data], color=[d[2] for d in data],
       edgecolor='white', linewidth=0.4, width=0.7)
for i, d in enumerate(data):
    ax.text(i, d[1]+1.5, f'{d[1]:.1f}%', ha='center', fontsize=6)
ax.set_xticks(xs)
ax.set_xticklabels([d[0] for d in data], fontsize=6)
ax.set_ylabel('Exact action match (%)')
ax.set_ylim(0, 115)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.annotate('', xy=(0, 107), xytext=(1, 107),
            arrowprops=dict(arrowstyle='<->', color='#333333', lw=0.7))
ax.text(0.5, 109, '+40.4pp', ha='center', fontsize=6.5, color='#333333', fontweight='bold')
fig.tight_layout()
fig.savefig(os.path.join(OUTDIR, 'prompt_sensitivity.pdf'), format='pdf')
plt.close()
print("Fig 2: prompt_sensitivity")

# ═══════════════════════════════════════════════════════════
# FIG 3: Learning curves (appendix)
# ═══════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(5.0, 3.0))
lc = {
    'Qwen2.5-7B': {20:83.6,30:90.5,50:92.7,75:94.7,100:97.2,125:98.2,150:98.2,175:98.2,200:98.6,204:100},
    'Qwen2.5-0.5B': {20:73.1,30:82.6,50:88.3,75:91.3,100:93.7,125:94.9,150:96.0,175:96.8,200:98.2,204:99},
    'Mistral-7B': {20:87.5,30:91.1,50:92.3,75:93.1,100:94.9,125:95.2,150:96.2,175:95.6,200:95.8,204:96},
}
stds = {
    'Qwen2.5-7B': {20:3.8,30:2.9,50:3.1,75:1.6,100:2.2,125:1.0,150:1.5,175:0.8,200:0.5,204:0},
    'Qwen2.5-0.5B': {20:9.4,30:7.3,50:2.3,75:1.2,100:2.1,125:2.1,150:0.9,175:2.2,200:1.2,204:0},
    'Mistral-7B': {20:2.4,30:1.5,50:1.9,75:1.2,100:0.9,125:1.0,150:0.8,175:1.0,200:0.8,204:0},
}
colors = {'Qwen2.5-7B':'#2166ac','Qwen2.5-0.5B':'#4393c3','Mistral-7B':'#b2182b'}
markers = {'Qwen2.5-7B':'o','Qwen2.5-0.5B':'s','Mistral-7B':'^'}
for m in lc:
    ns = sorted(lc[m].keys()); ys = [lc[m][n] for n in ns]; es = [stds[m][n] for n in ns]
    ax.plot(ns, ys, color=colors[m], marker=markers[m], markersize=3, linewidth=1, label=m)
    ax.fill_between(ns, [y-e for y,e in zip(ys,es)], [y+e for y,e in zip(ys,es)],
                     alpha=0.1, color=colors[m])
ax.axhline(y=76.8, color=C_PROMPTED, linestyle='--', linewidth=0.5, alpha=0.4)
ax.text(25, 78, 'Best prompted', fontsize=5, color=C_PROMPTED, alpha=0.6)
ax.set_xlabel('Training examples'); ax.set_ylabel('Exact action match (%)')
ax.set_ylim(65, 103)
ax.legend(loc='lower right', framealpha=0.9, fontsize=6)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(OUTDIR, 'learning_curves.pdf'), format='pdf')
plt.close()
print("Fig 3: learning_curves")

# ═══════════════════════════════════════════════════════════
# FIG 4: Gap hierarchy (appendix)
# ═══════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(5.5, 2.6))
systems = [
    ('Hidden-state probe (Qwen2.5-7B)', 100.0, C_PROBE),
    ('Falcon-Mamba-7B (state-space)', 98.0, '#984ea3'),
    ('DeBERTa-v3-base (encoder)', 96.0, C_ENCODER),
    ('GPT-4o-mini (prompted)', 76.8, C_PROMPTED),
    ('Qwen2.5-7B (prompted)', 54.5, '#f46d43'),
    ('TF-IDF (surface)', 45.5, C_BASELINE),
    ('Uniform random', 24.8, '#e0e0e0'),
]
for i, (n, v, c) in enumerate(systems):
    ax.barh(i, v, color=c, edgecolor='white', linewidth=0.4, height=0.6)
    ax.text(v+0.8, i, f'{v:.1f}%', va='center', fontsize=6)
ax.set_yticks(range(len(systems)))
ax.set_yticklabels([s[0] for s in systems], fontsize=6)
ax.set_xlabel('Exact action match (%)')
ax.set_xlim(0, 112); ax.invert_yaxis()
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
ax.annotate('', xy=(54.5, 3.6), xytext=(100, 3.6),
            arrowprops=dict(arrowstyle='<->', color='#333', lw=0.6))
ax.text(77, 3.85, '45.5pp within-model gap', ha='center', fontsize=5.5, color='#333', style='italic')
fig.tight_layout()
fig.savefig(os.path.join(OUTDIR, 'gap_hierarchy.pdf'), format='pdf')
plt.close()
print("Fig 4: gap_hierarchy")

# ═══════════════════════════════════════════════════════════
# FIG 5: PCA (appendix)
# ═══════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(4.5, 2.8))
pca = {
    'Qwen2.5-7B': {3:85.9,5:97.0,10:98.0,25:93.9,50:97.0,100:98.0,200:99.0},
    'Qwen2.5-0.5B': {3:67.7,5:69.7,10:93.9,25:90.9,50:96.0,100:98.0,200:99.0},
    'Mistral-7B': {3:89.9,5:92.9,10:92.9,25:94.9,50:94.9,100:96.0,200:96.0},
}
for m in pca:
    ds = sorted(pca[m].keys()); ys = [pca[m][d] for d in ds]
    ax.plot(ds, ys, color=colors[m], marker=markers[m], markersize=3, linewidth=1, label=m)
ax.axhline(y=76.8, color=C_PROMPTED, linestyle='--', linewidth=0.5, alpha=0.4)
ax.set_xlabel('PCA dimensions'); ax.set_ylabel('Exact action match (%)')
ax.set_xscale('log'); ax.set_ylim(60, 103)
ax.legend(loc='lower right', framealpha=0.9, fontsize=6)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(OUTDIR, 'pca_analysis.pdf'), format='pdf')
plt.close()
print("Fig 5: pca_analysis")

# ═══════════════════════════════════════════════════════════
# FIG 6: Architecture diagram (appendix)
# ═══════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(6.0, 1.6))
ax.set_xlim(0, 10); ax.set_ylim(0, 1.8); ax.axis('off')

bx = dict(boxstyle='round,pad=0.2', facecolor='#f5f5f5', edgecolor='#666', lw=0.7)
hl = dict(boxstyle='round,pad=0.2', facecolor='#d1e5f0', edgecolor='#2166ac', lw=0.9)
ac = dict(boxstyle='round,pad=0.2', facecolor='#fddbc7', edgecolor='#d6604d', lw=0.7)
ar = dict(arrowstyle='->', color='#444', lw=0.8)
ah = dict(arrowstyle='->', color='#2166ac', lw=1.0)

ax.text(0.7, 0.9, 'Query', fontsize=8, ha='center', va='center', bbox=bx)
ax.annotate('', xy=(1.6, 0.9), xytext=(1.2, 0.9), arrowprops=ar)
ax.text(2.6, 0.9, 'Frozen LLM\n(forward)', fontsize=7, ha='center', va='center', bbox=bx)
ax.annotate('', xy=(3.65, 0.9), xytext=(3.45, 0.9), arrowprops=ar)
ax.text(4.7, 0.9, 'Hidden states\n(L-4 to L)', fontsize=7, ha='center', va='center', bbox=hl)
ax.annotate('', xy=(5.8, 0.9), xytext=(5.6, 0.9), arrowprops=ah)
ax.text(6.7, 0.9, 'Linear\nprobe', fontsize=7, ha='center', va='center', bbox=hl)
ax.annotate('', xy=(7.6, 0.9), xytext=(7.35, 0.9), arrowprops=ah)
ax.text(8.6, 1.3, 'Action\nselection', fontsize=7, ha='center', va='center', bbox=ac, fontweight='bold')
ax.text(8.6, 0.4, 'Conditioned\ngeneration', fontsize=6.5, ha='center', va='center', bbox=bx)
ax.annotate('', xy=(8.6, 0.65), xytext=(8.6, 1.0), arrowprops=ar)

fig.tight_layout()
fig.savefig(os.path.join(OUTDIR, 'architecture.pdf'), format='pdf')
plt.close()
print("Fig 6: architecture")

print("\nAll 6 figures generated with tight_layout + generous padding.")
