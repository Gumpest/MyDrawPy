import matplotlib.pyplot as plt
import matplotlib.font_manager as font_manager
import numpy as np

plt.rcParams.update({'font.size': 13}) 
font_path = "/mnt/bn/bes-mllm-shared/SparseVLM+/ProductSans-Regular.ttf"
font_manager.fontManager.addfont(font_path)
plt.rcParams['font.family'] = 'Product Sans'

# -------------------------------
# Create a 1×3 subplot layout
# -------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15, 3.5))

# ------------------------------------------------------------------
# Subplot 1: FLOPs–Accuracy (your current plot)
# ------------------------------------------------------------------
ax1 = axes[0]

splus_flops = [1.98, 1.65, 1.23]
splus_acc = [99.6, 98.8, 93.1]

others = {
    "VisPruner": (1.82, 98.0),
    "VisionZip": (1.60, 95.4),
    # "PruMerge+": (1.36, 87.9),
    "PDrop": (1.62, 94.0),
    "SparseVLM": (1.72, 97.2),
}

sizes = np.linspace(200, 100, len(splus_flops))
ax1.scatter(splus_flops, splus_acc, s=sizes, color='firebrick', label="SparseVLM+")
ax1.plot(splus_flops, splus_acc, color='firebrick', linewidth=1, alpha=0.7)

# Other models (cross markers)
for name, (x, y) in others.items():
    ax1.scatter(x, y, marker="x", s=100)
    ax1.text(x + 0.025, y - 0.2, name)

ax1.set_ylim(90, 101)
ax1.set_title("[Computation vs Rel. Acc.] Comparison", fontweight="bold", color='#9D78A5')
ax1.set_xlabel("FLOPs (T)", fontweight="bold", fontsize=14)
ax1.set_ylabel("Rel. Acc. (%)", fontweight="bold", fontsize=14)
ax1.grid(True, color='#d9d9d9', linestyle=(0, (5, 10)), linewidth=0.4, zorder=0)
ax1.legend(loc='upper left')

# ------------------------------------------------------------------
# Subplot 2: Placeholder
# ------------------------------------------------------------------
ax2 = axes[1]

splus_flops = [35.60, 32.73, 28.66]
splus_acc = [99.6, 98.8, 93.1]

others = {
    "VisPruner": (35.19, 98.0),
    "VisionZip": (32.30, 95.4),
    # "PruMerge+": (31.50, 87.9),
    "PDrop": (37.67, 94.0),
    "SparseVLM": (33.28, 97.2),
}

sizes = np.linspace(200, 100, len(splus_flops))
ax2.scatter(splus_flops, splus_acc, s=sizes, color='firebrick', label="SparseVLM+")
ax2.plot(splus_flops, splus_acc, color='firebrick', linewidth=1, alpha=0.7)

# Other models (cross markers)
for name, (x, y) in others.items():
    ax2.scatter(x, y, marker="x", s=100)
    ax2.text(x + 0.4, y - 0.2, name)

ax2.set_ylim(90, 101)
ax2.set_title("[Lantency vs Rel. Acc.] Comparison", fontweight="bold", color='#5790C0')
ax2.set_xlabel("Time (ms)", fontweight="bold", fontsize=14)
ax2.set_ylabel("Rel. Acc. (%)", fontweight="bold", fontsize=14)
ax2.grid(True, color='#d9d9d9', linestyle=(0, (5, 10)), linewidth=0.4, zorder=0)
# ax2.legend()

# ------------------------------------------------------------------
# Subplot 3: Placeholder
# ------------------------------------------------------------------
ax3 = axes[2]

splus_flops = [192, 128, 64]
splus_acc = [99.6, 98.8, 93.1]

others = {
    "VisPruner": (192, 98.0),
    "VisionZip": (128, 95.4),
    # "PruMerge+": (64, 87.9),
    "PDrop": (128, 94.0),
    "SparseVLM": (128, 97.2),
}

sizes = np.linspace(200, 100, len(splus_flops))
ax3.scatter(splus_flops, splus_acc, s=sizes, color='firebrick', label="SparseVLM+")
ax3.plot(splus_flops, splus_acc, color='firebrick', linewidth=1, alpha=0.7)

# Other models (cross markers)
for name, (x, y) in others.items():
    ax3.scatter(x, y, marker="x", s=100)
    ax3.text(x + 4, y - 0.2, name)

ax3.set_ylim(90, 101)
ax3.set_title("[Token Length vs Rel. Acc.] Comparison", fontweight="bold", color='#E6C87A')
ax3.set_xlabel("Token Length", fontweight="bold", fontsize=14)
ax3.set_ylabel("Rel. Acc. (%)", fontweight="bold", fontsize=14)
ax3.grid(True, color='#d9d9d9', linestyle=(0, (5, 10)), linewidth=0.4, zorder=0)
# ax3.legend()

# plt.tight_layout()
plt.tight_layout(pad=0)
plt.savefig("comparison_1x3.png", dpi=300)
plt.savefig("efficiency_1x3.svg", dpi=1200, bbox_inches="tight")
plt.savefig('efficiency_1x3.pdf', format='pdf', dpi=1200)