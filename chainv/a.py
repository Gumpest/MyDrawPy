import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager 

# Load custom font
font_path = "/mnt/bn/bes-mllm-shared/SparseVLM+/ProductSans-Regular.ttf"
font_manager.fontManager.addfont(font_path)
plt.rcParams['font.family'] = 'Product Sans'

# Placeholder data
baseline = [940, 3.5, 61.1]
chainv = [710, 1.7, 63.2]

width = 0.35  # bar width

fig, axes = plt.subplots(1, 3, figsize=(7.5, 4), sharey=False)

# ----------- Plot 1: Num Tokens -----------
# axes[0].bar(width, baseline[0], width, color='#CFAFD4', zorder=3)
# axes[0].bar(2.5*width, chainv[0], width, color='#9D78A5', zorder=3)
# axes[0].set_title("Output Tokens", fontsize=16, fontweight="bold")
# axes[0].set_xticks([0])
# axes[0].set_xticklabels([""])
# axes[0].text(width, baseline[0]*1.005, f"{baseline[0]}", ha='center', va='bottom', fontsize=14)
# axes[0].text(2.5*width, chainv[0]*1.005, f"{chainv[0]}", ha='center', va='bottom', fontsize=14)
# axes[0].set_xlim(0, 3.5*width)
# axes[0].set_ylim(300, 1000)
# axes[0].grid(axis='y', color='#d9d9d9', linestyle=(0, (5, 10)), linewidth=0.4, zorder=0)

# ----------- Plot 1: Num Tokens with Wait Frequency -----------  
axes[0].bar(width, baseline[0], width, color='#CFAFD4', zorder=3)
axes[0].bar(2.5*width, chainv[0], width, color='#9D78A5', zorder=3)
axes[0].set_title("Output Tokens", fontsize=16, fontweight="bold", color='#9D78A5')
axes[0].set_xticks([0])
axes[0].set_xticklabels([""])
axes[0].text(width, baseline[0]*1.005, f"{baseline[0]}", ha='center', va='bottom', fontsize=14)
axes[0].text(2.5*width, chainv[0]*1.005, f"{chainv[0]}", ha='center', va='bottom', fontsize=14)
axes[0].set_xlim(0, 3.5*width)
axes[0].set_ylim(300, 1040)
axes[0].grid(axis='y', color='#d9d9d9', linestyle=(0, (5, 10)), linewidth=0.4, zorder=0)

# 新增右侧y轴：Wait Frequency
wait_freq = [11.2, 7.5]
ax2 = axes[0].twinx()
ax2.plot([width, 2.5*width], wait_freq, color='#F2985A', linestyle='--', marker='o', zorder=4)
ax2.set_ylim(5, max(wait_freq)*1.3)
ax2.set_ylabel("[Wait] Frequency", fontsize=16, color='#F2985A')
for x, y in zip([width, 2.5*width], wait_freq):
    ax2.text(x, y*1.02, f"{y:.1f}", ha='center', va='bottom', fontsize=14, color='#F2985A')

# ----------- Plot 2: Latency -----------
axes[1].bar(width, baseline[1], width, color='#A7C8DE', zorder=3)
axes[1].bar(2.5*width, chainv[1], width, color='#5790C0', zorder=3)
axes[1].set_title("Latency (s)", fontsize=16, fontweight="bold", color='#5790C0')
axes[1].set_xticks([0])
axes[1].set_xticklabels([""])
axes[1].text(width, baseline[1]*1.03, f"{baseline[1]:.1f}", ha='center', va='bottom', fontsize=14)
axes[1].text(2.5*width, chainv[1]*1.03, f"{chainv[1]:.1f}", ha='center', va='bottom', fontsize=14)
axes[1].set_xlim(0, 3.5*width)
axes[1].set_ylim(0, 4.2)
axes[1].grid(axis='y', color='#d9d9d9', linestyle=(0, (5, 10)), linewidth=0.4, zorder=0)

# ----------- Plot 3: Accuracy -----------
axes[2].bar(width, baseline[2], width, color='#F0E6AD', zorder=3)
axes[2].bar(2.5*width, chainv[2], width, color='#E6C87A', zorder=3)
axes[2].set_title("Accuracy (%)", fontsize=16, fontweight="bold", color='#E6C87A')
axes[2].set_xticks([0])
axes[2].set_xticklabels([""])
axes[2].text(width, baseline[2]*1.001, f"{baseline[2]:.1f}", ha='center', va='bottom', fontsize=14)
axes[2].text(2.5*width, chainv[2]*1.001, f"{chainv[2]:.1f}", ha='center', va='bottom', fontsize=14)
axes[2].set_xlim(0, 3.5*width)
axes[2].set_ylim(58, 64.5)
axes[2].grid(axis='y', color='#d9d9d9', linestyle=(0, (5, 10)), linewidth=0.4, zorder=0)

plt.tight_layout()
plt.savefig("comparison_plot_horizontal.png", dpi=300, bbox_inches="tight")
plt.savefig("comparison_plot_horizontal2.pdf", dpi=1200, bbox_inches="tight")
plt.savefig("comparison_plot_horizontal.svg", dpi=1200, bbox_inches="tight")
plt.show()
