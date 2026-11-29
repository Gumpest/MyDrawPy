import matplotlib.pyplot as plt
from matplotlib import font_manager 

# Load custom font
font_path = "/mnt/bn/bes-mllm-shared/SparseVLM+/ProductSans-Regular.ttf"
font_manager.fontManager.addfont(font_path)
plt.rcParams['font.family'] = 'Product Sans'
plt.rcParams.update({'font.size': 14}) 

models = ['MiMo-VL-RL', 'Keye-VL-Thinking', 'Qwen3-VL-Thinking 2B', 'Qwen3-VL-Thinking 8B']
methods = ['Baseline', 'CodeExp', 'AlphaExp', 'ChainV']
colors = ['gray', '#CF6F6C','blue', '#60AA66', 'orange']
makers = ['o', 's', '^', 'H', '*']

# 数据
avg_time = [
    [4.4, 3.9, 3.3, 3.2, 3.1],   # MiMo
    [4.5, 4.1, 3.7, 3.5, 3.1],   # Keye
    [3.7, 2.5, 2.7, 2.6, 2.6],
    [4.1, 3.0, 2.9, 2.9, 2.7],
]

avg_acc = [
    [61.1, 54.6, 60.3, 61.1, 63.2],
    [50.8, 48.4, 51.4, 52.6, 53.4],
    [45.2, 41.2, 45.9, 47.5, 48.7],
    [58.5, 55.7, 58.8, 59.5, 60.5]
]

fig, (ax0, ax1, ax2, ax3) = plt.subplots(1, 4, figsize=(18, 4), sharex=False, sharey=False)

# ----------------- ax0 -----------------
ax0.scatter(avg_time[0][0], avg_acc[0][0], color=colors[0], s=100, label='Baseline', marker=makers[0])
ax0.scatter(avg_time[0][1], avg_acc[0][1], color=colors[1], s=120, label='NoThink', marker=makers[1])
ax0.scatter(avg_time[0][2], avg_acc[0][2], color=colors[2], s=120, label='CoD', marker=makers[2])
ax0.scatter(avg_time[0][3], avg_acc[0][3], color=colors[3], s=120, label='Alpha-1', marker=makers[3])
ax0.scatter(avg_time[0][4], avg_acc[0][4], color=colors[4], s=160, label='ChainV', marker=makers[4])

ax0.text(avg_time[0][0]+0.05, avg_acc[0][0]+0.2, 'Baseline')
ax0.text(avg_time[0][1]+0.05, avg_acc[0][1]+0.2, 'NoThink')
ax0.text(avg_time[0][2]+0.05, avg_acc[0][2]+0.2, 'CoD')
ax0.text(avg_time[0][3]+0.05, avg_acc[0][3]+0.2, 'Alpha-1')
ax0.text(avg_time[0][4]+0.05, avg_acc[0][4]+0.2, 'ChainV')

ax0.set_xlim(3.0, 4.7)
ax0.set_ylim(52.0, 66.0)

baseline_time = avg_time[0][0]
baseline_acc = avg_acc[0][0]

ax0.plot([ax0.get_xlim()[0], baseline_time], [baseline_acc, baseline_acc], 
         color='#9D78A5', linestyle='--', linewidth=1)
# ax0.text(ax0.get_xlim()[1] - 1.05, baseline_acc - 0.5, 'Baseline Acc.', 
#          fontsize=12, color='gray', ha='right')

ax0.plot([baseline_time, baseline_time], [baseline_acc, ax0.get_ylim()[1]], 
         color='#9D78A5', linestyle='--', linewidth=1)
# ax0.text(baseline_time + 0.02, ax0.get_ylim()[1] - 1, 'Baseline Time', 
#          rotation=90, fontsize=12, color='gray', va='top')

ax0.set_title(models[0], fontsize=16, fontweight="bold", color='#9D78A5')
ax0.set_xlabel('Avg. Time (s)')
ax0.set_ylabel('Avg. Accuracy (%)')

# ----------------- ax1 -----------------
ax1.scatter(avg_time[1][0], avg_acc[1][0], color=colors[0], s=100, label='Baseline', marker=makers[0])
ax1.scatter(avg_time[1][1], avg_acc[1][1], color=colors[1], s=120, label='NoThink', marker=makers[1])
ax1.scatter(avg_time[1][2], avg_acc[1][2], color=colors[2], s=120, label='CoD', marker=makers[2])
ax1.scatter(avg_time[1][3], avg_acc[1][3], color=colors[3], s=120, label='Alpha-1', marker=makers[3])
ax1.scatter(avg_time[1][4], avg_acc[1][4], color=colors[4], s=160, label='ChainV', marker=makers[4])

ax1.text(avg_time[1][0]+0.05, avg_acc[1][0]+0.2, 'Baseline')
ax1.text(avg_time[1][1]+0.05, avg_acc[1][1]+0.2, 'NoThink')
ax1.text(avg_time[1][2]+0.05, avg_acc[1][2]+0.2, 'CoD')
ax1.text(avg_time[1][3]+0.05, avg_acc[1][3]+0.2, 'Alpha-1')
ax1.text(avg_time[1][4]+0.05, avg_acc[1][4]+0.2, 'ChainV')

# baseline reference lines
baseline_time = avg_time[1][0]
baseline_acc = avg_acc[1][0]

ax1.set_xlim(3.0, 4.8)
ax1.set_ylim(46.0, 55.0)

ax1.plot([ax1.get_xlim()[0], baseline_time], [baseline_acc, baseline_acc], 
         color='#5790C0', linestyle='--', linewidth=1)
# ax1.text(ax1.get_xlim()[1] - 1.05, baseline_acc - 0.5, 'Baseline Acc.', 
#          fontsize=12, color='gray', ha='right')

ax1.plot([baseline_time, baseline_time], [baseline_acc, ax1.get_ylim()[1]], 
         color='#5790C0', linestyle='--', linewidth=1)
# ax1.text(baseline_time + 0.02, ax1.get_ylim()[1] - 1, 'Baseline Time', 
#          rotation=90, fontsize=12, color='gray', va='top')

ax1.set_title(models[1], fontsize=16, fontweight="bold", color='#5790C0')
ax1.set_xlabel('Avg. Time (s)')

# ----------------- ax2 -----------------
ax2.scatter(avg_time[2][0], avg_acc[2][0], color=colors[0], s=100, label='Baseline', marker=makers[0])
ax2.scatter(avg_time[2][1], avg_acc[2][1], color=colors[1], s=120, label='NoThink', marker=makers[1])
ax2.scatter(avg_time[2][2], avg_acc[2][2], color=colors[2], s=120, label='CoD', marker=makers[2])
ax2.scatter(avg_time[2][3], avg_acc[2][3], color=colors[3], s=120, label='Alpha-1', marker=makers[3])
ax2.scatter(avg_time[2][4], avg_acc[2][4], color=colors[4], s=160, label='ChainV', marker=makers[4])

ax2.text(avg_time[2][0]+0.05, avg_acc[2][0]+0.2, 'Baseline')
ax2.text(avg_time[2][1]+0.05, avg_acc[2][1]+0.2, 'NoThink')
ax2.text(avg_time[2][2]+0.05, avg_acc[2][2]+0.2, 'CoD')
ax2.text(avg_time[2][3]+0.05, avg_acc[2][3]+0.2, 'Alpha-1')
ax2.text(avg_time[2][4]+0.05, avg_acc[2][4]+0.2, 'ChainV')

# baseline reference lines
baseline_time = avg_time[2][0]
baseline_acc = avg_acc[2][0]

ax2.set_xlim(2.0, 4.0)
ax2.set_ylim(40.0, 50.0)

ax2.plot([ax2.get_xlim()[0], baseline_time], [baseline_acc, baseline_acc], 
         color='#F2985A', linestyle='--', linewidth=1)
# ax2.text(ax2.get_xlim()[1] - 1.05, baseline_acc - 0.5, 'Baseline Acc.', 
#          fontsize=12, color='gray', ha='right')

ax2.plot([baseline_time, baseline_time], [baseline_acc, ax2.get_ylim()[1]], 
         color='#F2985A', linestyle='--', linewidth=1)
# ax2.text(baseline_time + 0.02, ax2.get_ylim()[1] - 1, 'Baseline Time', 
#          rotation=90, fontsize=12, color='gray', va='top')

ax2.set_title(models[2], fontsize=16, fontweight="bold", color='#F2985A')
ax2.set_xlabel('Avg. Time (s)')

# ----------------- ax3 -----------------
ax3.scatter(avg_time[3][0], avg_acc[3][0], color=colors[0], s=100, label='Baseline', marker=makers[0])
ax3.scatter(avg_time[3][1], avg_acc[3][1], color=colors[1], s=120, label='NoThink', marker=makers[1])
ax3.scatter(avg_time[3][2], avg_acc[3][2], color=colors[2], s=120, label='CoD', marker=makers[2])
ax3.scatter(avg_time[3][3], avg_acc[3][3], color=colors[3], s=120, label='Alpha-1', marker=makers[3])
ax3.scatter(avg_time[3][4], avg_acc[3][4], color=colors[4], s=160, label='ChainV', marker=makers[4])

ax3.text(avg_time[3][0]+0.05, avg_acc[3][0]+0.2, 'Baseline')
ax3.text(avg_time[3][1]+0.05, avg_acc[3][1]+0.2, 'NoThink')
ax3.text(avg_time[3][2]+0.05, avg_acc[3][2]+0.2, 'CoD')
ax3.text(avg_time[3][3]+0.05, avg_acc[3][3]+0.2, 'Alpha-1')
ax3.text(avg_time[3][4]+0.05, avg_acc[3][4]+0.2, 'ChainV')

ax3.set_xlim(2.5, 4.5)
ax3.set_ylim(55.0, 62.0)

baseline_time = avg_time[3][0]
baseline_acc = avg_acc[3][0]

ax3.plot([ax3.get_xlim()[0], baseline_time], [baseline_acc, baseline_acc], 
         color='#F2985A', linestyle='--', linewidth=1)
# ax3.text(ax3.get_xlim()[1] - 1.05, baseline_acc - 0.5, 'Baseline Acc.', 
#          fontsize=12, color='gray', ha='right')

ax3.plot([baseline_time, baseline_time], [baseline_acc, ax3.get_ylim()[1]], 
         color='#F2985A', linestyle='--', linewidth=1)
# ax3.text(baseline_time + 0.02, ax3.get_ylim()[1] - 1, 'Baseline Time', 
#          rotation=90, fontsize=12, color='gray', va='top')

ax3.set_title(models[3], fontsize=16, fontweight="bold", color='#F2985A')
ax3.set_xlabel('Avg. Time (s)')

axes = [ax0, ax1, ax2, ax3]
for ax in axes:
    ax.grid(axis='y', color='#d9d9d9', linestyle=(0, (5, 10)), linewidth=0.4, zorder=0)

plt.tight_layout()
plt.show()
plt.savefig('chainv_vs_other_1x4_arrow_trendline.png', dpi=300)
plt.savefig("chainv_vs_other_1x4_arrow_trendline.svg", dpi=1200, bbox_inches="tight")
