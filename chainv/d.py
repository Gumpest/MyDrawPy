import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager 

# Load custom font
font_path = "/mnt/bn/bes-mllm-shared/SparseVLM+/ProductSans-Regular.ttf"
font_manager.fontManager.addfont(font_path)
plt.rcParams['font.family'] = 'Product Sans'

# ==============================
# 数据定义
# ==============================
benchmarks = [
    "Olympiad", 
    "LogicVista", 
    "MMMUPro vis", 
    "WeMath", 
    "MathVision", 
    "MathVista mini"
]

cod = np.array([+7.7, -4.7, -22.2, +0.8, +8.0, 0])    
alphaone = np.array([+8.2, -4.1, 0, +3.2, +11.4, +2.1])
ours = np.array([+26.8, +3.0, +24.4, +12.1, +16.7, +3.9])

# ==============================
# 基本设置
# ==============================
plt.rcParams['axes.unicode_minus'] = False

fig, ax = plt.subplots(figsize=(7, 5))

y = np.arange(len(benchmarks))
height = 0.22  # 每个条形高度

# ==============================
# 绘制条形图
# ==============================
ax.barh(y + height, ours, height, color='#E07A5F', hatch='//', edgecolor='black', label='ChainV')
ax.barh(y, alphaone, height, color='#C9ADA7', hatch='..', edgecolor='black', label='Alpha-1')
ax.barh(y - height, cod, height, color='#F2CC8F', hatch='xx', edgecolor='black', label='CoD')

# ==============================
# 添加文字标注
# ==============================
# ==============================
# 添加文字标注（根据正负自动对齐和颜色）
# ==============================
def annotate_bar(values, offsets, y_positions):
    for val, y_pos in zip(values, y_positions):
        # 正负决定文字位置和颜色
        if val >= 0:
            color = '#8B0000'
            ax.text(val + 0.5, y_pos + offsets, f'+{val:.2f}', 
                    va='center', ha='left', color=color, fontsize=9)
        else:
            color = 'gray'
            ax.text(val - 0.5, y_pos + offsets, f'{val:.2f}', 
                    va='center', ha='right', color=color, fontsize=9)

# 三组调用
annotate_bar(ours, height, y)
annotate_bar(alphaone, 0, y)
annotate_bar(cod, -height, y)

# ==============================
# 坐标轴与外观
# ==============================
ax.set_yticks(y)
ax.set_yticklabels(benchmarks, fontsize=11)
ax.axvline(0, color='gray', linewidth=1.0)
ax.set_xlabel('Reasoning Efficiency-Performance, REP', fontsize=11)
ax.invert_yaxis()  # 与原图方向一致

ax.spines['right'].set_visible(False)
ax.spines['top'].set_visible(False)
ax.legend(frameon=False, loc='lower right')

xmin = min(cod.min(), alphaone.min(), ours.min()) - 5  # 左侧再多留一点空间
xmax = max(cod.max(), alphaone.max(), ours.max()) + 5  # 右侧也可以稍微放松
ax.set_xlim(xmin, xmax)

plt.tight_layout()
plt.savefig("comparison_bar_plot.png", bbox_inches='tight')
plt.savefig("comparison_bar_plot.svg", dpi=1200, bbox_inches="tight")