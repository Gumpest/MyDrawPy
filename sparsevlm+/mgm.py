import matplotlib.pyplot as plt
from matplotlib import font_manager 

plt.figure(figsize=(20.0, 4.5))
plt.rcParams.update({'font.size': 20}) 
font_path = "/mnt/bn/bes-mllm-shared/SparseVLM+/Palatino.ttf"
font_manager.fontManager.addfont(font_path)
plt.rcParams['font.family'] = 'Palatino'

x = [512, 256, 192, 128, 96, 64]

# POPE
ax1 = plt.subplot(1, 3, 1)
fastv = [85.84, 67.54, 59.30, 46.97, 36.51, 16.26]
ToMe = [85.84, 73.30, 68.19, 59.09, 50.08, 42.10]
sparseVLM = [85.84, 83.85, 83.61, 81.51, 75.56, 59.86]
sparseVLM_plus = [85.84, 84.95, 84.19, 84.56, 79.21, 68.54]
baseline =  [85.84, 85.84, 85.84, 85.84, 85.84, 85.84]

ax1.set_ylim(10, max(sparseVLM_plus)+8.5)     # 设置y轴高度
ax1.text(400, 87.3, f'Baseline', ha='center', va='bottom')

ax1.plot(x, fastv, label='FastV', linestyle='--',marker='s', color='#5790C0')
ax1.plot(x, ToMe, label='ToMe', linestyle='--',marker='o', color='#60AA66')
ax1.plot(x, sparseVLM, label='SparseVLM', linestyle='--',marker='h', color='#F2985A')
ax1.plot(x, sparseVLM_plus, label='SparseVLM+', marker='*', color='firebrick', markersize=12)

ax1.plot(x, baseline, label='Baseline', linestyle='--', color='#9D78A5')

ax1.set_xlabel('Vision Tokens', fontsize=24)
ax1.set_ylabel('Acc. (%)', fontsize=24)
ax1.set_title("POPE")

ax1.grid(axis='both', color='silver', linestyle='--', linewidth=0.3)
plt.gca().invert_xaxis()
plt.legend()

# textvqa
ax2 = plt.subplot(1, 3, 2)
ToMe = [64.96, 54.78,51.20, 48.74, 43.92, 38.35]
fastv = [64.96, 58.36, 55.59, 51.92, 49.80, 45.58]
sparseVLM = [64.96, 64.39, 63.80, 61.93, 59.50, 55.38]
sparseVLM_plus = [64.96, 64.68, 64.49, 62.91, 61.61, 57.29]
baseline =  [64.96, 64.96, 64.96, 64.96, 64.96, 64.96]

ax2.set_ylim(37, 68.0)     # 设置y轴高度
ax2.text(400, max(baseline) + 0.4, f'Baseline', ha='center', va='bottom')

ax2.plot(x, fastv, label='FastV', linestyle='--',marker='s', color='#5790C0')
ax2.plot(x, ToMe, label='ToMe', linestyle='--',marker='o', color='#60AA66')
ax2.plot(x, sparseVLM, label='SparseVLM', linestyle='--',marker='h', color='#F2985A')
ax2.plot(x, sparseVLM_plus, label='SparseVLM+', marker='*', color='firebrick', markersize=12)
ax2.plot(x, baseline, label='Baseline', linestyle='--', color='#9D78A5')

ax2.set_xlabel('Vision Tokens', fontsize=24)
ax2.set_ylabel('Acc. (%)', fontsize=24)
ax2.set_title("TextVQA")

ax2.grid(axis='both', color='silver', linestyle='--', linewidth=0.3)
plt.gca().invert_xaxis()
plt.legend()

# gqa
ax3 = plt.subplot(1, 3, 3)
ToMe = [62.55, 57.04, 54.99 ,52.96, 49.99, 47.09]
fastv = [62.55, 54.92, 51.63, 48.60, 46.52, 42.92]
sparseVLM = [62.55, 61.08, 60.02, 58.82, 54.94, 51.20]
sparseVLM_plus = [62.55, 61.63, 60.70, 59.76, 57.04, 52.57]
baseline =  [62.55, 62.55, 62.55, 62.55, 62.55, 62.55]

ax3.set_ylim(41, 64.8)     # 设置y轴高度
ax3.text(400, max(baseline) + 0.4, f'Baseline', ha='center', va='bottom')

ax3.plot(x, fastv, label='FastV', linestyle='--',marker='s', color='#5790C0')
ax3.plot(x, ToMe, label='ToMe', linestyle='--',marker='o', color='#60AA66')
ax3.plot(x, sparseVLM, label='SparseVLM', linestyle='--',marker='h', color='#F2985A')
ax3.plot(x, sparseVLM_plus, label='SparseVLM+', marker='*', color='firebrick', markersize=12)
ax3.plot(x, baseline, label='Baseline', linestyle='--', color='#9D78A5')

ax3.set_xlabel('Vision Tokens', fontsize=24)
ax3.set_ylabel('Acc. (%)', fontsize=24)
ax3.set_title("GQA")

ax3.grid(axis='both', color='silver', linestyle='--', linewidth=0.3)
plt.gca().invert_xaxis()
plt.legend()


plt.savefig("MGM.pdf", format='pdf')
plt.savefig("MGM.png")