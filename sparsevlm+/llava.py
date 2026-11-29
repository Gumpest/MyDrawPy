import os
import matplotlib.pyplot as plt
import torch

from matplotlib import font_manager 
 
# download the font files and save in this fold
font_path = "/mnt/bn/bes-mllm-shared/SparseVLM+/Palatino.ttf"
font_manager.fontManager.addfont(font_path)
plt.rcParams['font.family'] = 'Palatino'

title_size = 20
axis_size = 19
label_size = 13
index_size = 19

model = 'llava1_5'
output_dir = os.path.join("figure", model)

attentions = torch.load(f'{model}.pt', weights_only=True)
attentions = {k: v.float() for k, v in attentions.items()}
attn_list = ["visual_attention", "rope_weight", "normalized_attention"]

os.makedirs(output_dir, exist_ok=True)

B, L, N = attentions["visual_attention"].shape

visual_attention_distribution = attentions["visual_attention"].mean(dim=0)
visual_attention_selection = attentions["visual_attention"].topk(N//4, dim=-1).indices
visual_attention_frequency = torch.zeros_like(visual_attention_distribution)
visual_attention_quartile = torch.zeros(L, 4)
for layer_idx in range(L):
    visual_attention_layer = visual_attention_selection[:, layer_idx]
    visual_attention_frequency[layer_idx] = torch.bincount(visual_attention_layer.flatten(), minlength=N)
    visual_attention_quartile[layer_idx, 0] = ((visual_attention_layer >= 0) & (visual_attention_layer < N//4)).sum()
    visual_attention_quartile[layer_idx, 1] = ((visual_attention_layer >= N//4) & (visual_attention_layer < N//2)).sum()
    visual_attention_quartile[layer_idx, 2] = ((visual_attention_layer >= N//2) & (visual_attention_layer < 3*N//4)).sum()
    visual_attention_quartile[layer_idx, 3] = ((visual_attention_layer >= 3*N//4) & (visual_attention_layer < N)).sum()
visual_attention_frequency /= B
visual_attention_quartile /= (B * N // 4)

normalized_attention_distribution = attentions["normalized_attention"].mean(dim=0) * attentions["rope_weight"].mean()
normalized_attention_selection = attentions["normalized_attention"].topk(N//4, dim=-1).indices
normalized_attention_frequency = torch.zeros_like(normalized_attention_distribution)
normalized_attention_quartile = torch.zeros(L, 4)
for layer_idx in range(L):
    normalized_attention_layer = normalized_attention_selection[:, layer_idx]
    normalized_attention_frequency[layer_idx] = torch.bincount(normalized_attention_layer.flatten(), minlength=N)
    normalized_attention_quartile[layer_idx, 0] = ((normalized_attention_layer >= 0) & (normalized_attention_layer < N//4)).sum()
    normalized_attention_quartile[layer_idx, 1] = ((normalized_attention_layer >= N//4) & (normalized_attention_layer < N//2)).sum()
    normalized_attention_quartile[layer_idx, 2] = ((normalized_attention_layer >= N//2) & (normalized_attention_layer < 3*N//4)).sum()
    normalized_attention_quartile[layer_idx, 3] = ((normalized_attention_layer >= 3*N//4) & (normalized_attention_layer < N)).sum()
normalized_attention_frequency /= B
normalized_attention_quartile /= (B * N // 4)

visual_attention_group = [visual_attention_frequency[1, i:i+12].sum().item() / 12 for i in range(0, N, 12)]

# 创建2x2的子图布局
fig, axes = plt.subplots(1, 4, figsize=(19, 5))
axes = axes.flatten()  # 将axes转换为1D数组以便索引

# 第一个子图：visual_attention_frequency
ax1 = axes[0]
ax2 = ax1.twinx()

ax1.bar([i * 12 + 6 for i in range(len(visual_attention_group))], visual_attention_group, width=8, color='wheat', alpha=0.75, label='Selected Frequency')
ax1.axvline(x=144, color='gray', linestyle='--', linewidth=1)
ax1.axvline(x=288, color='gray', linestyle='--', linewidth=1)
ax1.axvline(x=432, color='gray', linestyle='--', linewidth=1)
ax1.set_xlim(-12, N+12)
ax1.set_ylim(0, 1.1)
ax1.set_ylabel('Selected Frequency', fontsize=axis_size)
ax1.tick_params(axis='x', labelsize=index_size)
ax1.tick_params(axis='y', labelsize=index_size)

ax2.plot(range(1, N+1), visual_attention_distribution[1].numpy(), color='chocolate', alpha=0.75, label='Attention Score')
ax2.set_ylim(0.00018, 0.0025 * 1.1)
ax2.set_ylabel('Attention Score (average)', fontsize=axis_size)
ax2.tick_params(axis='y', labelsize=index_size)

ax1.set_xlabel('Vision Token Index', fontsize=axis_size)
ax1.set_title(f"Text-to-Vision Original Attention", fontsize=title_size)

lines, labels = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax2.legend(lines + lines2, labels + labels2, loc='upper left', fontsize=label_size)

normalized_attention_group = [normalized_attention_frequency[1, i:i+12].sum().item() / 12 for i in range(0, N, 12)]

# 第二个子图：normalized_attention_frequency
ax1 = axes[2]
ax2 = ax1.twinx()

ax1.bar([i * 12 + 6 for i in range(len(normalized_attention_group))], normalized_attention_group, width=8, color='wheat', alpha=0.75, label='Selected Frequency')
ax1.axvline(x=144, color='gray', linestyle='--', linewidth=1)
ax1.axvline(x=288, color='gray', linestyle='--', linewidth=1)
ax1.axvline(x=432, color='gray', linestyle='--', linewidth=1)
ax1.set_xlim(-12, N+12)
ax1.set_ylim(0, 1.1)
ax1.set_ylabel('Selected Frequency', fontsize=axis_size)
ax1.tick_params(axis='x', labelsize=index_size)
ax1.tick_params(axis='y', labelsize=index_size)

ax2.plot(range(1, N+1), normalized_attention_distribution[1].numpy(), color='chocolate', alpha=0.75, label='Attention Score')
ax2.set_ylim(0.00018, 0.002 * 1.1)
ax2.set_yticks([0.0005, 0.0010, 0.0015, 0.0020])
ax2.set_ylabel('Attention Score (average)', fontsize=axis_size)
ax2.tick_params(axis='y', labelsize=index_size)

ax1.set_xlabel('Vision Token Index', fontsize=axis_size)
ax1.set_title(f"Text-to-Vision Corrected Attention", fontsize=title_size)

lines, labels = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax2.legend(lines + lines2, labels + labels2, loc='upper left', fontsize=label_size)

# 第三个子图：visual_attention_quartile
ax = axes[1]
color_list = ['#CF6F6C', '#F2985A', '#9D78A5', '#60AA66']

for i in range(4):
    ax.plot(range(L), visual_attention_quartile[:, i].numpy() * 100, marker='o', markersize=4, color=color_list[i], label=f'Quartile-{i+1}')

ax.axhline(y=25, color='gray', linestyle='--', linewidth=2)
ax.set_ylim(-5, 105)
ax.set_title('Original Quartile Proportion', fontsize=title_size)
ax.set_xlabel('Language Model Layer Index', fontsize=axis_size)
ax.set_ylabel('Quartile Proportion (%)', fontsize=axis_size, labelpad=-5)
ax.tick_params(axis='x', labelsize=index_size)
ax.tick_params(axis='y', labelsize=index_size)
ax.set_yticks([0, 25, 50, 75, 100])
ax.legend(loc='upper right', fontsize=label_size)

# 第四个子图：normalized_attention_quartile
ax = axes[3]
for i in range(4):
    ax.plot(range(L), normalized_attention_quartile[:, i].numpy() * 100, marker='o', markersize=4, color=color_list[i], label=f'Quartile-{i+1}')

ax.axhline(y=25, color='gray', linestyle='--', linewidth=2)
ax.set_ylim(-5, 105)
ax.set_title('Corrected Quartile Proportion', fontsize=title_size)
ax.set_xlabel('Language Model Layer Index', fontsize=axis_size)
ax.set_ylabel('Quartile Proportion (%)', fontsize=axis_size, labelpad=-5)
ax.tick_params(axis='x', labelsize=index_size)
ax.tick_params(axis='y', labelsize=index_size)
ax.set_yticks([0, 25, 50, 75, 100])
ax.legend(loc='upper right', fontsize=label_size)

plt.tight_layout(pad=2)
plt.savefig(os.path.join(output_dir, f"combined_attention_plots.pdf"), format='pdf', dpi=800)
plt.savefig(os.path.join(output_dir, f"combined_attention_plots.png"), dpi=800)
plt.close()
