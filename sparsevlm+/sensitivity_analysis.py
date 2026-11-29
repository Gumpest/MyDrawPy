import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
from matplotlib import font_manager 

plt.rcParams.update({
    'font.size': 9,
    'axes.linewidth': 0.6,
    'axes.grid': True,
    'grid.linewidth': 0.4,
    'grid.alpha': 0.15,
    'grid.color': '#aaaaaa',
    'xtick.major.size': 3,
    'ytick.major.size': 3,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'lines.linewidth': 1.6,
    'lines.markersize': 4,
    'legend.fontsize': 8,
    'legend.framealpha': 0.9,
    'legend.edgecolor': '#dddddd',
    'legend.handlelength': 2.0,
    'figure.dpi': 300,
})

plt.grid(axis='y', linestyle='-', alpha=0.15)

font_path = "/mnt/bn/bes-mllm-shared/zhangyuan.kevin/SparseVLM+/ProductSans-Regular.ttf"
font_manager.fontManager.addfont(font_path)
plt.rcParams['font.family'] = 'Product Sans'

BLUE  = '#2ca02c'
TEAL  = '#ff7f0e'
CORAL = '#1f77b4'

tau_x = [0.5, 1.0, 1.5, 2.0, 3.0]
kp_x  = [0.3, 0.4, 0.5, 0.6, 0.7]
nb_x  = [0.5, 0.75, 1.0, 1.25, 1.5]

data = {
    'tau': {
        'llava': {
            '192': [59.4, 59.6, 59.7, 59.7, 59.5],
            '128': [58.5, 58.8, 58.9, 58.9, 58.8],
            '64':  [53.6, 53.9, 54.0, 54.0, 54.1],
        },
        'qwen': {
            '512': [75.9, 75.9, 75.9, 75.9, 76.0],
            '384': [75.3, 75.3, 75.3, 75.4, 75.3],
            '256':  [73.4, 73.2, 73.4, 73.5, 73.2],
        },
    },
    'kp': {
        'llava': {
            '192': [59.7, 59.6, 59.6, 59.5, 59.5],
            '128': [58.8, 58.8, 58.8, 58.8, 58.7],
            '64':  [53.9, 53.9, 53.9, 53.9, 53.9],
        },
        'qwen': {
            '512': [76.0, 76.0, 75.9, 76.0, 76.2],
            '384': [75.3, 75.6, 75.3, 75.5, 75.2],
            '256': [72.9, 72.8, 73.2, 73.1, 72.9],
        },
    },
    'nb': {
        'video': {
            '25% Retention': [59.4, 59.5, 59.7, 59.4, 59.3],
            '20% Retention': [59.3, 59.0, 59.3, 58.9, 58.6],
            '15% Retention': [57.6, 58.3, 58.2, 57.9, 58.1],
        },
    },
}

styles = [
    dict(color=BLUE,  linestyle='--',    marker='o'),
    dict(color=TEAL,  linestyle='--',   marker='o'),
    dict(color=CORAL, linestyle='--',    marker='o'),
]

ylims = {
    ('tau', 'llava'): (52.0, 61.5),
    ('tau', 'qwen'):  (72.0, 77.0),
    ('kp',  'llava'): (52.0, 61.5),
    ('kp',  'qwen'):  (72.0, 77.5),
    ('nb',  'video'): (56.5, 60.5),
}

default_markers = {
    'tau': 1.0,
    'kp':  0.5,
    'nb':  1.0,
}

fig = plt.figure(figsize=(7.0, 7.5))
fig.patch.set_facecolor('white')

gs = fig.add_gridspec(
    3, 2,
    height_ratios=[1, 1, 0.7],
    hspace=0.55, wspace=0.32,
    left=0.09, right=0.97,
    top=0.92, bottom=0.06
)

section_labels = [
    r'(A) Temperature Coefficient $\tau$',
    r'(B) Number of Priority Heads $K_p$',
    r'(C) Nearest Neighbor Count $K_g$',
]

panel_configs = [
    ('tau', 'llava', tau_x, 'LLaVA-1.5 7B',  r'Temperature $\tau$'),
    ('tau', 'qwen',  tau_x, 'Qwen2.5VL 7B',   r'Temperature $\tau$'),
    ('kp',  'llava', kp_x,  'LLaVA-1.5 7B',   r'$K_p$ Ratio'),
    ('kp',  'qwen',  kp_x,  'Qwen2.5VL 7B',    r'$K_p$ Ratio'),
    ('nb',  'video', nb_x,  'LLaVA-OneVision 7B',    r'$K_g$ Ratio'),
]

row = 0
col = 0
prev_section = None

for i, (section, model, xvals, title, xlabel) in enumerate(panel_configs):

    if section != prev_section:
        x0 = gs[row, 0].get_position(fig).x0 if hasattr(gs[row, 0], 'get_position') else 0.09
        fig.text(
            0.035, 
            [0.955, 0.607, 0.258][['tau','kp','nb'].index(section)],
            section_labels[['tau','kp','nb'].index(section)],
            fontsize=11, fontweight='bold', color='#222222',
            ha='left', va='center'
        )
        prev_section = section

    if section == 'nb':
        ax = fig.add_subplot(gs[2, :])
    else:
        ax = fig.add_subplot(gs[row, col])

    model_data = data[section][model]
    for j, (label, vals) in enumerate(model_data.items()):
        s = styles[j]
        ax.plot(xvals, vals, label=label,
                color=s['color'], linestyle=s['linestyle'],
                marker=s['marker'], markerfacecolor='white',
                markeredgewidth=1.4, **({'markersize': 4} if section != 'nb' else {'markersize': 4.5}))

    dm = default_markers[section]
    ax.axvline(x=dm, color='#999999', linewidth=0.8, linestyle='--', alpha=0.7, zorder=0)

    ylo, yhi = ylims[(section, model)]
    ax.set_ylim(ylo, yhi)
    ax.set_xlim(xvals[0] - (xvals[1]-xvals[0])*0.3,
                xvals[-1] + (xvals[1]-xvals[0])*0.3)
    ax.set_xticks(xvals)
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_ylabel('Avg. Score', fontsize=9)
    ax.set_title(title, fontsize=9.5, fontweight='bold', loc='left', pad=4, color='#666666')
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.1f'))

    lines, labels = [], []
    for j, (label, vals) in enumerate(model_data.items()):
        s = styles[j]
        ln, = ax.plot(
            xvals, vals,
            color=s['color'], linestyle=s['linestyle'],
            marker=s['marker'], markerfacecolor='white',
            markeredgewidth=1.4,
            markersize=4 if section != 'nb' else 4.5,
        )
        lines.append(ln)
        labels.append(label)

    leg = ax.legend(
        lines, labels,
        loc='upper right',
        bbox_to_anchor=(1.0, 1.15),   # just below the title
        ncol=3,
        frameon=False,
        handlelength=2.5,
        handletextpad=0.35,
        columnspacing=0.8,
        fontsize=8,
    )

    ax.spines[['top','right']].set_visible(False)
    ax.spines[['left','bottom']].set_linewidth(0.6)
    ax.tick_params(axis='both', which='both', length=3)

    if section == 'nb':
        break

    col += 1
    if col > 1:
        col = 0
        row += 1

out_path = 'sensitivity_analysis.pdf'
plt.savefig(out_path, bbox_inches='tight', dpi=300, facecolor='white')

png_path = 'sensitivity_analysis.png'
plt.savefig(png_path, bbox_inches='tight', dpi=300, facecolor='white')

print(f"Saved: {out_path}")
print(f"Saved: {png_path}")
plt.show()
