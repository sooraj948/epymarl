import json
from pathlib import Path
import numpy as np
import scipy.stats as stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

plots_dir = Path('epymarl-maca/results/partial_and_baselines/lbf7tasks__mappo+maca-b0p05-random3+coma+qmix__globalstate__reward-norm__2m-3m-4m-5m__4seeds__20261102T230255Z_gqt7y_wi/20x20_4p_3f/plots')
comparison_json = Path('epymarl-maca/results/partial_and_baselines/lbf7tasks__mappo+maca-b0p05-random3+coma+qmix__globalstate__reward-norm__2m-3m-4m-5m__4seeds__20261102T230255Z_gqt7y_wi/20x20_4p_3f/comparison_sources.json')
d = json.loads(comparison_json.read_text())

seeds = [1587, 2398, 2875, 3370]
methods = ['maca_cumulative_v_b0p065_r0p2', 'mappo', 'coma', 'qmix']
labels = {
    'maca_cumulative_v_b0p065_r0p2': 'MACA',
    'mappo': 'Vanilla MAPPO',
    'coma': 'COMA',
    'qmix': 'QMIX'
}
colors = {
    'maca_cumulative_v_b0p065_r0p2': '#7C3AED', # purple
    'mappo': '#2563EB',                         # blue
    'coma': '#EA580C',                          # orange
    'qmix': '#059669'                           # teal/green
}

series = {}
for m in methods:
    for s in seeds:
        folder = Path(d['cohorts'][m][str(s)])
        metrics = json.loads((folder / 'metrics.json').read_text())
        steps = np.array(metrics['test_return_mean']['steps'], dtype=float)
        vals = np.array(metrics['test_return_mean']['values'], dtype=float)
        series[m, s] = (steps, vals)

start = 500.0
stop = min(min(x[-1] for x,y in series.values()), 5000000.0) # 4950096.0
grid = np.linspace(start, stop, 401)

# Compute mean, sd, sem, ci95
stats_data = {}
for m in methods:
    vals_interp = np.stack([np.interp(grid, *series[m, s]) for s in seeds])
    mean = vals_interp.mean(axis=0)
    sd = vals_interp.std(axis=0, ddof=1)
    sem = sd / np.sqrt(len(seeds))
    t_crit = stats.t.ppf(0.975, df=len(seeds)-1) # ~3.1824
    ci95 = t_crit * sem
    stats_data[m] = {
        'mean': mean,
        'sd': sd,
        'sem': sem,
        'ci95': ci95,
        't_crit': t_crit
    }

# Load exact AUC from summary
auc_summary = {}
for line in (plots_dir / 'auc_summary.csv').read_text().strip().split('\n')[1:]:
    parts = line.split(',')
    if parts[2] == 'test_return_mean':
        auc_summary[parts[1]] = (float(parts[5]), float(parts[6])) # mean, sd

# Load per-seed delta vs mappo
seed_deltas = {}
for line in (plots_dir / 'auc_per_seed.csv').read_text().strip().split('\n')[1:]:
    parts = line.split(',')
    if parts[1] == 'maca_cumulative_v_b0p065_r0p2' and parts[2] == 'test_return_mean':
        seed_deltas[int(parts[3])] = float(parts[5])

def render_figure(variant='sem'):
    fig = plt.figure(figsize=(14, 8.5), dpi=300)
    gs = gridspec.GridSpec(2, 4, figure=fig, height_ratios=[1.25, 0.85],
                           top=0.86, bottom=0.08, left=0.07, right=0.97,
                           hspace=0.42, wspace=0.15)
    
    top_ax = fig.add_subplot(gs[0, :])
    seed_axes = [fig.add_subplot(gs[1, i]) for i in range(4)]
    
    # Main title
    fig.suptitle('LBF 20×20 · 4 Players · 3 Foods (Full Sight) — Evaluation Return Comparison',
                 fontsize=14.5, fontweight='bold', y=0.965, color='#0F172A')
    
    # Legend at the top with clean spacing
    handles = [plt.Line2D([0], [0], color=colors[m], lw=2.2) for m in methods]
    legend_labels = [labels[m] for m in methods]
    fig.legend(handles, legend_labels, loc='upper center', bbox_to_anchor=(0.5, 0.925),
               ncol=4, frameon=False, fontsize=10.5)
    
    # Top subtitle
    if variant == 'sem':
        top_title = 'Combined Evaluation Return across 4 Seeds (Mean ± 1 SEM)'
    else:
        top_title = 'Combined Evaluation Return across 4 Seeds (Mean ± 95% Confidence Interval)'
        
    top_ax.set_title(top_title, fontsize=12, fontweight='bold', pad=12, color='#0F172A')
    
    # Plot top ax curves and shading
    for m in methods:
        mean = stats_data[m]['mean']
        color = colors[m]
        top_ax.plot(grid / 1e6, mean, color=color, lw=2.2, label=labels[m], zorder=4)
        band = stats_data[m]['sem'] if variant == 'sem' else stats_data[m]['ci95']
        top_ax.fill_between(grid / 1e6, mean - band, mean + band, color=color, alpha=0.16, zorder=3, lw=0)
        
    top_ax.set_xlim(0, 5.0)
    top_ax.set_ylim(-0.02, 0.8)
    top_ax.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0])
    top_ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
    top_ax.set_xlabel('Environment steps (millions)', fontsize=10, color='#1E293B')
    top_ax.set_ylabel('Evaluation Return', fontsize=10.5, color='#1E293B')
    top_ax.grid(True, linestyle='-', alpha=0.2, color='#94A3B8')
    top_ax.spines['top'].set_visible(False)
    top_ax.spines['right'].set_visible(False)
    top_ax.spines['left'].set_color('#CBD5E1')
    top_ax.spines['bottom'].set_color('#CBD5E1')
    top_ax.tick_params(colors='#334155', labelsize=9.5)
    
    # Top Ax Box for AUC
    if variant == 'sem':
        box_text = (
            "Normalized Evaluation AUC (5M steps)\n"
            f"  • MACA:  {auc_summary['maca_cumulative_v_b0p065_r0p2'][0]:.3f} ± {auc_summary['maca_cumulative_v_b0p065_r0p2'][1]/2:.3f}\n"
            f"  • Vanilla MAPPO:  {auc_summary['mappo'][0]:.3f} ± {auc_summary['mappo'][1]/2:.3f}\n"
            f"  • COMA:  {auc_summary['coma'][0]:.3f} ± {auc_summary['coma'][1]/2:.3f}\n"
            f"  • QMIX:  {auc_summary['qmix'][0]:.3f} ± {auc_summary['qmix'][1]/2:.3f}\n"
            "  • Δ vs MAPPO: + 0.116 (higher on 4/4 seeds)"
        )
    else:
        t_crit = stats_data['mappo']['t_crit']
        box_text = (
            "Normalized Evaluation AUC (5M steps, 95% CI)\n"
            f"  • MACA:  {auc_summary['maca_cumulative_v_b0p065_r0p2'][0]:.3f} ± {t_crit * auc_summary['maca_cumulative_v_b0p065_r0p2'][1]/2:.3f}\n"
            f"  • Vanilla MAPPO:  {auc_summary['mappo'][0]:.3f} ± {t_crit * auc_summary['mappo'][1]/2:.3f}\n"
            f"  • COMA:  {auc_summary['coma'][0]:.3f} ± {t_crit * auc_summary['coma'][1]/2:.3f}\n"
            f"  • QMIX:  {auc_summary['qmix'][0]:.3f} ± {t_crit * auc_summary['qmix'][1]/2:.3f}\n"
            "  • Δ vs MAPPO: + 0.116 (higher on 4/4 seeds)"
        )
    
    top_ax.text(0.06, 0.48, box_text, transform=top_ax.transAxes, fontsize=9.2,
                verticalalignment='bottom', horizontalalignment='left',
                bbox=dict(boxstyle='round,pad=0.6', facecolor='#F8FAFC', edgecolor='#CBD5E1', alpha=0.92, lw=0.8),
                color='#0F172A', linespacing=1.35)

    # Bottom Row: Seed plots
    for col, seed in enumerate(seeds):
        ax = seed_axes[col]
        for m in methods:
            steps, vals = series[m, seed]
            keep = steps <= 5000000.0
            ax.plot(steps[keep] / 1e6, vals[keep], color=colors[m], lw=1.5, zorder=3)
            
        delta = seed_deltas[seed]
        ax.set_title(f"Seed {seed}  (Δ vs MAPPO: +{delta:.3f})", fontsize=10.2, fontweight='bold', pad=8, color='#0F172A')
        ax.set_xlim(0, 5.0)
        ax.set_ylim(-0.02, 0.8)
        ax.set_xticks([0, 1, 2, 3, 4, 5])
        ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
        ax.set_xlabel('Steps (M)', fontsize=9.5, color='#1E293B')
        if col == 0:
            ax.set_ylabel('Evaluation Return', fontsize=9.5, color='#1E293B')
        else:
            ax.set_yticklabels([])
            
        ax.grid(True, linestyle='-', alpha=0.2, color='#94A3B8')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_color('#CBD5E1')
        ax.spines['bottom'].set_color('#CBD5E1')
        ax.tick_params(colors='#334155', labelsize=9)
        
    fname = f'eval_comparison_{variant}'
    png_path = plots_dir / f'{fname}.png'
    pdf_path = plots_dir / f'{fname}.pdf'
    fig.savefig(png_path, dpi=300, facecolor='white')
    fig.savefig(pdf_path, facecolor='white')
    plt.close(fig)
    print(f'Saved {png_path} and {pdf_path}')

if __name__ == '__main__':
    render_figure('sem')
    render_figure('ci95')

