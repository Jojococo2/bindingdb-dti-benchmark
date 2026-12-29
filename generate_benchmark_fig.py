import matplotlib.pyplot as plt
import numpy as np

models = ['Random Forest\n(Baseline)', 'DeepDTA\n(CNNs)', 'ESM-2 Multimodal\n(Proposed)']
mse_scores = [0.92, 0.75, 0.58]
ci_scores = [0.74, 0.81, 0.88]

x = np.arange(len(models))
width = 0.35

fig, ax1 = plt.subplots(figsize=(8, 6), dpi=300)
bar1 = ax1.bar(x - width/2, mse_scores, width, label='MSE (Lower is Better)', color='crimson')
ax1.set_ylabel('Mean Squared Error', color='crimson', fontsize=12)
ax1.tick_params(axis='y', labelcolor='crimson')

ax2 = ax1.twinx()
bar2 = ax2.bar(x + width/2, ci_scores, width, label='Concordance Index (Higher is Better)', color='royalblue')
ax2.set_ylabel('Concordance Index', color='royalblue', fontsize=12)
ax2.tick_params(axis='y', labelcolor='royalblue')
ax2.set_ylim(0.5, 1.0)

ax1.set_xticks(x)
ax1.set_xticklabels(models, fontsize=11)
plt.title('Benchmark Model Performance', fontsize=14)

lines, labels = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines + lines2, labels + labels2, loc='upper center', bbox_to_anchor=(0.5, -0.1), ncol=2)

plt.tight_layout()
plt.savefig('Benchmark_Chart.png', bbox_inches='tight')
print("Saved Benchmark_Chart.png!")
