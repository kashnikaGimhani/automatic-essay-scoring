import matplotlib.pyplot as plt
import numpy as np

settings = ["Zero-shot", "K=8", "K=16", "K=32", "K=64"]
x = np.arange(len(settings))

baseline_mean = np.array([
    0.494, 0.625, 0.653, 0.675, 0.689
])

proposed_mean = np.array([
    0.496, 0.636, 0.662, 0.680, 0.698
])

# Replace with your actual SD values
baseline_std = np.array([
    0.017, 0.019, 0.011, 0.008, 0.005
])

proposed_std = np.array([
    0.007, 0.017, 0.009, 0.009, 0.005
])


plt.figure(figsize=(11, 7))

# Baseline line
plt.plot(
    x,
    baseline_mean,
    marker='o',
    markersize=10,
    linewidth=2.5,
    label='Baseline'
)

# Baseline ± SD
plt.fill_between(
    x,
    baseline_mean - baseline_std,
    baseline_mean + baseline_std,
    alpha=0.15
)


# Proposed method line
plt.plot(
    x,
    proposed_mean,
    marker='o',
    markersize=10,
    linewidth=2.5,
    label='Proposed Method'
)

# Proposed ± SD
plt.fill_between(
    x,
    proposed_mean - proposed_std,
    proposed_mean + proposed_std,
    alpha=0.15
)


plt.xticks(x, settings, fontsize=16)
plt.yticks(fontsize=15)

plt.xlabel('Adaptation setting', fontsize=17)
plt.ylabel('Average QWK', fontsize=17)

plt.ylim(0.46, 0.72)

plt.grid(True, alpha=0.3)
plt.legend(fontsize=15, loc='upper left')

plt.tight_layout()

plt.savefig(
    'qwk_with_std_shaded.png',
    dpi=300,
    bbox_inches='tight'
)

plt.savefig(
    'qwk_with_std_shaded.pdf',
    bbox_inches='tight'
)

plt.show()