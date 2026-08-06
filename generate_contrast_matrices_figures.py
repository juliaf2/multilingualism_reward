import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import pdist

intact_file = "FISHER_Z/multilingualism_covariate_edgewise_glm/intact_minus_fix_multilingualism_beta_matrix.csv"
degraded_file = "FISHER_Z/multilingualism_covariate_edgewise_glm/degraded_minus_fix_multilingualism_beta_matrix.csv"
intact_minus_degraded_file = "FISHER_Z/multilingualism_covariate_edgewise_glm/intact_minus_degraded_multilingualism_beta_matrix.csv"

roi_file = "ROI_names_parsed.csv"

friendly_file = (
    "../SCRIPTS_AND_FILES_TO_PUBLISH/ROIs/"
    "download_and_resample_scripts/ROI_friendly_names.csv"
)

output_file = "language_reward_contrast_betas_clustered.png"

intact_df = pd.read_csv(intact_file, index_col=0)
degraded_df = pd.read_csv(degraded_file, index_col=0)
intact_minus_degraded_df = pd.read_csv(intact_minus_degraded_file, index_col=0)

roi_df = pd.read_csv(roi_file)
friendly_df = pd.read_csv(friendly_file)

friendly_lookup = dict(
    zip(
        friendly_df["friendly_name"],
        friendly_df["short_friendly_name"]
    )
)

reward_mask = roi_df["network"] == "Reward"
language_mask = roi_df["network"] == "Language"

reward_indices = list(np.where(reward_mask.values)[0])
language_indices = list(np.where(language_mask.values)[0])

reward_labels = [
    friendly_lookup.get(name, name)
    for name in roi_df.loc[reward_mask, "roi_name"]
]

language_labels = [
    friendly_lookup.get(name, name)
    for name in roi_df.loc[language_mask, "roi_name"]
]

intact_block = intact_df.iloc[
    reward_indices,
    language_indices
]

degraded_block = degraded_df.iloc[
    reward_indices,
    language_indices
]

intact_minus_degraded_block = intact_minus_degraded_df.iloc[
    reward_indices,
    language_indices
]

def cluster_order(matrix, axis=0, metric="correlation", method="average"):
    """
    Returns hierarchical clustering order.
    """

    data = matrix if axis == 0 else matrix.T
    data = np.nan_to_num(data, nan=0.0)

    if data.shape[0] <= 2:
        return np.arange(data.shape[0])

    dist = pdist(data, metric=metric)

    # fallback if correlation distance produces invalid values
    if np.any(~np.isfinite(dist)):
        dist = pdist(data, metric="euclidean")

    Z = linkage(dist, method=method)
    return leaves_list(Z)


# combine intact and degraded so the clustering reflects both conditions
combined_for_rows = np.concatenate(
    [intact_block.values, degraded_block.values, intact_minus_degraded_block.values],
    axis=1
)

combined_for_cols = np.concatenate(
    [intact_block.values, degraded_block.values, intact_minus_degraded_block.values],
    axis=0
)

row_order = cluster_order(combined_for_rows, axis=0)
col_order = cluster_order(combined_for_cols, axis=1)

intact_block = intact_block.iloc[row_order, col_order]
degraded_block = degraded_block.iloc[row_order, col_order]
intact_minus_degraded_block = intact_minus_degraded_block.iloc[row_order, col_order]

reward_labels = [reward_labels[i] for i in row_order]
language_labels = [language_labels[i] for i in col_order]

# Color scale

vmax = max(
    np.nanmax(np.abs(intact_block.values)),
    np.nanmax(np.abs(degraded_block.values)),
    np.nanmax(np.abs(intact_minus_degraded_block.values))
)

fig, axes = plt.subplots(
    1,
    3,
    figsize=(27, 8),
    sharey=True
)

fig.subplots_adjust(
    top=0.88,
    bottom=0.25,
    left=0.14,
    right=0.90,
    wspace=0.15
)

fig.suptitle(
    "Effects of Multilingualism on Language-Reward Connectivity\n",
    fontsize=18,
    fontweight="bold"
)

im = axes[0].imshow(
    intact_block.values,
    aspect="auto",
    cmap="RdBu_r",
    vmin=-vmax,
    vmax=vmax,
    interpolation="nearest"
)

axes[0].set_title("Intact > Baseline", fontsize=14)
axes[0].set_xlabel("Language ROIs")
axes[0].set_ylabel("Reward ROIs")

axes[0].set_xticks(np.arange(len(language_labels)))
axes[0].set_xticklabels(language_labels, rotation=90, fontsize=8)

axes[0].set_yticks(np.arange(len(reward_labels)))
axes[0].set_yticklabels(reward_labels, fontsize=8)

axes[1].imshow(
    degraded_block.values,
    aspect="auto",
    cmap="RdBu_r",
    vmin=-vmax,
    vmax=vmax,
    interpolation="nearest"
)

axes[1].set_title("Degraded > Baseline", fontsize=14)
axes[1].set_xlabel("Language ROIs")

axes[1].set_xticks(np.arange(len(language_labels)))
axes[1].set_xticklabels(language_labels, rotation=90, fontsize=8)

axes[2].imshow(
    intact_minus_degraded_block.values,
    aspect="auto",
    cmap="RdBu_r",
    vmin=-vmax,
    vmax=vmax,
    interpolation="nearest"
)

axes[2].set_title("Intact > Degraded", fontsize=14)
axes[2].set_xlabel("Language ROIs")
axes[2].set_ylabel("Reward ROIs")

axes[2].set_xticks(np.arange(len(language_labels)))
axes[2].set_xticklabels(language_labels, rotation=90, fontsize=8)

axes[2].set_yticks(np.arange(len(reward_labels)))
axes[2].set_yticklabels(reward_labels, fontsize=8)

cbar = fig.colorbar(
    im,
    ax=axes,
    location="right",
    shrink=0.85,
    pad=0.02
)

cbar.set_label(
    "β for multilingualism\ncontrolling for age, sex, education, and handedness",
    fontsize=12
)

plt.savefig(
    output_file,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print(f"Saved: {output_file}")