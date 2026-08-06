import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.stats.multitest import multipletests
from mne_connectivity.viz import plot_connectivity_circle

edge_glm_file = (
    "FISHER_Z/multilingualism_covariate_edgewise_glm/"
    "combined_multilingualism_edgewise_glm.csv"
)

roi_file = "ROI_names_parsed.csv"

friendly_file = (
    "../SCRIPTS_AND_FILES_TO_PUBLISH/ROIs/"
    "download_and_resample_scripts/ROI_friendly_names.csv"
)

output_dir = "FISHER_Z/language_reward_multilingualism_graphs_mne"
os.makedirs(output_dir, exist_ok=True)


q_threshold = 0.20
fdr_method = "fdr_bh"

contrasts_to_plot = [
    "intact_minus_fix",
    "degraded_minus_fix",
    "intact_minus_degraded"
]

def safe_name(x):
    return (
        str(x)
        .replace(" ", "_")
        .replace("/", "-")
        .replace(">", "gt")
        .replace("<", "lt")
        .replace(".", "p")
    )


def get_contrast_title(contrast):
    if contrast == "intact_minus_fix":
        return "Intact > Baseline"
    if contrast == "degraded_minus_fix":
        return "Degraded > Baseline"
    if contrast == "intact_minus_degraded":
        return "Intact > Degraded"
    return contrast


def make_node_order(reward_labels, language_labels):
    return sorted(list(reward_labels)) + sorted(list(language_labels))


def make_node_colors(node_names, reward_set, language_set):
    colors = []

    for node in node_names:
        if node in reward_set:
            colors.append("#bdbdbd")
        elif node in language_set:
            colors.append("#ffffff")
        else:
            colors.append("#dddddd")

    return colors


def make_connectivity_matrix(edge_df, node_names):
    n_nodes = len(node_names)
    node_to_idx = {node: i for i, node in enumerate(node_names)}

    con = np.zeros((n_nodes, n_nodes), dtype=float)

    for _, row in edge_df.iterrows():
        reward_node = str(row["reward_label"])
        language_node = str(row["language_label"])
        beta = row["beta_multilingualism"]

        if reward_node not in node_to_idx:
            continue

        if language_node not in node_to_idx:
            continue

        i = node_to_idx[reward_node]
        j = node_to_idx[language_node]

        con[i, j] = beta
        con[j, i] = beta

    return con


def plot_mne_connectivity_circle(edge_df, contrast, output_png):
    if edge_df.empty:
        print(f"No Language–Reward edges found for {contrast} at FDR q < {q_threshold}")
        return

    edge_df = edge_df.dropna(
        subset=[
            "reward_label",
            "language_label",
            "beta_multilingualism",
            "q_multilingualism",
        ]
    ).copy()

    if edge_df.empty:
        print(f"No plottable edges found for {contrast}")
        return

    edge_df["reward_label"] = edge_df["reward_label"].astype(str)
    edge_df["language_label"] = edge_df["language_label"].astype(str)

    reward_set = set(edge_df["reward_label"])
    language_set = set(edge_df["language_label"])

    node_names = make_node_order(reward_set, language_set)

    node_colors = make_node_colors(
        node_names,
        reward_set,
        language_set
    )

    con = make_connectivity_matrix(
        edge_df,
        node_names
    )

    max_abs_beta = np.max(np.abs(con))

    if max_abs_beta == 0 or np.isnan(max_abs_beta):
        max_abs_beta = 1.0

    title = (
        "Effects of multilingualism on language-reward connectivity\n"
        f"{get_contrast_title(contrast)}, FDR p < {q_threshold}"
    )

    fig = plot_connectivity_circle(
        con,
        node_names,
        n_lines=len(edge_df),
        node_colors=node_colors,
        colormap="RdBu_r",
        vmin=-max_abs_beta,
        vmax=max_abs_beta,
        facecolor="white",
        textcolor="black",
        node_edgecolor="black",
        linewidth=2.0,
        title=title,
        colorbar=True,
        show=False,
    )

    if isinstance(fig, tuple):
        fig = fig[0]

    fig.savefig(
        output_png,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)

    print(f"Saved: {output_png}")


roi_df = pd.read_csv(roi_file)
friendly_df = pd.read_csv(friendly_file)

friendly_lookup = dict(
    zip(
        friendly_df["friendly_name"],
        friendly_df["short_friendly_name"],
    )
)

roi_df["full_label"] = [
    f"{row.network}.{int(row.roi_number)} {row.roi_name}"
    for _, row in roi_df.iterrows()
]

roi_df["short_label"] = roi_df["roi_name"].map(friendly_lookup)
roi_df["short_label"] = roi_df["short_label"].fillna(roi_df["roi_name"])
roi_df["short_label"] = roi_df["short_label"].astype(str)

network_lookup = dict(zip(roi_df["full_label"], roi_df["network"]))
short_lookup = dict(zip(roi_df["full_label"], roi_df["short_label"]))

edge_df = pd.read_csv(edge_glm_file)

edge_df["roi_i_network"] = edge_df["roi_i"].map(network_lookup)
edge_df["roi_j_network"] = edge_df["roi_j"].map(network_lookup)

edge_df["roi_i_short"] = edge_df["roi_i"].map(short_lookup)
edge_df["roi_j_short"] = edge_df["roi_j"].map(short_lookup)

# Keep only language–reward edges

lr_edges = edge_df[
    (
        (edge_df["roi_i_network"] == "Reward") &
        (edge_df["roi_j_network"] == "Language")
    )
    |
    (
        (edge_df["roi_i_network"] == "Language") &
        (edge_df["roi_j_network"] == "Reward")
    )
].copy()

lr_edges["reward_roi"] = np.where(
    lr_edges["roi_i_network"] == "Reward",
    lr_edges["roi_i"],
    lr_edges["roi_j"],
)

lr_edges["language_roi"] = np.where(
    lr_edges["roi_i_network"] == "Language",
    lr_edges["roi_i"],
    lr_edges["roi_j"],
)

lr_edges["reward_label"] = np.where(
    lr_edges["roi_i_network"] == "Reward",
    lr_edges["roi_i_short"],
    lr_edges["roi_j_short"],
)

lr_edges["language_label"] = np.where(
    lr_edges["roi_i_network"] == "Language",
    lr_edges["roi_i_short"],
    lr_edges["roi_j_short"],
)

lr_edges = lr_edges.dropna(
    subset=[
        "reward_roi",
        "language_roi",
        "reward_label",
        "language_label",
        "p_multilingualism",
        "beta_multilingualism",
    ]
).copy()

# Remove duplicate symmetric edges

lr_edges["edge_key"] = lr_edges.apply(
    lambda r: " -- ".join(
        sorted([str(r["reward_roi"]), str(r["language_roi"])])
    ),
    axis=1,
)

lr_edges = lr_edges.drop_duplicates(
    subset=["contrast", "edge_key"]
).copy()

lr_edges["abs_beta_multilingualism"] = lr_edges[
    "beta_multilingualism"
].abs()

print("Total Language–Reward edges:", len(lr_edges))

# FDR correction within each contrast

lr_edges["q_multilingualism"] = np.nan
lr_edges["fdr_reject"] = False

for contrast in contrasts_to_plot:
    mask = lr_edges["contrast"] == contrast

    pvals = lr_edges.loc[mask, "p_multilingualism"].values

    reject, qvals, _, _ = multipletests(
        pvals,
        alpha=q_threshold,
        method=fdr_method,
    )

    lr_edges.loc[mask, "q_multilingualism"] = qvals
    lr_edges.loc[mask, "fdr_reject"] = reject

lr_edges = lr_edges.sort_values(
    ["contrast", "q_multilingualism", "abs_beta_multilingualism"],
    ascending=[True, True, False],
)

lr_edges.to_csv(
    os.path.join(output_dir, "all_language_reward_edges_fdr_corrected.csv"),
    index=False,
)

# Plot FDR-surviving edges

summary_rows = []

for contrast in contrasts_to_plot:
    contrast_df = lr_edges[
        (lr_edges["contrast"] == contrast) &
        (lr_edges["q_multilingualism"] < q_threshold)
    ].copy()

    contrast_df = contrast_df.sort_values(
        "abs_beta_multilingualism",
        ascending=False,
    )

    contrast_df.to_csv(
        os.path.join(
            output_dir,
            f"{contrast}_language_reward_edges_fdr_q_lt_{safe_name(q_threshold)}.csv",
        ),
        index=False,
    )

    summary_rows.append({
        "contrast": contrast,
        "n_language_reward_edges_tested": int(
            (lr_edges["contrast"] == contrast).sum()
        ),
        "n_edges_surviving_fdr": len(contrast_df),
        "q_threshold": q_threshold,
        "fdr_method": fdr_method,
    })

    output_png = os.path.join(
        output_dir,
        f"{contrast}_language_reward_connectivity_circle_fdr_q_lt_{safe_name(q_threshold)}.png",
    )

    plot_mne_connectivity_circle(
        contrast_df,
        contrast,
        output_png,
    )

summary_df = pd.DataFrame(summary_rows)

summary_df.to_csv(
    os.path.join(output_dir, "fdr_summary.csv"),
    index=False,
)

print("Saved outputs to:", output_dir)
print("Main outputs:")
print("  all_language_reward_edges_fdr_corrected.csv")
print("  fdr_summary.csv")
print(
    f"  intact_minus_fix_language_reward_connectivity_circle_fdr_q_lt_{safe_name(q_threshold)}.png"
)
print(
    f"  degraded_minus_fix_language_reward_connectivity_circle_fdr_q_lt_{safe_name(q_threshold)}.png"
)
print(
    f"  intact_minus_degraded_language_reward_connectivity_circle_fdr_q_lt_{safe_name(q_threshold)}.png"
)