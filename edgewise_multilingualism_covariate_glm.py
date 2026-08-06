import os
import re
import numpy as np
import pandas as pd
from scipy.stats import t as t_dist

fisher_dir = "FISHER_Z/exported_subject_level_RRC"
roi_file = "ROI_names_parsed.csv"
questionnaire_path = "/data/team/Aptitude/bids_alldata/derivatives/questionnaires_all_sub/questionnaire_data_all_sub_2024-07-26.tsv"

imaging_path = "cope1.feat/stats/cope1.nii.gz"

output_dir = "FISHER_Z/multilingualism_covariate_edgewise_glm"
os.makedirs(output_dir, exist_ok=True)

def get_cope_path(participant_id, imaging_path):
    return (
        "/data/team/Aptitude/bids_alldata/derivatives/"
        f"{participant_id}/func/fsl_level_1/"
        f"{participant_id}_ses-01_task-aliceloc_with_deg.gfeat/"
        f"{imaging_path}"
    )

roi_df = pd.read_csv(roi_file)

roi_labels = [
    f"{row.network}.{int(row.roi_number)} {row.roi_name}"
    for _, row in roi_df.iterrows()
]

cols = [
    "participant_id",
    "group-code",
    "dyslexia",
    "age",
    "Sex",
    "edu",
    "entropy_competence_speak",
    "Hand_index",
]

q = pd.read_csv(questionnaire_path, sep="\t", usecols=cols)

print("Total questionnaire participants:", len(q))

q = q[
    (q["group-code"].isin(["G", "P"])) &
    (q["dyslexia"] == 0)
].copy()

print("After group/dyslexia filtering:", len(q))

q["cope_path"] = q["participant_id"].apply(
    lambda pid: get_cope_path(pid, imaging_path)
)

q = q[q["cope_path"].apply(os.path.exists)].copy()
q = q.reset_index(drop=True)

print("After excluding missing cope paths:", len(q))

# Subject1...Subject114 correspond to this post-filtered order.
q["export_subject_number"] = np.arange(1, len(q) + 1)

# Load RRC matrices from CONN
pattern = re.compile(r"Subject(\d+)_Condition(\d+)")

subject_data = {}

for fname in os.listdir(fisher_dir):
    if not fname.endswith(".csv"):
        continue

    m = pattern.search(fname)
    if m is None:
        continue

    subj = int(m.group(1))
    cond = int(m.group(2))

    mat = pd.read_csv(
        os.path.join(fisher_dir, fname),
        header=None
    ).values

    subject_data.setdefault(subj, {})
    subject_data[subj][cond] = mat

print("Subjects found in RRC files:", len(subject_data))

# Build contrast matrices
rows = []
intact_minus_fix = []
degraded_minus_fix = []
intact_minus_degraded = []

for _, row in q.iterrows():
    subj = int(row["export_subject_number"])

    if subj not in subject_data:
        print(f"Skipping Subject{subj}: no RRC files")
        continue

    conds = subject_data[subj]

    if not all(c in conds for c in [1, 2, 3]):
        print(f"Skipping Subject{subj}: missing condition")
        continue

    fix = conds[1]
    intact = conds[2]
    degraded = conds[3]

    intact_minus_fix.append(intact - fix)
    degraded_minus_fix.append(degraded - fix)
    intact_minus_degraded.append(intact - degraded)
    rows.append(row)

analysis_df = pd.DataFrame(rows).reset_index(drop=True)

print("Subjects included in GLM:", len(analysis_df))

if len(analysis_df) != 114:
    print("WARNING: expected 114 subjects. Check filtering and RRC files.")


analysis_df[
    [
        "export_subject_number",
        "participant_id",
        "age",
        "Sex",
        "edu",
        "Hand_index",
        "entropy_competence_speak",
        "cope_path",
    ]
].to_csv(
    os.path.join(output_dir, "subject_mapping_used_for_glm.csv"),
    index=False
)

# Build design matrix
analysis_df["sex_numeric"] = analysis_df["Sex"].apply(
    lambda x: -0.5 if str(x).lower() == "m" else 0.5
)

design = pd.DataFrame({
    "intercept": 1.0,
    "multilingualism": analysis_df["entropy_competence_speak"].astype(float),
    "sex": analysis_df["sex_numeric"].astype(float),
    "age": analysis_df["age"].astype(float),
    "education": analysis_df["edu"].astype(float),
    "handedness": analysis_df["Hand_index"].astype(float),
})

for col in ["multilingualism", "sex", "age", "education", "handedness"]:
    design[col] = design[col] - design[col].mean()

design.to_csv(
    os.path.join(output_dir, "design_matrix.csv"),
    index=False
)

X = design.values
contrast_col = design.columns.get_loc("multilingualism")

# Edgewise GLM
def edgewise_glm(mats, contrast_name):
    Y = np.stack(mats, axis=0)
    n_sub, n_roi, _ = Y.shape

    Y2d = Y.reshape(n_sub, -1)

    XtX_inv = np.linalg.pinv(X.T @ X)
    beta_hat = XtX_inv @ X.T @ Y2d

    residuals = Y2d - X @ beta_hat
    df = n_sub - np.linalg.matrix_rank(X)

    sigma2 = np.sum(residuals ** 2, axis=0) / df
    se = np.sqrt(sigma2 * XtX_inv[contrast_col, contrast_col])

    beta = beta_hat[contrast_col, :]
    tvals = beta / se
    pvals = 2 * (1 - t_dist.cdf(np.abs(tvals), df=df))

    beta_mat = beta.reshape(n_roi, n_roi)
    t_mat = tvals.reshape(n_roi, n_roi)
    p_mat = pvals.reshape(n_roi, n_roi)

    pd.DataFrame(beta_mat, index=roi_labels, columns=roi_labels).to_csv(
        os.path.join(output_dir, f"{contrast_name}_multilingualism_beta_matrix.csv")
    )

    pd.DataFrame(t_mat, index=roi_labels, columns=roi_labels).to_csv(
        os.path.join(output_dir, f"{contrast_name}_multilingualism_t_matrix.csv")
    )

    pd.DataFrame(p_mat, index=roi_labels, columns=roi_labels).to_csv(
        os.path.join(output_dir, f"{contrast_name}_multilingualism_p_matrix.csv")
    )

    edge_rows = []

    for i in range(n_roi):
        for j in range(n_roi):
            edge_rows.append({
                "contrast": contrast_name,
                "roi_i": roi_labels[i],
                "roi_j": roi_labels[j],
                "beta_multilingualism": beta_mat[i, j],
                "t_multilingualism": t_mat[i, j],
                "p_multilingualism": p_mat[i, j],
                "n_subjects": n_sub,
                "df": df,
            })

    edge_df = pd.DataFrame(edge_rows)

    edge_df.to_csv(
        os.path.join(output_dir, f"{contrast_name}_multilingualism_edgewise_glm.csv"),
        index=False
    )

    return edge_df

intact_results = edgewise_glm(
    intact_minus_fix,
    "intact_minus_fix"
)

degraded_results = edgewise_glm(
    degraded_minus_fix,
    "degraded_minus_fix"
)

intact_minus_degraded_results = edgewise_glm(
    intact_minus_degraded,
    "intact_minus_degraded"
)

combined = pd.concat(
    [intact_results, degraded_results, intact_minus_degraded_results],
    ignore_index=True
)

combined.to_csv(
    os.path.join(output_dir, "combined_multilingualism_edgewise_glm.csv"),
    index=False
)

print("Saved outputs to:", output_dir)
print("Saved:")
print("  subject_mapping_used_for_glm.csv")
print("  design_matrix.csv")
print("  intact_minus_fix_multilingualism_beta_matrix.csv")
print("  intact_minus_fix_multilingualism_t_matrix.csv")
print("  intact_minus_fix_multilingualism_p_matrix.csv")
print("  degraded_minus_fix_multilingualism_beta_matrix.csv")
print("  degraded_minus_fix_multilingualism_t_matrix.csv")
print("  degraded_minus_fix_multilingualism_p_matrix.csv")
print("  intact_minus_degraded_multilingualism_beta_matrix.csv")
print("  intact_minus_degraded_multilingualism_t_matrix.csv")
print("  intact_minus_degraded_multilingualism_p_matrix.csv")
print("  combined_multilingualism_edgewise_glm.csv")