from nilearn.glm.second_level import SecondLevelModel, non_parametric_inference
from nilearn.glm import threshold_stats_img
from nilearn import datasets
import pandas as pd
import os
import nibabel as nib
import argparse
import numpy as np
from pathlib import Path


# Usage example:
# python whole_brain_glm.py \
#   --imaging_path cope1.feat/stats/cope1.nii.gz \
#   --output_analysis_type intact_vs_baseline \
#   --n_permutations 500 \
#   --use_roi_mask no \
#   --use_permutation_testing yes \
#   --control_wm_csf yes


def get_cope_path(participant_id, imaging_path, derivatives_dir):
    cope_path = (
        Path(derivatives_dir)
        / participant_id
        / "func"
        / "fsl_level_1"
        / f"{participant_id}_ses-01_task-aliceloc_with_deg.gfeat"
        / imaging_path
    )

    if not cope_path.exists():
        print(f"Cope path does not exist for participant: {participant_id}")

    return str(cope_path)


def get_wm_csf_summary(participant_id, derivatives_dir):
    """
    Returns one WM and one CSF value per participant.

    This averages each run's WM_meants.txt and CSF_meants.txt over time,
    then averages across runs.
    """
    func_dir = Path(derivatives_dir) / participant_id / "func" / "fsl_level_1"

    nuisance_dirs = sorted(
        func_dir.glob(
            f"{participant_id}_ses-01_task-aliceloc_run-*_bold/nuisance"
        )
    )

    wm_values = []
    csf_values = []

    for nuisance_dir in nuisance_dirs:
        wm_file = nuisance_dir / "WM_meants.txt"
        csf_file = nuisance_dir / "CSF_meants.txt"

        if wm_file.exists() and csf_file.exists():
            wm_values.append(np.mean(np.loadtxt(wm_file)))
            csf_values.append(np.mean(np.loadtxt(csf_file)))

    if len(wm_values) == 0 or len(csf_values) == 0:
        print(f"Missing WM/CSF files for participant: {participant_id}")
        return np.nan, np.nan

    return np.mean(wm_values), np.mean(csf_values)


def permutation_testing(second_level_input, design_matrix, mask, args):
    output = non_parametric_inference(
        second_level_input=second_level_input,
        second_level_contrast="multilingualism",
        design_matrix=design_matrix,
        n_perm=args.n_permutations,
        two_sided_test=True,
        mask=mask,
        n_jobs=4,
        random_state=None,
        tfce=True,
        threshold=None,
    )

    return output


def z_map_testing(second_level_input, design_matrix, mask, args):
    slm = SecondLevelModel(mask_img=mask).fit(
        second_level_input,
        design_matrix=design_matrix,
    )

    z_map = slm.compute_contrast(
        "multilingualism",
        output_type="z_score",
    )

    print("Thresholding z-map with alpha =", args.alpha)

    output = threshold_stats_img(
        stat_img=z_map,
        mask_img=mask,
        alpha=args.alpha,
        height_control="fpr",
        cluster_threshold=20,
        two_sided=True,
    )

    return output


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--imaging_path",
        type=str,
        default=None,
        help="Path to .nii.gz file inside the participant .gfeat directory.",
    )
    parser.add_argument(
        "--output_analysis_type",
        type=str,
        default=None,
        help="Type of analysis to perform, e.g. 'deg_vs_baseline'.",
    )
    parser.add_argument(
        "--n_permutations",
        type=int,
        default=1000,
        help="Number of permutations for non-parametric inference.",
    )
    parser.add_argument(
        "--use_roi_mask",
        type=str,
        required=True,
        help="'yes' or 'no'. Whether to use reward ROI mask.",
    )
    parser.add_argument(
        "--use_lang_mask",
        type=str,
        required=True,
        help="'yes' or 'no'. Whether to use language ROI mask.",
    )
    parser.add_argument(
        "--use_permutation_testing",
        type=str,
        required=True,
        help="'yes' or 'no'. Whether to use permutation testing.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.01,
        help="Alpha level for thresholding in parametric testing.",
    )
    parser.add_argument(
        "--control_wm_csf",
        type=str,
        default="no",
        help="'yes' or 'no'. Whether to add WM and CSF as second-level covariates.",
    )
    parser.add_argument(
        "--derivatives_dir",
        type=str,
        default="/data/team/Aptitude/bids_alldata/derivatives",
        help="Path to derivatives directory.",
    )
    parser.add_argument(
        "--questionnaire_path",
        type=str,
        default="/data/team/Aptitude/bids_alldata/derivatives/questionnaires_all_sub/questionnaire_data_all_sub_2024-07-26.tsv",
        help="Path to questionnaire TSV file.",
    )

    args = parser.parse_args()

    if args.imaging_path is None:
        raise ValueError("--imaging_path must be provided.")

    if args.output_analysis_type is None:
        raise ValueError("--output_analysis_type must be provided.")

    cols = [
        "participant_id",
        "group-code",
        "dyslexia",
        "age",
        "Sex",
        "edu",
        "entropy_competence_speak",
        "USAGE_WILLINGNESS",
        "Hand_index",
    ]

    questionnaire_data = pd.read_csv(
        args.questionnaire_path,
        usecols=cols,
        sep="\t",
    )

    print(
        "Total number of participants in questionnaire data:",
        len(questionnaire_data),
    )

    questionnaire_data = questionnaire_data[
        questionnaire_data["group-code"].isin(["G", "P"])
        & (questionnaire_data["dyslexia"] == 0)
    ]

    print(
        "Number of participants after filtering for group and dyslexia:",
        len(questionnaire_data),
    )

    indices_of_relevant_participants = questionnaire_data[
        "participant_id"
    ].tolist()

    indices_of_relevant_participants = [
        participant_id
        for participant_id in indices_of_relevant_participants
        if os.path.exists(
            get_cope_path(
                participant_id,
                args.imaging_path,
                args.derivatives_dir,
            )
        )
    ]

    print(
        "Number of participants after filtering for existing cope files:",
        len(indices_of_relevant_participants),
    )

    questionnaire_data = questionnaire_data[
        questionnaire_data["participant_id"].isin(
            indices_of_relevant_participants
        )
    ].reset_index(drop=True)

    second_level_input = [
        get_cope_path(
            participant_id,
            args.imaging_path,
            args.derivatives_dir,
        )
        for participant_id in indices_of_relevant_participants
    ]

    questionnaire_data["Sex"] = questionnaire_data["Sex"].apply(
        lambda x: -0.5 if x == "m" else 0.5
    )

    design_matrix = pd.DataFrame(
        {
            "intercept": [1] * len(questionnaire_data),
            "multilingualism": questionnaire_data[
                "entropy_competence_speak"
            ],
            "sex": questionnaire_data["Sex"],
            "age": questionnaire_data["age"],
            "education": questionnaire_data["edu"],
            "handedness": questionnaire_data["Hand_index"],
        }
    )

    if args.control_wm_csf == "yes":
        wm_values = []
        csf_values = []

        for participant_id in questionnaire_data["participant_id"]:
            wm, csf = get_wm_csf_summary(
                participant_id,
                args.derivatives_dir,
            )
            wm_values.append(wm)
            csf_values.append(csf)

        design_matrix["wm"] = wm_values
        design_matrix["csf"] = csf_values

        valid_rows = ~design_matrix[["wm", "csf"]].isna().any(axis=1)

        design_matrix = design_matrix.loc[valid_rows].reset_index(drop=True)
        questionnaire_data = questionnaire_data.loc[
            valid_rows
        ].reset_index(drop=True)

        indices_of_relevant_participants = questionnaire_data[
            "participant_id"
        ].tolist()

        second_level_input = [
            get_cope_path(
                participant_id,
                args.imaging_path,
                args.derivatives_dir,
            )
            for participant_id in indices_of_relevant_participants
        ]

        print(
            "Number of participants after filtering for WM/CSF files:",
            len(questionnaire_data),
        )

    columns_to_center = [
        "multilingualism",
        "sex",
        "age",
        "education",
        "handedness",
    ]

    if args.control_wm_csf == "yes":
        columns_to_center += ["wm", "csf"]

    for column in columns_to_center:
        design_matrix[column] = (
            design_matrix[column] - design_matrix[column].mean()
        )

    print("Design matrix columns:")
    print(design_matrix.columns.tolist())
    print("Design matrix shape:", design_matrix.shape)
    print("Number of second-level images:", len(second_level_input))

    if len(second_level_input) != len(design_matrix):
        raise ValueError(
            "Mismatch between number of images and design matrix rows."
        )

    if args.use_roi_mask == "yes":
        # mask = nib.load("reward_mask_top50_binary.nii.gz")
        mask = nib.load("/data/team/fiorinoj00/SCRIPTS_AND_FILES_TO_PUBLISH/ROIs/Reward.nii.gz")
        print("Using ROI mask for analysis.")
    elif args.use_lang_mask == "yes":
        # mask = nib.load("lang_mask_top50_binary.nii.gz")
        mask = nib.load("/data/team/fiorinoj00/SCRIPTS_AND_FILES_TO_PUBLISH/ROIs/Language.nii.gz")
        print("Using language ROI mask for analysis.")
    else:
        mask = datasets.load_mni152_brain_mask(resolution=2)
        print("Using whole brain mask for analysis.")

    if mask.header.get_zooms()[0] == 1:
        print("Mask is using 1mm resolution.")
    elif mask.header.get_zooms()[0] == 2:
        print("Mask is using 2mm resolution.")
    else:
        print("Mask is using an unexpected resolution.")

    # mask_string = "_reward_mask" if args.use_roi_mask == "yes" else ""
    mask_string = "_lang_mask" if args.use_lang_mask == "yes" else ""

    if args.control_wm_csf == "yes":
        mask_string += "_wm_csf_controlled"

    out_dir = f"results/{args.output_analysis_type}{mask_string}"
    os.makedirs(out_dir, exist_ok=True)

    if args.use_permutation_testing == "yes":
        print("Using non-parametric permutation testing.")
        output = permutation_testing(
            second_level_input,
            design_matrix,
            mask,
            args,
        )

        nib.save(
            output["tfce"],
            f"{out_dir}/multilingualism_tfce_map_"
            f"{args.output_analysis_type}{mask_string}_"
            f"{args.n_permutations}.nii.gz",
        )

        nib.save(
            output["logp_max_tfce"],
            f"{out_dir}/multilingualism_logp_max_tfce_map_"
            f"{args.output_analysis_type}{mask_string}_"
            f"{args.n_permutations}.nii.gz",
        )

    else:
        print("Using parametric z-map testing.")
        output = z_map_testing(
            second_level_input,
            design_matrix,
            mask,
            args,
        )

        nib.save(
            output[0],
            f"{out_dir}/multilingualism_z_map_"
            f"{args.output_analysis_type}{mask_string}_"
            f"alpha_{args.alpha}.nii.gz",
        )

    design_matrix.to_csv(
        f"{out_dir}/design_matrix_{args.output_analysis_type}{mask_string}.tsv",
        sep="\t",
        index=False,
    )

    print("Analysis complete.")
    print("Results saved to:", out_dir)


if __name__ == "__main__":
    main()