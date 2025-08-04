"""
This script handles the modeling of brain responses using various feature spaces.
It supports both encoding model fitting and bootstrap testing with options for PCA
and different preprocessing steps.
"""
# TODO: create full latent vectors from llava and do PLS regression on voxel

import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
from scipy.stats import zscore
from sklearn.decomposition import PCA
import multiprocessing
import signal
import sys
import os
from copy import deepcopy

from encodingmodel.encoding_model import fit_encoding_model, bootstrap_test
from featureprep.feature_prep import (
    get_preloaded_features,
    extract_feature_with_image_order,
)
from util.data_util import load_subset_trials

# Global variables for multiprocessing
_pool = None
completed_subjects = []


def signal_handler(signum, frame):
    """Handle termination signals by cleaning up pool."""
    print("\nReceived termination signal. Cleaning up...")
    if _pool is not None:
        _pool.terminate()
        _pool.join()
    sys.exit(0)


class DataPreprocessor:
    """Handles data preprocessing operations like scaling and PCA transformation."""

    @staticmethod
    def scale(train_X: np.ndarray, test_X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Scale the data by removing zero variance features and normalizing."""
        # Remove activations with 0 variance
        variance = np.nanstd(train_X, axis=0).squeeze()
        non_zero_var = np.invert(np.isclose(variance, 0.))
        train_X = train_X[:, non_zero_var]
        test_X = test_X[:, non_zero_var]
        print(f'{np.sum(np.isclose(variance, 0.))} channels had a variance of zero')

        # Scale the data
        mean = np.nanmean(train_X, axis=0).squeeze()
        variance = np.nanstd(train_X, axis=0).squeeze()
        train_X = (train_X - mean) / variance
        test_X = (test_X - mean) / variance
        return train_X, test_X

    @staticmethod
    def check_explained_var_ratio(data: np.ndarray, transformed_data: np.ndarray,
                                  pca: PCA) -> Tuple[float, np.ndarray]:
        """Calculate PCA explained variance ratio."""
        orig_var = data.var(axis=0)
        tr_var = pca.inverse_transform(transformed_data).var(axis=0)
        explained_ratio = tr_var / orig_var
        explained_mean = explained_ratio.mean()
        return explained_mean, explained_ratio

    @staticmethod
    def project_to_pca(data: np.ndarray, n_components: int = 5,
                       pca: Optional[PCA] = None) -> Tuple[np.ndarray, PCA]:
        """Project data to PCA space."""
        if pca is None:
            pca = PCA(n_components=n_components, svd_solver="full")
            pca.fit(data)

        transformed_data = pca.transform(data)
        explained_var_mean, _ = DataPreprocessor.check_explained_var_ratio(
            data, transformed_data, pca
        )
        print(f"PCA Explained variance ratio mean: {explained_var_mean}")
        return transformed_data, pca


class DataLoader:
    """Handles loading and preprocessing of brain and feature data."""

    @staticmethod
    def load_embedding_features(feature_mat_path: Optional[str]) -> Optional[np.ndarray]:
        """Load embedding features from file."""
        if feature_mat_path is None or not Path(feature_mat_path).exists():
            return None

        if feature_mat_path.endswith(".npy"):
            feature_mat = np.load(feature_mat_path, allow_pickle=True)
        else:
            feature_mat = pd.read_csv(feature_mat_path, index_col=0).T.to_dict()
            feature_mat = {k: np.array(list(v.values())) for k, v in feature_mat.items()}

            if list(feature_mat.values())[0].ndim > 1:
                feature_mat.update({k: v.reshape(-1) for k, v in feature_mat.items()
                                    if not np.isnan(v).any()})
            feature_mat = pd.DataFrame(feature_mat).T.values

        return feature_mat

    @staticmethod
    def load_brain_data(brain_path: str) -> Tuple[np.ndarray, np.ndarray]:
        """Load and preprocess brain data from file."""
        print(f"Loading brain data from: {Path(brain_path).name}")
        br_data = np.load(brain_path, allow_pickle=True)
        if isinstance(br_data, dict):
            br_data = pd.DataFrame(br_data).T.values

        # Remove zero-sum columns
        bad_cols = (np.sum(br_data, axis=0) == 0)
        br_data = br_data[:, ~bad_cols]

        return br_data, bad_cols

    def process_data(self, br_data: np.ndarray, test_br_data: np.ndarray,
                     feature_mat: np.ndarray, test_feature_mat: np.ndarray,
                     args: argparse.Namespace) -> Dict[str, np.ndarray]:
        """Process brain and feature data with optional PCA."""
        preprocessor = DataPreprocessor()

        if args.feature_pca:
            feature_mat, test_feature_mat = preprocessor.scale(
                feature_mat, test_feature_mat
            )
            feature_mat, pca = preprocessor.project_to_pca(
                feature_mat, n_components=args.pca_nb
            )
            test_feature_mat, _ = preprocessor.project_to_pca(
                test_feature_mat, n_components=args.pca_nb, pca=pca
            )

        if args.voxel_pca:
            br_data, test_br_data = preprocessor.scale(br_data, test_br_data)
            br_data, pca = preprocessor.project_to_pca(
                br_data, n_components=args.voxel_pca_nb
            )
            test_br_data, _ = preprocessor.project_to_pca(
                test_br_data, n_components=args.voxel_pca_nb, pca=pca
            )

        return {
            "X_train": feature_mat,
            "Y_train": br_data,
            "X_test": test_feature_mat,
            "Y_test": test_br_data,
        }


class ModelRunner:
    """Handles model execution including fitting and testing."""

    def run(self, fm: np.ndarray, br: np.ndarray, full_data: Dict[str, np.ndarray],
            brain_roi_name: str, model_name: str, args: argparse.Namespace) -> None:
        """Run either bootstrap testing or model fitting based on args."""
        if args.test:
            print("Running Bootstrap Test")
            bootstrap_test(
                fm, br,
                model_name=model_name,
                subj=args.subj,
                saving_dir=args.saving_dir,
            )
        else:
            print("Fitting Encoding Models")
            fit_encoding_model(
                args,
                fm, br,
                full_data=full_data,
                brain_roi_name=brain_roi_name,
                model_name=model_name,
                subj=args.subj,
                fix_testing=args.fix_testing,
                cv=args.cv,
                saving=True,
                saving_dir=args.saving_dir,
            )


def parse_arguments() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Specify features to model from and parameters of the encoding model."
    )

    # Feature related arguments
    parser.add_argument("--subj", type=str, default=None,
                        help="Specify which subject to build model on. Currently supports 01, 02, 03, 04")
    parser.add_argument("--model", type=str, default="convnet", nargs="+",
                        help="Names of the features")
    parser.add_argument("--layer", type=str, default=None,
                        help="Name of the layer (e.g. input_layer1)")
    parser.add_argument("--feature_matrix", type=str, default=None,
                        help="Path to feature matrix (numpy array)")
    parser.add_argument("--test_feature_matrix", type=str, default=None,
                        help="Path to test feature matrix")
    parser.add_argument("--model_name_to_save", type=str, default=None,
                        help="Name to save the performance with")
    parser.add_argument("--results_dir", type=str, default=None,
                        help="path to the the features directory")
    parser.add_argument("--run_name", type=str, default=None,
                        help="Name to save the encoding results with")

    # Processing options
    parser.add_argument("--test", action="store_true", help="Run bootstrap testing")
    parser.add_argument("--fix_testing", action="store_true",
                        help="Use fixed sampling for training and testing")
    parser.add_argument("--cv", action="store_true", default=False,
                        help="Run cross-validation")
    parser.add_argument("--zscore", action="store_true", default=False,
                        help="Apply zscoring to brain data")

    # PCA options
    parser.add_argument("--feature_pca", action="store_true", default=False,
                        help="Apply PCA on embedding data")
    parser.add_argument("--pca_nb", default=20, type=int,
                        help="Number of components for feature PCA")
    parser.add_argument("--voxel_pca", action="store_true", default=False,
                        help="Apply PCA on voxel data")
    parser.add_argument("--voxel_pca_nb", default=5, type=int,
                        help="Number of components for voxel PCA")

    # Path configurations
    parser.add_argument("--output_dir", type=str, default="output",
                        help="Path to intermediate output directory")
    parser.add_argument("--saving_dir", type=str, default="output",
                        help="Path to save encoding model results")
    parser.add_argument("--features_dir", type=str, default="features",
                        help="Path to features directory")
    parser.add_argument("--subset_data", type=str, default=None,
                        help="Specify a category to subset training and testing data")
    parser.add_argument("--get_features_only", action="store_true", default=False,
                        help="Only generate and save feature matrix without running models")
    parser.add_argument("--feature_order", type=str, default=None,
                        help="Path to ordering of the feature matrix (numpy array)")

    args = parser.parse_args()

    # Additional path configurations
    args.fmri_data_path = Path(r"D:\Projects\Annotators\data\Sherlock\sherlock_fmri\selected_scenes_fmri")
    args.fmri_data_path = Path(r"D:\Projects\Annotators\data\Sherlock\sherlock_fmri\selected_scenes_fmri_masked")
    # args.fmri_data_path = Path(r"D:\Projects\Annotators\data\Sherlock\sherlock_fmri\selected_scenes_fmri_custom_masked")
    args.annot_filenames_path = Path("D:/Projects/data/Moments_in_Time_layla/fmri/osfstorage-archive/annotations")

    args.stage = 'train' if not args.test else 'test'

    # Handle test feature matrix path
    if args.test_feature_matrix is None and args.feature_matrix:
        args.test_feature_matrix = args.feature_matrix.replace("train", "test")

    args.encoding_model = "ridge"
    # args.encoding_model = "pls"

    return args


def process_subject(args_dict: Dict) -> Tuple[str, bool]:
    """Process a single subject's data in parallel."""
    # Convert dict back to Namespace
    args = argparse.Namespace(**args_dict)
    data_loader = DataLoader()
    model_runner = ModelRunner()

    subj = args.subj
    print(f"Starting processing for subject {subj}")

    try:
        search_path = Path(args.fmri_data_path) / args.stage
        brain_files = list(search_path.rglob(f"sub-{args.subj}/*.pkl"))
        if len(brain_files) == 0:
            brain_files = list(search_path.rglob(f"*_s{args.subj}_*.npy"))
        if not brain_files:
            print(f"No brain files found for subject {subj}")
            return subj, False

        # Handle subset data if specified
        subset_mask = None
        if args.subset_data:
            subset_mask = load_subset_trials(args.subj, args.subset_data)
            print(f"Subsetting data for category: {args.subset_data}")
            print(f"Number of trials in subset: {np.sum(subset_mask)}")

        for brain_path in brain_files:
            # Load and process brain data
            brain_roi_name = Path(brain_path).stem.split("_")[-1]
            br_data, bad_cols = data_loader.load_brain_data(str(brain_path))
            # skip large brain regions
            # if br_data.shape[1] > 1000:
            #     continue
            test_brain_path = str(brain_path).replace("train", "test")
            test_br_data, _ = data_loader.load_brain_data(test_brain_path)

            # Handle NaN trials and subset data if specified
            trial_mask = np.sum(np.isnan(br_data), axis=1) <= 0
            if subset_mask is not None:
                trial_mask = trial_mask & subset_mask
            br_data = br_data[trial_mask, :]

            test_trial_mask = np.sum(np.isnan(test_br_data), axis=1) <= 0
            if subset_mask is not None:
                test_trial_mask = test_trial_mask & subset_mask
            test_br_data = test_br_data[test_trial_mask, :]

            # Apply zscoring if requested
            if args.zscore:
                print("Zscoring brain data...")
                br_data = zscore(br_data)
                print(f"NaNs present: {np.any(np.isnan(br_data))}")
                print(f"All finite: {np.all(np.isfinite(br_data))}")

            # Load stimulus list
            try:
                stimulus_list = np.load(
                    f"{args.output_dir}/coco_ID_of_repeats_subj{args.subj}.npy"
                )
            except FileNotFoundError:
                if Path(args.annot_filenames_path).exists():
                    stimulus_list = pd.read_csv(
                    f'{args.annot_filenames_path}/{args.stage}.csv'
                ).values[:, 0]
                else:
                    print(f"Stimulus list not found for subject {subj}.")
                    stimulus_list = []


            # Load feature data
            if args.feature_matrix:
                feature_mat = data_loader.load_embedding_features(args.feature_matrix)
                test_feature_mat = data_loader.load_embedding_features(args.test_feature_matrix)
                model_name = args.model_name_to_save

                trial_mask2 = np.sum(np.isnan(feature_mat), axis=1) <= 0
                feature_mat = feature_mat[(trial_mask & trial_mask2), :]
                br_data = br_data[(trial_mask & trial_mask2), :]

                test_trial_mask2 = np.sum(np.isnan(test_feature_mat), axis=1) <= 0
                test_feature_mat = test_feature_mat[(test_trial_mask & test_trial_mask2), :]
                test_br_data = test_br_data[(test_trial_mask & test_trial_mask2), :]

                if args.feature_order is not None:
                    image_order = np.load(args.feature_order)
                    feature_mat = extract_feature_with_image_order(
                        stimulus_list, feature_mat, image_order
                    )
            else:
                # Load features from first model
                feature_mat = get_preloaded_features(
                    args.subj,
                    stimulus_list,
                    args.model[0],
                    layer=args.layer,
                    features_dir=args.features_dir,
                )
                model_name = f"{args.model[0]}_{args.layer}" if args.layer else args.model[0]

                # Add features from additional models if specified
                if len(args.model) > 1:
                    for model in args.model[1:]:
                        more_features = get_preloaded_features(
                            args.subj,
                            stimulus_list,
                            model,
                            features_dir=args.features_dir
                        )
                        feature_mat = np.hstack((feature_mat, more_features))
                        model_name += f"_{model}"

            # Process data
            full_data = data_loader.process_data(br_data, test_br_data, feature_mat, test_feature_mat, args)

            print("=======================")
            print(f"Running ridge encoding model on: {model_name}")
            print(f"Feature size: {feature_mat.shape}")
            print(f"Brain data size: {br_data.shape}")
            print("=======================")

            if not args.get_features_only:
                model_runner.run(
                    feature_mat,
                    br_data,
                    full_data=full_data,
                    brain_roi_name=brain_roi_name,
                    model_name=model_name,
                    args=args,
                )

        completed_subjects.append(subj)
        print(f"Completed processing for subject {subj}")
        return subj, True

    except Exception as e:
        print(f"Error processing subject {subj}: {e}")
        return subj, False


def update_model_name(args) -> str:
    """Update model name based on feature name."""
    feature_name = "_".join(Path(args.feature_matrix).stem.split('_')[1:])
    if 'gt' in args.feature_matrix:
        result = f"layla_{args.encoding_model}_{feature_name}"
    elif 'llava' in args.feature_matrix:
        result = f"llava_{args.encoding_model}_{feature_name}"
    else:
        result = f"{args.encoding_model}_{feature_name}"
    return result


def main():
    """Main execution function."""
    # Set up multiprocessing components
    global _pool, completed_subjects
    multiprocessing.freeze_support()
    manager = multiprocessing.Manager()
    completed_subjects = manager.list()  # Changed from set() to list()

    # Set up signal handlers
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    args = parse_arguments()
    print(args)

    # results_dir = Path(r"D:\Projects\Annotators\data\Sherlock\llava_joint_action_latents_combined")
    # results_dir = Path(r"D:\Projects\Annotators\data\Sherlock\llava_cls_general_desc_combined")
    # results_dir = Path(r"D:\Projects\Annotators\data\Sherlock\sherlock_gazelle_results_combined")
    # results_dir = Path(r"D:\Projects\Annotators\data\Sherlock\llava_general_desc_3s_combined")
    results_dir = Path(r"D:\Projects\Annotators\data\Sherlock\combined_latents_features\llava_communication_latents_combined")
    # results_dir = Path(args.results_dir)
    # results_dir = Path(r"D:\Projects\Annotators\data\moments\annotation_csvs")
    features_list = list(results_dir.rglob('*train*.npy'))
    # args.run_name = "masked_sherlock_communication"

    # add timestamp
    args.run_name = f"{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}_{args.run_name}"

    for feature_file in features_list:
        args.feature_matrix = str(feature_file)
        args.test_feature_matrix = args.feature_matrix.replace("train", "test")
        args.model_name_to_save = update_model_name(args)
        print(f"Running model on: {feature_file.stem}")

        # Create argument dictionaries for each subject
        subjects = [f"{i}" for i in range(1, 18)]    # todo: change to 1, 18
        subject_args = []
        completed_subjects[:] = []  # Changed from clear() to slice assignment

        for subj in subjects:
            args_copy = deepcopy(args.__dict__)
            args_copy['subj'] = subj
            subject_args.append(args_copy)

        # Process subjects in parallel
        try:
            _pool = multiprocessing.Pool(processes=8)
            results = _pool.map_async(process_subject, subject_args)

            # Wait for each subject to complete while allowing keyboard interrupts
            while not results.ready():
                try:
                    # Check status every second
                    results.wait(timeout=1)
                    print(f"\rCompleted subjects: {len(completed_subjects)}/4 ({', '.join(completed_subjects)})",
                          end="", flush=True)
                except TimeoutError:
                    continue

            # Check results and summarize
            completed = results.get()
            print("\nProcessing complete!")
            for subj, success in completed:
                if success:
                    print(f"Subject {subj} completed successfully")
                else:
                    print(f"Subject {subj} failed")

            print(f"\nTotal completed subjects: {len(completed_subjects)}/{len(subjects)}")

        finally:
            if _pool is not None:
                _pool.close()
                _pool.join()
                _pool = None


if __name__ == "__main__":
    main()
