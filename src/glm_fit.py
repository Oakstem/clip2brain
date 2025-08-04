#!/usr/bin/env python3
"""
Full pipeline for GLM-based fMRI analysis with a binary feature regressor.
Assumes the fMRI data is preprocessed and the annotation (binary feature) is aligned.
"""

import os
import numpy as np
import pandas as pd
import nibabel as nib
import matplotlib.pyplot as plt
from scipy import ndimage

from nilearn import image, plotting, masking
from nilearn.glm.first_level import FirstLevelModel, make_first_level_design_matrix


def extract_onsets_durations(binary_vector, tr):
    """
    Extract onset and duration information from a binary feature vector.
    
    Parameters:
    -----------
    binary_vector : array-like
        Binary vector (0s and 1s) indicating presence/absence of feature
    tr : float
        Repetition time in seconds
        
    Returns:
    --------
    onsets : list
        List of onset times in seconds
    durations : list
        List of durations in seconds
    """
    onsets = []
    durations = []
    
    # Convert to numpy array if not already
    binary_vector = np.asarray(binary_vector)
    
    # Find indices where the feature changes
    change_indices = np.where(np.diff(np.r_[0, binary_vector, 0]) != 0)[0]
    
    # Extract onsets and durations
    for i in range(0, len(change_indices) - 1, 2):
        if i + 1 < len(change_indices):  # Make sure we have pairs
            onset_idx = change_indices[i]
            offset_idx = change_indices[i + 1]
            
            # Convert indices to seconds
            onset = onset_idx * tr
            duration = (offset_idx - onset_idx) * tr
            
            onsets.append(onset)
            durations.append(duration)
    
    return onsets, durations


def create_mask_from_data(fmri_img, std_threshold=1., opening_size=4, verbose=1):
    """
    Creates a mask from the fMRI data using nilearn's compute_epi_mask with improved parameters.
    
    Parameters:
    -----------
    fmri_img : niimg
        The fMRI image from which to compute the mask
    mask_threshold : float, optional (default=0.5)
        Threshold used for the mask creation
    opening_size : int, optional (default=4)
        Size of the morphological opening operation to remove small isolated areas
    closing_size : int, optional (default=5)
        Size of the morphological closing operation to fill holes
    verbose : int, optional (default=1)
        Verbosity level
        
    Returns:
    --------
    mask_img : Niimg
        The computed brain mask
    """
    try:
        from nilearn.masking import compute_epi_mask
        print("Computing EPI mask from fMRI data...")
        # Normalize the fMRI data to ensure positive values
        fmri_data = fmri_img.get_fdata()
        # fmri_data -= fmri_data.min()
        # Compute standard deviation across the time dimension (last axis)
        std_map = np.std(fmri_data, axis=-1)

        # Create a mask for dynamic voxels
        dynamic_mask_data = std_map > std_threshold
        # Shift data to make all values non-negative
        mask_img = nib.Nifti1Image(dynamic_mask_data.astype(np.float32), fmri_img.affine)
        # Use a higher threshold to avoid including non-brain voxels
        # mask_img = compute_epi_mask(
        #     normalized_fmri_img,
        #     lower_cutoff=mask_threshold,
        #     # upper_cutoff=0.9,
        #     opening=1,  # Reduced opening from opening_size (default 4)
        #     verbose=verbose
        # )
        
        # Clean the mask to ensure it's anatomically plausible
        # mask_img = clean_and_validate_mask(mask_img)
        
        # Check if mask is valid (not empty)
        mask_data = mask_img.get_fdata()
        if np.sum(mask_data) == 0:
            raise ValueError("Computed mask is empty. Try adjusting mask_threshold.")
            
        if verbose > 0:
            # Report on the mask coverage
            n_voxels = np.prod(mask_data.shape)
            coverage = 100 * np.sum(mask_data) / n_voxels
            print(f"Mask covers {coverage:.2f}% of the volume ({int(np.sum(mask_data))} voxels).")
            # Typical brain mask should cover between 10-50% depending on field of view
            if coverage > 60:
                print("Warning: Mask coverage seems unusually high. Consider visual inspection.")
            elif coverage < 5:
                print("Warning: Mask coverage seems unusually low. Consider visual inspection.")
                
        return mask_img
    except Exception as e:
        print(f"Error creating mask: {e}")
        print("Will attempt to proceed without explicit masking.")
        return None


def clean_and_validate_mask(mask_img):
    """
    Applies additional cleaning operations to ensure the mask is anatomically plausible.
    
    Parameters:
    -----------
    mask_img : niimg
        The brain mask to clean
        
    Returns:
    --------
    clean_mask_img : niimg
        The cleaned brain mask
    """
    mask_data = mask_img.get_fdata().astype(bool)
    
    # 1. Keep only the largest connected component (the brain)
    labeled_mask, num_labels = ndimage.label(mask_data)
    if num_labels > 1:
        sizes = ndimage.sum(mask_data, labeled_mask, range(1, num_labels + 1))
        largest_label = np.argmax(sizes) + 1
        mask_data = labeled_mask == largest_label
        print(f"Removed {num_labels - 1} disconnected components from the mask.")
    
    # 2. Fill holes in the mask
    mask_data = ndimage.binary_fill_holes(mask_data)
    
    # 3. Apply morphological operations to smooth the mask edges
    # mask_data = ndimage.binary_erosion(mask_data, iterations=1)
    # mask_data = ndimage.binary_dilation(mask_data, iterations=1)
    
    # Convert back to niimg
    clean_mask_img = nib.Nifti1Image(mask_data.astype(np.int8), mask_img.affine)
    return clean_mask_img


def visualize_mask(mask_img, fmri_img=None, display_mode='ortho', cut_coords=None):
    """
    Visualizes the brain mask for inspection.
    
    Parameters:
    -----------
    mask_img : niimg
        The brain mask to visualize
    fmri_img : niimg, optional
        If provided, shows the mask overlaid on a mean image of the fMRI data
    display_mode : str, optional
        Display mode for nilearn plotting
    cut_coords : tuple, optional
        Coordinates for the cuts
        
    Returns:
    --------
    None (displays the plot)
    """
    if fmri_img is not None:
        # Create a mean image from the fMRI data
        mean_img = image.mean_img(fmri_img)
        
        # Plot the mask on top of the mean image
        fig, ax = plt.subplots(1, 1, figsize=(10, 6))
        plotting.plot_roi(
            mask_img,
            bg_img=mean_img,
            display_mode=display_mode,
            cut_coords=cut_coords,
            title='Brain Mask (Yellow) on fMRI Data',
            cmap='viridis',       # Set background colormap
            axes=ax
        )
    else:
        # Plot only the mask
        plotting.plot_roi(
            mask_img,
            display_mode=display_mode,
            cut_coords=cut_coords,
            title='Brain Mask',
            cmap='viridis'  # Keep viridis when plotting only mask
        )
    
    plt.show()


def save_large_connected_blobs(z_map_img, threshold, min_blob_size, output_dir):
    """
    Thresholds a z-map, finds large connected blobs, and saves each as a mask.

    Parameters:
    -----------
    z_map_img : Niimg-like object
        The z-map image.
    threshold : float
        The z-score threshold to apply.
    min_blob_size : int
        The minimum number of voxels for a blob to be saved.
    output_dir : str
        The directory where blob masks will be saved.
    """
    print(f"Saving blobs with z > {threshold} and size >= {min_blob_size} to {output_dir}")

    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)

    # Get data and affine
    z_map_data = z_map_img.get_fdata()
    affine = z_map_img.affine

    # Threshold the z-map
    binary_map = z_map_data > threshold

    # Label connected components
    labeled_map, num_labels = ndimage.label(binary_map)
    print(f"Found {num_labels} initial blobs above threshold.")

    if num_labels == 0:
        print("No blobs found above the threshold.")
        return

    # Calculate sizes of labeled regions
    # We add 1 to num_labels because labels are 1-based, range goes up to num_labels+1
    # ndimage.sum calculates sum of binary_map within each label region, which equals the size
    blob_sizes = ndimage.sum(binary_map, labeled_map, range(1, num_labels + 1))

    # Save large blobs
    saved_blob_count = 0
    for i, blob_size in enumerate(blob_sizes):
        label = i + 1  # Labels are 1-based
        if blob_size >= min_blob_size:
            saved_blob_count += 1
            # Create a mask for the current blob
            blob_mask_data = (labeled_map == label).astype(np.int8)
            
            # Create a Nifti image for the mask
            blob_mask_img = nib.Nifti1Image(blob_mask_data, affine)
            
            # Define output filename
            blob_filename = os.path.join(output_dir, f'zmap_blob_{saved_blob_count}_size{int(blob_size)}_mask.nii.gz')
            
            # Save the blob mask
            nib.save(blob_mask_img, blob_filename)
            print(f"Saved blob mask to: {blob_filename} with size {blob_size} voxels")
            
    print(f"Saved {saved_blob_count} blobs meeting the size criterion.")


def create_mask_from_zmap(z_map_img, threshold, top_n_blobs=None):
    """
    Creates a binary mask from a z-map based on a threshold, optionally 
    keeping only the top N largest connected blobs.

    Parameters:
    -----------
    z_map_img : Niimg-like object
        The z-map image.
    threshold : float
        The z-score threshold to apply.
    top_n_blobs : int, optional
        If specified and > 0, only the top N largest connected components 
        (blobs) above the threshold will be included in the final mask. 
        If None or 0, all voxels above the threshold are included. Default is None.
        
    Returns:
    --------
    mask_img : Nifti1Image
        A Nifti1Image containing the resulting binary mask.
    """
    print(f"Creating mask from z-map with threshold > {threshold}")
    if top_n_blobs:
        print(f"Keeping top {top_n_blobs} largest blobs.")

    # Get data and affine
    z_map_data = z_map_img.get_fdata()
    affine = z_map_img.affine

    # Threshold the z-map
    binary_map = z_map_data > threshold

    if not top_n_blobs or top_n_blobs <= 0:
        # If not filtering by blob size, return the simple thresholded mask
        print("Including all voxels above threshold.")
        final_mask_data = binary_map.astype(np.int8)
    else:
        # Label connected components
        labeled_map, num_labels = ndimage.label(binary_map)
        print(f"Found {num_labels} initial blobs above threshold.")

        if num_labels == 0:
            print("No blobs found above the threshold. Returning empty mask.")
            final_mask_data = np.zeros_like(binary_map, dtype=np.int8)
        else:
            # Calculate sizes of labeled regions
            blob_sizes = ndimage.sum(binary_map, labeled_map, range(1, num_labels + 1))
            
            # Get the indices that would sort the blob sizes in descending order
            sorted_indices = np.argsort(blob_sizes)[::-1]
            
            # Select the top N blob labels (adjust N if fewer blobs exist)
            num_blobs_to_keep = min(top_n_blobs, num_labels)
            top_labels = [idx + 1 for idx in sorted_indices[:num_blobs_to_keep]] # +1 because labels are 1-based
            
            print(f"Selected top {len(top_labels)} blob(s) with sizes: {blob_sizes[sorted_indices[:num_blobs_to_keep]]}")
            
            # Create the final mask by including only the top N blobs
            final_mask_data = np.isin(labeled_map, top_labels).astype(np.int8)

    # Create and return the Nifti image
    mask_img = nib.Nifti1Image(final_mask_data, affine)
    return mask_img


def main():
    # --- PARAMETERS: update these parameters based on your study ---
    fmri_file = r"D:\Projects\Annotators\data\Sherlock\sherlock_fmri\fmri_data\sub1\derivatives\sherlock_movie_s1.nii"  # your preprocessed fMRI NIfTI file
    annotation_file = r"D:\Projects\Annotators\data\Sherlock\sherlock_annot\annotations\social_nonsocial.npy"  # CSV file with a 'feature' column (0/1 for every volume)
    mask_file = None  # Optional: path to a brain mask file (NIfTI)
    mask_std_threshold = 0.5  # Higher threshold to better distinguish brain from non-brain
    inspect_mask = True  # Set to True to visualize the mask before proceeding

    TR = 1.5  # Repetition time in seconds (modify as needed)
    n_scans = 1976  # Total number of volumes in the fMRI dataset

    # --- LOAD DATA ---
    # Load the preprocessed fMRI image
    fmri_img = image.load_img(fmri_file)
    n_scans = fmri_img.shape[-1]  # Get the number of volumes from the image
    print("Loaded fMRI data from:", fmri_file)

    # Load the annotation file (assumes a CSV format with a column "feature")
    try:
        annotations_df = np.load(annotation_file)
        annotations_df = pd.DataFrame(annotations_df, columns=['feature'])
        # convert -1 to 0
        annotations_df['feature'] = np.where(annotations_df['feature'] == -1, 0, annotations_df['feature'])
    except Exception as e:
        raise ValueError(f"Error loading the annotation file: {e}")

    if "feature" not in annotations_df.columns:
        raise ValueError("The annotation file must contain a column named 'feature'.")

    feature_vector = annotations_df['feature'].values
    if len(feature_vector) != n_scans:
        print("Warning: The number of annotations does not match the number of fMRI volumes.")
        print(f"  Annotations provided: {len(feature_vector)}; Expected: {n_scans}")

    # --- PREPARE MASK ---
    mask_img = None
    if mask_file and os.path.exists(mask_file):
        # If a mask file is provided, load it
        try:
            mask_img = image.load_img(mask_file)
            print(f"Loaded brain mask from: {mask_file}")
            
            # Clean and validate the loaded mask
            mask_img = clean_and_validate_mask(mask_img)
        except Exception as e:
            print(f"Error loading mask file: {e}")
            print("Will attempt to create mask automatically.")
            mask_img = create_mask_from_data(fmri_img, mask_std_threshold)
    else:
        # Otherwise, compute a mask from the data
        mask_img = create_mask_from_data(fmri_img, mask_std_threshold)
    
    # Visualize the mask if requested
    if inspect_mask and mask_img is not None:
        print("Displaying the brain mask for inspection...")
        visualize_mask(mask_img, fmri_img, display_mode='ortho')

    # --- DESIGN MATRIX ---
    # Create time points corresponding to the scan acquisition times.
    frame_times = np.arange(n_scans) * TR

    # Extract onset and duration information from the binary feature vector
    onsets, durations = extract_onsets_durations(feature_vector, TR)
    print(f"Extracted {len(onsets)} event blocks from feature vector")
    
    # Create a DataFrame with onset, duration, and amplitude (1) for the feature events
    events_df = pd.DataFrame({
        'onset': onsets,
        'duration': durations,
        'trial_type': ['feature'] * len(onsets),
        'modulation': [1.0] * len(onsets)
    })
    
    # Construct design matrix using the events DataFrame
    design_matrix = make_first_level_design_matrix(
        frame_times,
        events=events_df,
        hrf_model='glover'
    )
    
    print("Design matrix (first few rows):")
    print(design_matrix.head())

    # --- GLM FITTING ---
    # Initialize the FirstLevelModel with explicit mask
    try:
        first_level_model = FirstLevelModel(
            t_r=TR,
            hrf_model='glover',
            noise_model='ar1',
            standardize=False,
            mask_img=mask_img,
            smoothing_fwhm=5.0,  # Apply some spatial smoothing
            verbose=1
        )

        # Fit the model on your fmri data using the design matrix.
        first_level_model = first_level_model.fit(fmri_img, design_matrices=design_matrix)
        print("GLM fitting complete.")
    except ValueError as e:
        if "empty" in str(e) and "mask" in str(e):
            print("Error: The mask is empty. Trying again with no explicit mask...")
            # Try again with no mask (nilearn will compute one internally)
            first_level_model = FirstLevelModel(
                t_r=TR,
                hrf_model='glover',
                noise_model='ar1',
                standardize=False,
                mask_img=None,  # Let nilearn compute mask
                verbose=1
            )
            first_level_model = first_level_model.fit(fmri_img, design_matrices=design_matrix)
            print("GLM fitting complete (with automatically computed mask).")
        else:
            raise

    # --- CONTRAST DEFINITION & COMPUTATION ---
    # Define a contrast that tests the effect of the 'feature' regressor.
    # The design matrix might contain other columns (e.g., intercept, drift terms); here we build a vector that picks out 'feature'.
    contrast_vector = np.array([1 if col == 'feature' else 0 for col in design_matrix.columns])
    print("Contrast vector:", contrast_vector)

    # Compute the contrast, returning a statistical z-map
    z_map = first_level_model.compute_contrast(contrast_vector, output_type='z_score')
    print("Contrast computed. z-map obtained.")

    # --- VISUALIZATION ---
    # Plot the z-map using nilearn's plotting function.
    display = plotting.plot_stat_map(z_map,
                                     threshold=2.3,  # adjust threshold if needed
                                     display_mode="z",
                                     cut_coords=10,
                                     title="Activation Map for Feature")
    plt.show()  # This will open an interactive window with the plot
    
    # Plot the mask used (if available)
    if hasattr(first_level_model, 'masker_') and first_level_model.masker_.mask_img_ is not None:
        plotting.plot_roi(first_level_model.masker_.mask_img_,
                          bg_img=image.mean_img(fmri_img), # Add background for context
                          title="Brain Mask Used for GLM Analysis",
                          cmap='gray')      # Set background colormap
        plt.show()

    # --- SAVE THE RESULT ---
    # Save the z-map to a NIfTI file for further inspection or sharing.
    output_file = 'feature_activation_zmap.nii.gz'
    nib.save(z_map, output_file)
    print("Contrast map saved as:", output_file)
    
    # Save the mask if it was computed
    if hasattr(first_level_model, 'masker_') and first_level_model.masker_.mask_img_ is not None:
        mask_output = 'brain_mask_used.nii.gz'
        nib.save(first_level_model.masker_.mask_img_, mask_output)
        print(f"Mask saved as: {mask_output}")

    # --- SAVE LARGE BLOBS FROM Z-MAP ---
    z_map_threshold = 2.0  # Z-score threshold for blob detection
    min_blob_size_voxels = 700  # Minimum blob size in voxels
    blob_output_dir = './zmap_blobs'
    save_large_connected_blobs(z_map, z_map_threshold, min_blob_size_voxels, blob_output_dir)

    # --- CREATE MASK FROM Z-MAP (TOP BLOBS) ---
    zmap_mask_threshold = 3.0  # Threshold for the mask
    top_blobs_to_keep = None      # Number of top blobs to keep (set to None to keep all)
        
    # Construct filename based on input fmri file
    base_fmri_name = os.path.basename(fmri_file)
    name_part = base_fmri_name.split('.nii')[0] # Remove .nii or .nii.gz
    if top_blobs_to_keep:
        zmap_mask_output_file = f'{name_part}_zmap_mask_thresh{zmap_mask_threshold}_top{top_blobs_to_keep}.nii.gz'
    else:
        zmap_mask_output_file = f'{name_part}_zmap_mask_thresh{zmap_mask_threshold}_all.nii.gz'

    generated_mask = create_mask_from_zmap(z_map, zmap_mask_threshold, top_n_blobs=top_blobs_to_keep)
    nib.save(generated_mask, zmap_mask_output_file)
    print(f"Saved mask generated from z-map to: {zmap_mask_output_file}")


if __name__ == '__main__':
    main()

