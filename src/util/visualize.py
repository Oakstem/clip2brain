"""
Visualize brain encoding model results by plotting R2 scores and model comparisons.

This module provides functionality to:
1. Load and process R2 score data from encoding model results
2. Create distribution plots of R2 scores across brain regions
3. Compare model performances and generate visualization plots
4. Plot voxel-wise model comparisons
"""

import glob
import sys
import pickle
import argparse
import logging
from pathlib import Path
from typing import List, Tuple, Optional, Any, Union
from scipy.stats._stats_py import PearsonRResult

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.offline as pyo
import matplotlib.pyplot as plt
import seaborn as sns

# Configure logging with line buffering
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

# Force stdout to use line buffering
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(line_buffering=True)

def log_output(message: str) -> None:
    """Helper function to ensure proper output logging."""
    logger.info(message)
    sys.stdout.flush()

def get_brain_region(file: str) -> str:
    """
    Extract brain region name from a file path.
    
    Args:
        file: Path to the file containing brain region data
        
    Returns:
        Full brain region name (region_side)
    """
    roi_name = file.split('_')[-2]
    roi_side = file.split('_')[-1].split('.')[0].split('-')[-1]
    return "_".join([roi_name, roi_side])

def verify_data_format(data: Any, file_pattern: str, filepath: str) -> bool:
    """
    Verify that loaded data matches expected format.
    
    Args:
        data: Data to verify
        file_pattern: Pattern used to load the file ('rsq' or 'corr')
        filepath: Path to file for error messages
        
    Returns:
        True if data format is valid
        
    Raises:
        ValueError: If data format is invalid
    """
    if file_pattern == 'rsq':
        if not isinstance(data, np.ndarray):
            raise ValueError(f"R2 score file {filepath} should contain numpy array, got {type(data)}")
    else:  # corr
        if not isinstance(data, list) or not all(isinstance(x, PearsonRResult) for x in data) or not all(isinstance(x, float) for x in data):
            raise ValueError(f"Correlation file {filepath} should contain list of PearsonRResults")
    return True

def load_r2_data(results_path: str, clip_only: bool = False, file_pattern: str = 'rsq') -> Tuple[List[str], List[str], List[str], List[str], List[Union[np.ndarray, List]]]:
    """
    Load data from pickle files in the results directory.
    
    Args:
        results_path: Path to directory containing data files
        clip_only: If True, only load CLIP model results
        file_pattern: Pattern to match files ('rsq' for R2 scores, 'corr' for correlations)
        
    Returns:
        Tuple containing (file_paths, subject_names, brain_rois, model_types, data_arrays)
    
    Raises:
        FileNotFoundError: If no files found in the directory
        ValueError: If any file is corrupted or has invalid format
    """
    try:
        data_files = glob.glob(f'{results_path}/**/{file_pattern}*.p', recursive=True)
        if not data_files:
            raise FileNotFoundError(f"No files matching pattern '{file_pattern}' found in {results_path}")
        
        log_output(f"Found {len(data_files)} files matching pattern '{file_pattern}'")
        
        if clip_only:
            data_files = [file for file in data_files if '_clip' in file]
            if not data_files:
                raise ValueError("No CLIP model files found")
            model_type = ['_'.join(Path(file).name.split('_')[1:5]) for file in data_files]
        else:
            files_nonclip = [file for file in data_files if '_clip' not in file]
            model_type = ['_'.join(Path(file).stem.split('_')[1:-2]) for file in files_nonclip]
            clip_files = [file for file in data_files if '_clip' in file]
            clip_model_type = ['_'.join(Path(file).name.split('_')[1:-2]) for file in clip_files]
            data_files = files_nonclip + clip_files
            model_type = model_type + clip_model_type

        subj_names = [Path(file).parent.name for file in data_files]
        brain_rois = [get_brain_region(file) for file in data_files]
        
        data_arrays = []
        for file in data_files:
            try:
                with open(file, 'rb') as f:
                    data = pickle.load(f)
                    verify_data_format(data, file_pattern, file)
                    data_arrays.append(data)
            except (pickle.UnpicklingError, EOFError) as e:
                raise ValueError(f"Failed to load data from {file}: {str(e)}")
            except Exception as e:
                raise ValueError(f"Unexpected error loading {file}: {str(e)}")
        
        log_output("Successfully loaded all data")
        return data_files, subj_names, brain_rois, model_type, data_arrays
        
    except Exception as e:
        logger.error(f"Failed to load data: {str(e)}")
        raise

def prepare_dataframe(subj_names: List[str], brain_rois: List[str], model_type: List[str], 
                     r2_scores: List[np.ndarray], plots_path: str) -> pd.DataFrame:
    """
    Process raw R2 score data into a pandas DataFrame and save to CSV.
    
    Args:
        subj_names: List of subject names
        brain_rois: List of brain region names
        model_type: List of model types
        r2_scores: List of R2 scores
        plots_path: Path to save the processed data
        
    Returns:
        DataFrame containing processed data
    """
    try:
        r2_scores_mean = [np.mean(score) for score in r2_scores]
        r2_percentile = [np.percentile(score, 90) for score in r2_scores]
        
        full_data = list(zip(subj_names, brain_rois, model_type, r2_scores, 
                            r2_scores_mean, r2_percentile))
        df = pd.DataFrame(full_data, columns=['subject', 'brain_region', 'model_type',
                                            'r2_scores', 'r2_scores_mean', 'r2_90_percentile'])
        
        df = df.sort_values(by='brain_region')
        output_path = str(Path(plots_path) / 'r2_voxel_regression_scores.csv')
        df.to_csv(output_path, index=False)
        log_output(f'Saved dataframe to {output_path}')
        
        if df.empty:
            raise ValueError("No data to process after filtering")
            
        return df
    except Exception as e:
        logger.error(f"Failed to prepare DataFrame: {str(e)}")
        raise

def prepare_correlation_dataframe(correlation_files: List[str], brain_rois: List[str], 
                                model_type: List[str], correlations: List[List]) -> pd.DataFrame:
    """
    Process correlation data into a pandas DataFrame.
    
    Args:
        correlation_files: List of correlation file paths
        brain_rois: List of brain region names
        model_type: List of model types
        correlations: List of lists of PearsonRResults
        
    Returns:
        DataFrame containing correlation data
    """
    try:
        # Create list to store correlation data
        correlation_data = []
        
        for i, corr_results in enumerate(correlations):
            region = brain_rois[i]
            n_models = int(np.sqrt(len(corr_results)))  # Each region has n_models^2 correlations
            
            # Reshape results into matrix
            for idx1 in range(n_models):
                for idx2 in range(n_models):
                    result = corr_results[idx1 * n_models + idx2]
                    correlation_data.append({
                        'brain_region': region,
                        'model1': model_type[idx1],
                        'model2': model_type[idx2],
                        'correlation_stat': result.statistic if not np.isnan(result.statistic) else 0,
                        'p_value': result.pvalue if not np.isnan(result.pvalue) else 1
                    })
        
        df = pd.DataFrame(correlation_data)
        return df
        
    except Exception as e:
        logger.error(f"Failed to prepare correlation DataFrame: {str(e)}")
        raise

def plot_model_correlations(corr_df: pd.DataFrame, plots_path: str) -> None:
    """
    Create correlation plots between models using the correlation matrices.
    
    Args:
        corr_df: DataFrame containing correlation data with columns:
                brain_region, model1, model2, correlation_stat, p_value
        plots_path: Path to save the plots
    """
    try:
        if corr_df.empty:
            raise ValueError("No correlation data provided")

        models = corr_df['model1'].unique()
        
        # Create correlation matrix for each region and average them
        corr_matrices = []
        pval_matrices = []
        for region in corr_df['brain_region'].unique():
            region_df = corr_df[corr_df['brain_region'] == region]
            # Average duplicate entries
            stat_matrix = region_df.groupby(['model1', 'model2'])['correlation_stat'].mean().unstack()
            pval_matrix = region_df.groupby(['model1', 'model2'])['p_value'].mean().unstack()
            corr_matrices.append(stat_matrix.values)
            pval_matrices.append(pval_matrix.values)
        
        # Average correlation matrices across regions
        avg_corr = np.nanmean(corr_matrices, axis=0)
        avg_pval = np.nanmean(pval_matrices, axis=0)
        
        # Save correlations and p-values
        raw_output_path = str(Path(plots_path) / 'model_correlations_raw.csv')
        corr_df.to_csv(raw_output_path, index=False)
        log_output(f'Saved raw correlations to {raw_output_path}')
        
        # Save average matrices
        avg_corr_df = pd.DataFrame(avg_corr, index=models, columns=models)
        avg_pval_df = pd.DataFrame(avg_pval, index=models, columns=models)
        
        avg_stats_path = str(Path(plots_path) / 'model_correlations_average_stats.csv')
        avg_corr_df.to_csv(avg_stats_path)
        log_output(f'Saved average correlation statistics to {avg_stats_path}')
        
        avg_pvals_path = str(Path(plots_path) / 'model_correlations_average_pvals.csv')
        avg_pval_df.to_csv(avg_pvals_path)
        log_output(f'Saved average p-values to {avg_pvals_path}')
        
        # Create heatmaps for correlations and p-values
        for data, title, suffix in [
            (avg_corr, 'Model Correlations', 'correlations'),
            (avg_pval, 'Model Correlation P-values', 'pvalues')
        ]:
            fig = go.Figure(data=go.Heatmap(
                z=data,
                x=models,
                y=models,
                colorscale='RdBu' if suffix == 'correlations' else 'YlOrRd',
                zmid=0 if suffix == 'correlations' else None,
                text=np.round(data, 3),
                texttemplate='%{text}',
                textfont={"size": 10},
                hoverongaps=False
            ))
            
            fig.update_layout(
                title=title,
                xaxis_title='Model',
                yaxis_title='Model',
                width=800,
                height=800
            )
            
            output_path = str(Path(plots_path) / f'model_{suffix}.html')
            fig.write_html(output_path)
            log_output(f'Saved {suffix} plot to {output_path}')
        
    except Exception as e:
        logger.error(f"Failed to create correlation plots: {str(e)}")
        raise

def plot_r2_distributions(df: pd.DataFrame, plots_path: str) -> None:
    """
    Create boxplots of R2 score distributions for each model and brain region.
    
    Args:
        df: DataFrame containing the R2 scores
        plots_path: Path to save the plots
    """
    try:
        unq_models = df['model_type'].unique()
        if len(unq_models) == 0:
            raise ValueError("No models found in the data")
            
        for model in unq_models:
            try:
                model_df = df[df['model_type'] == model]
                brain_regions = model_df['brain_region'].unique()
                brain_regions = sorted(brain_regions)
                model_df = model_df.copy()  # Create a copy to avoid SettingWithCopyWarning
                model_df.loc[:, 'brain_region'] = pd.Categorical(model_df['brain_region'], 
                                                               categories=brain_regions, ordered=True)
                
                # Create a clean DataFrame without chaining
                df2 = model_df.copy()
                df2 = df2.explode('r2_scores')
                df2 = df2.loc[(df2['r2_scores'] != np.inf) & (df2['r2_scores'] != -np.inf)]
                df2 = df2.copy()  # Get a clean copy after filtering
                
                if df2.empty:
                    logger.warning(f"No valid R2 scores for model {model}")
                    continue
                
                fig = px.box(df2, x='brain_region', y='r2_scores', color='subject',
                            title=f'{model} R2 scores for each subject grouped by brain region')
                fig.update_yaxes(range=[-1, 1])
                output_path = str(Path(plots_path) / f'r2_{model}_voxel_distribution.html')
                fig.write_html(output_path)
                log_output(f'Saved plot to {output_path}')
                
            except Exception as e:
                logger.error(f"Failed to plot distribution for model {model}: {str(e)}")
                continue
                
    except Exception as e:
        logger.error(f"Failed to create R2 distribution plots: {str(e)}")
        raise

def plot_model_performance(df: pd.DataFrame, plots_path: str, 
                         col_to_use: str = 'r2_90_percentile') -> None:
    """
    Create bar plots comparing model performance across brain regions.
    
    Args:
        df: DataFrame containing the model performance data
        plots_path: Path to save the plots
        col_to_use: Column to use for performance metric
    """
    try:
        df_filtered = df[(df[col_to_use] != np.inf) & (df[col_to_use] != -np.inf)]
        if df_filtered.empty:
            raise ValueError(f"No valid data found for metric {col_to_use}")
        
        wandb_name = 'expert_pond'
        df_filtered = df_filtered.copy()  # Create a copy to avoid SettingWithCopyWarning
        df_filtered.loc[:, 'model_type'] = df_filtered['model_type'].apply(
            lambda x: x.replace(wandb_name, 'clip_finetuned'))
        
        output_path = str(Path(plots_path) / 'r2_voxel_regression_scores_filtered.csv')
        df_filtered.to_csv(output_path, index=False)
        log_output(f'Saved filtered dataframe to {output_path}')
        
        df_filtered = df_filtered.groupby(['model_type', 'brain_region'])[col_to_use].median()
        df_filtered = df_filtered.reset_index()
        
        fig = px.bar(df_filtered, x='brain_region', y=col_to_use, color='model_type',
                    title=f'Metric: {col_to_use}')
        fig.update_layout(barmode='group')
        output_path = str(Path(plots_path) / f'r2_model_vs_fmri_voxels_{col_to_use}.html')
        fig.write_html(output_path)
        log_output(f'Saved plot to {output_path}')
        
    except Exception as e:
        logger.error(f"Failed to create model performance plot: {str(e)}")
        raise

def plot_r2_comparison(df: pd.DataFrame, plots_path: str, 
                      model_indices: tuple = (1, 4)) -> None:
    """
    Create scatter plots comparing R2 scores between two models.
    
    Args:
        df: DataFrame containing the model data
        plots_path: Path to save the plots
        model_indices: Tuple of indices for the two models to compare
    """
    try:
        unq_models = df['model_type'].unique()
        if len(unq_models) < 2:
            raise ValueError("Need at least two models to compare")
            
        try:
            model_1_name = unq_models[model_indices[0]]
            model_2_name = unq_models[model_indices[1]]
        except IndexError:
            raise ValueError(f"Model indices {model_indices} out of range. Available models: {len(unq_models)}")
    
        model_1 = df[df['model_type'] == model_1_name].explode('r2_scores')
        model_2 = df[df['model_type'] == model_2_name].explode('r2_scores')
        
        if model_1.empty or model_2.empty:
            raise ValueError(f"No data found for models {model_1_name} and/or {model_2_name}")
        
        rows = 5
        cols = len(df['brain_region'].unique())//rows + 1
        fig, axs = plt.subplots(rows, cols, figsize=(25, 25))
        
        for i in range(rows):
            for j in range(cols):
                idx = i*cols + j
                if idx >= len(df['brain_region'].unique()):
                    break
                    
                roi = df['brain_region'].unique()[idx]
                # Get clean copies for each model
                roi_model_1 = model_1.loc[model_1['brain_region'] == roi].copy()
                roi_model_2 = model_2.loc[model_2['brain_region'] == roi].copy()
                
                roi_model_1.rename(columns={'r2_scores': model_1_name}, inplace=True)
                roi_model_2 = roi_model_2.rename(columns={'r2_scores': model_2_name})
                
                roi_model_1 = roi_model_1.reset_index(drop=True)
                roi_model_2 = roi_model_2.reset_index(drop=True)
                roi_model_1.loc[:, 'index'] = roi_model_1.index
                roi_model_2.loc[:, 'index'] = roi_model_2.index
                
                roi_model_1 = roi_model_1[['index', model_1_name]]
                roi_model_2 = roi_model_2[['index', model_2_name]]
                roi_model = pd.concat([roi_model_1, roi_model_2], axis=1)
                roi_model = roi_model.dropna()
                roi_model = roi_model.reset_index(drop=True)
                
                sns.scatterplot(data=roi_model, x=model_1_name, y=model_2_name, ax=axs[i, j])
                axs[i, j].set_title(roi)
                axs[i, j].set_xlim(-0.1, 1)
                axs[i, j].set_ylim(-0.1, 1)
        
        output_path = str(Path(plots_path) / f'r2_{model_1_name}_vs_{model_2_name}.jpg')
        plt.savefig(output_path, bbox_inches='tight', dpi=150)
        plt.close(fig)  # Close the figure to free memory
        log_output(f'Saved figure to {output_path}')
        
    except Exception as e:
        logger.error(f"Failed to create R2 comparison plot: {str(e)}")
        raise

def find_noise_ceiling(corr_files, subj_names, corr_rois, plots_path: str) -> None:
    """
    Calculate and plot the noise ceiling for the R2 scores.

    """
    try:
        # Load correlation data
        corr_data = []
        for i, file in enumerate(corr_files):
            with open(file, 'rb') as f:
                corr_results = pickle.load(f)
                corr_data.append(corr_results)

        # Calculate noise ceiling
        noise_ceilings = []
        for i, corr_results in enumerate(corr_data):
            n_models = int(np.sqrt(len(corr_results)))
            noise_ceil = np.nanmean([corr_results[j * n_models + j].statistic for j in range(n_models)])
            noise_ceilings.append(noise_ceil)

        # Save noise ceiling values
        noise_ceilings_df = pd.DataFrame({
            'subject': subj_names,
            'brain_region': corr_rois,
            'noise_ceiling': noise_ceilings
        })

        output_path = str(Path(plots_path) / 'noise_ceiling_values.csv')
        noise_ceilings_df.to_csv(output_path, index=False)
        log_output(f'Saved noise ceiling values to {output_path}')

        # Plot noise ceiling
        fig = go.Figure(data=go.Bar(
            x=subj_names,
            y=noise_ceilings,
            text=noise_ceilings,
            textposition='outside',
            marker_color='lightskyblue',
            hoverinfo='x+y'
        ))

        fig.update_layout(
            title='Noise Ceiling for R2 Scores',
            xaxis_title='Subject',
            yaxis_title='Noise Ceiling',
            width=800,
            height=800
        )

        output_path = str(Path(plots_path) / 'noise_ceiling_plot.html')
        fig.write_html(output_path)
        log_output(f'Saved noise ceiling plot to {output_path}')

    except Exception as e:
        logger.error(f"Failed to calculate noise ceiling: {str(e)}")
        raise

def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Visualize brain encoding model results.')
    parser.add_argument('--results-path', type=str,
                      default=r"D:\Projects\clip2brain\src\output\20250326_203738_reliability_filtered",
                      help='Path to encoding results directory')
    parser.add_argument('--clip-only', action='store_true',
                      help='Only process CLIP model results')
    parser.add_argument('--metric', type=str, default='r2_90_percentile',
                      choices=['r2_90_percentile', 'r2_scores_mean'],
                      help='Metric to use for model performance comparison')
    parser.add_argument('--model-indices', type=int, nargs=2, default=[1, 4],
                      help='Indices of models to compare in scatter plots')
    return parser.parse_args()

def main():
    """Main function to orchestrate the visualization pipeline."""
    args = parse_args()
    
    try:
        # Configuration
        results_path = Path(args.results_path)
        if not results_path.exists():
            raise FileNotFoundError(f"Results directory not found: {results_path}")
            
        plots_path = results_path.parent / 'plots'
        plots_path.mkdir(parents=True, exist_ok=True)
        log_output(f"Processing results from: {results_path}")
        
        # Load and process R2 data
        r2_files, subj_names, brain_rois, model_type, r2_scores = load_r2_data(
            results_path, args.clip_only, file_pattern='rsq')
        log_output(f"Loaded {len(r2_files)} R2 score files")
        
        df = prepare_dataframe(subj_names, brain_rois, model_type, r2_scores, plots_path)
        log_output("R2 data processing complete")
        
        # Generate R2 plots
        plot_r2_distributions(df, plots_path)
        plot_model_performance(df, plots_path, 'r2_90_percentile')
        plot_model_performance(df, plots_path, 'r2_scores_mean')
        # plot_r2_comparison(df, plots_path, tuple(args.model_indices))
        
        # Load and process correlation data
        # corr_files, subj_names, corr_rois, corr_models, correlations = load_r2_data(
        #     results_path, args.clip_only, file_pattern='corr')
        # log_output(f"Loaded {len(corr_files)} correlation files")
        #
        # corr_df = prepare_correlation_dataframe(corr_files, corr_rois, corr_models, correlations)
        # log_output("Correlation data processing complete")
        #
        # # Generate correlation plots
        # plot_model_correlations(corr_df, plots_path)
        # log_output("All visualizations generated successfully")
        
    except Exception as e:
        logger.error(f"Error during visualization: {str(e)}")
        raise

if __name__ == "__main__":
    main()
