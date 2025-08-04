import numpy as np
import pandas as pd
from pathlib import Path

resutls_dir = Path(r'D:\Projects\Annotators\data\moments\reduced_latents\llava_facing_llm_cls')
brain_train_split_names_path = Path(r"D:\Projects\data\Moments_in_Time_layla\fmri\osfstorage-archive\annotations\train.csv")
brain_test_split_names_path = Path(r"D:\Projects\data\Moments_in_Time_layla\fmri\osfstorage-archive\annotations\test.csv")

#%% Load data
# Load train split names
train_split_names = pd.read_csv(brain_train_split_names_path)
train_split_names = train_split_names['video_name'].values

# Load test split names
test_split_names = pd.read_csv(brain_test_split_names_path)
test_split_names = test_split_names['video_name'].values

# Load results
train_results = {}
test_results = {}
for result_file in resutls_dir.rglob('*.npy'):
    result = np.load(result_file, allow_pickle=True).item()
    feature_name = result_file.parent.stem.split('_')[0]
    split_name = result_file.stem.split('_')[0]
    if split_name == 'train':
        train_results[feature_name] = result
    else:
        test_results[feature_name] = result


#%% Lets create a dataframe for every feature, ordered by the video names in the split
def reorder_df(df, split_names):
    common_videos = [video for video in split_names if video in df.index]
    return df.loc[common_videos]

gt_columns = ['indoor', 'expanse', 'transitivity', 'agent distance',
       'facingness', 'joint action', 'communication', 'cooperation',
       'dominance', 'intimacy', 'valence', 'arousal', 'combined_facingness_distance']

ordered_train_results = {}
ordered_train_gt = {}
for feature_name, feature_results in train_results.items():
    ordered_results = {}
    ordered_gt = {}
    for ordered_name in train_split_names:
        if ordered_name in feature_results:
            ordered_results[ordered_name] = feature_results[ordered_name]['reduced_latent']
            ordered_gt[ordered_name] = feature_results[ordered_name]['original_gt']
        else:
            # set with np.nans
            ordered_results[ordered_name] = np.nan * np.ones_like(list(list(feature_results.values())[0].values())[0])
            ordered_gt[ordered_name] = np.nan * np.ones_like(list(list(feature_results.values())[0].values())[1])
    # create a df with the ordered results
    ordered_train_results[feature_name] = pd.DataFrame(ordered_results).T
    ordered_train_gt[feature_name] = pd.DataFrame(ordered_gt).T
    # set the columns for gt
    ordered_train_gt[feature_name].columns = gt_columns

ordered_test_results = {}
ordered_test_gt = {}
for feature_name, feature_results in test_results.items():
    ordered_results  = {}
    ordered_gt = {}
    for ordered_name in test_split_names:
        if ordered_name in feature_results:
            ordered_results[ordered_name] = feature_results[ordered_name]['reduced_latent']
            ordered_gt[ordered_name] = feature_results[ordered_name]['original_gt']
    # create a df with the ordered results
    ordered_test_results[feature_name] = pd.DataFrame(ordered_results).T
    ordered_test_gt[feature_name] = pd.DataFrame(ordered_gt).T
    # set the columns for gt
    ordered_test_gt[feature_name].columns = gt_columns

#%% Lets save the combined results into separate files
combined_results_path = resutls_dir.parent / 'combined_latent_csvs'
combined_results_path.mkdir(exist_ok=True)

def save_results(dd: dict, path: Path, prefix: str = ''):
    for feature_name, df in dd.items():
        df.to_csv(path / f'{prefix}_{feature_name}.csv')
        print(f'Saved {prefix}_{feature_name}.csv')

save_results(ordered_train_results, combined_results_path, 'train')
save_results(ordered_train_gt, combined_results_path, 'train_gt')
save_results(ordered_test_results, combined_results_path, 'test')
save_results(ordered_test_gt, combined_results_path, 'test_gt')

