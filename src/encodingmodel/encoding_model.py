import os
from random import weibullvariate
import torch
import pickle
import numpy as np
from sklearn import linear_model
from sklearn.cross_decomposition import PLSRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from tqdm import tqdm
from sklearn.model_selection import (
    KFold,
    PredefinedSplit,
    train_test_split,
    ShuffleSplit, BaseCrossValidator, GridSearchCV,
)

# from sklearn.metrics import r2_score, r2_modified
from scipy.stats import pearsonr
from util.util import r2_score, r2_modified
# from sklearn.metrics import r2_score
from encodingmodel.ridge import RidgeCVEstimator
from encodingmodel.rdm_cv import RDMCrossValidator

if torch.cuda.is_available():
    device = "cuda:0"
# MPS has no SVD support thus making calculations slower
# elif torch.backends.mps.is_available():
#     device = 'mps'
else:
    device = 'cpu'
print(device)


def additional_models_evaluation(x_train, y_train, x_test, y_test, cv=None, alphas=None):
    if cv is None:
        cv = RDMCrossValidator(n_splits=5, groups=train_groups)

    # find best model for all 3
    ridge = solve_ridge(y_train, x_train, cv, alphas)
    lasso = solve_lasso(y_train, x_train, cv)
    elasticnet = solve_elasticnet(y_train, x_train, cv)

    ridge_score = ridge.score(x_test, y_test)
    lasso_score = lasso.score(x_test, y_test)
    elasticnet_score = elasticnet.score(x_test, y_test)

    print(f'Ridge: {ridge_score}, Lasso: {lasso_score}, ElasticNet: {elasticnet_score}')
    model_index = np.argmax([ridge_score, lasso_score, elasticnet_score])
    model_list = [ridge, lasso, elasticnet]
    print(f'Best model: {model_index}')

    return model_list[model_index]

def solve_ridge(y: np.array, x: np.array, cv: BaseCrossValidator, param_grid=None) -> linear_model.Ridge:
    if param_grid is None:
        param_grid = {
            'alpha': [0, 0.1, 1.0, 10.0],
        }
    else:
        param_grid = {
            'alpha': param_grid,
        }

    grid_search = GridSearchCV(estimator=linear_model.Ridge(), param_grid=param_grid, cv=cv, scoring='neg_mean_squared_error', verbose=1)
    grid_search.fit(x, y)

    best_model = grid_search.best_estimator_
    return best_model


def solve_lasso(y: np.array, x: np.array, cv: BaseCrossValidator) -> linear_model.Lasso:
    param_grid = {
        'alpha': [0.1, 1.0, 10.0],
    }

    grid_search = GridSearchCV(estimator=linear_model.Lasso(), param_grid=param_grid, cv=cv, scoring='r2')
    grid_search.fit(x, y)

    best_model = grid_search.best_estimator_
    return best_model


def solve_elasticnet(y: np.array, x: np.array, cv: BaseCrossValidator) -> linear_model.ElasticNet:
    param_grid = {
        'alpha': [0.1, 1.0, 10.0],
        'l1_ratio': [0.1, 0.5, 0.9]
    }

    grid_search = GridSearchCV(estimator=linear_model.ElasticNet(), param_grid=param_grid, cv=cv, scoring='r2')
    grid_search.fit(x, y)

    best_model = grid_search.best_estimator_
    return best_model


def scoring(y, yhat):
    return -torch.nn.functional.mse_loss(yhat, y)

def train_pls_model(X, y, n_components_range=range(1, 20)):
    """Train PLS model with cross-validation"""
    pipeline = Pipeline([('pls', PLSRegression())])
    param_grid = {'pls__n_components': list(n_components_range)}
    cv = KFold(n_splits=4, shuffle=True, random_state=42)
    grid = GridSearchCV(pipeline, param_grid, cv=cv, scoring='r2')
    grid.fit(X, y)

    return grid.best_estimator_, grid.best_score_, grid.best_params_['pls__n_components']

def ridge_cv(
    X,
    y,
    full_data=None,
    tol=8,
    nfold=7,
    cv=False,
    fix_testing=False,
    percentile=95,
):
    # fix_tsesting can be True (42), False, and a seed
    if fix_testing is True:
        fix_testing_state = 42
    else:
        fix_testing_state = None

    # scoring = lambda y, yhat: -torch.nn.functional.mse_loss(yhat, y)

    alphas = torch.from_numpy(
        np.logspace(-tol, 1 / 2 * np.log10(X.shape[1]) + tol, 100)
    )

    if full_data is not None:
        X_train = full_data["X_train"]
        y_train = full_data["Y_train"]
        X_test = full_data["X_test"]
        y_test = full_data["Y_test"]
    else:
        # split train and test set
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.05, random_state=fix_testing_state
        )


    X_train = torch.from_numpy(X_train).to(dtype=torch.float32).to(device)
    y_train = torch.from_numpy(y_train).to(dtype=torch.float32).to(device)
    X_test = torch.from_numpy(X_test).to(dtype=torch.float32).to(device)

    # model selection
    if cv:
        kfold = KFold(n_splits=nfold)
    else:
        tr_index, _ = next(
            ShuffleSplit(test_size=0.15).split(
                X_train, y_train
            )  # split training and testing
        )
        # set predefined train and validation split
        test_fold = np.zeros(X_train.shape[0])
        test_fold[tr_index] = -1
        kfold = PredefinedSplit(test_fold)
        assert kfold.get_n_splits() == 1

    clf = RidgeCVEstimator(alphas, kfold, scoring, scale_X=False)

    print("Fitting ridge models...")

    clf.fit(X_train, y_train)

    weights, bias = clf.get_model_weights_and_bias()

    # clf_custom = additional_models_evaluation(X_train, y_train, X_test, y_test, kfold, alphas=alphas.numpy().tolist())

    print("Making predictions using ridge models...")
    # yhat = clf.predict(X_test).cpu().numpy()
    yhat = clf.predict(X_test)
    # yhat_custom = clf_custom.predict(X_test)

    if isinstance(yhat, torch.Tensor):
        yhat = yhat.cpu().numpy()
    try:
        print(f"MSE: {np.linalg.norm(y_test - yhat, 2, axis=1).mean():.3f}")
        print(f"MAE: {np.linalg.norm(y_test - yhat, 1, axis=1).mean():.3f}")
        rsqs = r2_score(y_test, yhat)
        corr = np.mean([pearsonr(y_test[:, i], yhat[:, i])[0] for i in range(y_test.shape[1])])
        # rsqs = r2_modified(y_test, yhat)
        # rsqs_custom = r2_modified(y_test, yhat_custom)
        if rsqs is not None:
            rsqs_perc = np.percentile(rsqs, percentile)
            rsqs_mean = np.mean(rsqs)
            rsqs_mean_no_neg = np.mean(rsqs[rsqs >= 0])
        else:
            rsqs_perc = np.nan
            rsqs_mean = np.nan
        print(f"R2 score at {percentile} percentile: {rsqs_perc:.3f}")
        print(f"R2 MAX score: {np.max(rsqs):.3f}")
        print(f"Correlation: {corr}")
        print(f"Mean R2 score: {rsqs_mean:.3f}")
        print(f"Mean R2 score without negatives: {rsqs_mean_no_neg:.3f}")
    except ValueError:  # debugging for NaNs in subj 5
        print("Ytest: NaNs? Finite?")
        print(np.any(np.isnan(y_test)))
        print(np.all(np.isfinite(y_test)))
        print("Yhat: NaNs? Finite?")
        print(np.any(np.isnan(yhat)))
        print(np.all(np.isfinite(yhat)))
        return None

    corrs = [pearsonr(y_test[:, i], yhat[:, i]) for i in range(y_test.shape[1])]

    return (
        corrs,
        rsqs,
        clf.mean_cv_scores.cpu().numpy(),
        clf.best_l_scores.cpu().numpy(),
        clf.best_l_idxs.cpu().numpy(),
        [yhat, y_test],
        weights.cpu().numpy(),
        bias.cpu().numpy(),
        clf,
    )


def pls(X, y, full_data=None, tol=8, nfold=7, cv=False, fix_testing=False, percentile=95,):
    # fix_tsesting can be True (42), False, and a seed
    if fix_testing is True:
        fix_testing_state = 42
    else:
        fix_testing_state = None

    # scoring = lambda y, yhat: -torch.nn.functional.mse_loss(yhat, y)

    # alphas = torch.from_numpy(
    #     np.logspace(-tol, 1 / 2 * np.log10(X.shape[1]) + tol, 100)
    # )

    if full_data is not None:
        X_train = full_data["X_train"]
        y_train = full_data["Y_train"]
        X_test = full_data["X_test"]
        y_test = full_data["Y_test"]

    if y_test.shape[1] != y_train.shape[1]:
        print("ERROR: Different number of features in train and test set")
        return None

    y_scaler = MinMaxScaler()
    # y_scaler = StandardScaler()
    average_voxels = False
    predict_each_voxel_separately = False
    if average_voxels == True:
        y_train = y_train.mean(axis=1).reshape(-1, 1)
        y_test = y_test.mean(axis=1).reshape(-1, 1)

    if predict_each_voxel_separately == True:
        y_train = y_scaler.fit_transform(y_train)
        y_test = y_scaler.transform(y_test)
        for i in range(y_train.shape[1]):
            y_train_voxel = y_train[:, i].reshape(-1, 1)
            y_test_voxel = y_test[:, i].reshape(-1, 1)
            model, cv_score, n_components = train_pls_model(X_train, y_train_voxel)
            print(f"Train R2 score: {cv_score} for {n_components} components")
            # estimate on test set
            yhat_voxel = model.predict(X_test)
            if i == 0:
                yhat = yhat_voxel
            else:
                yhat = np.hstack((yhat, yhat_voxel))
    else:
        y_train = y_scaler.fit_transform(y_train)
        y_test = y_scaler.transform(y_test)
        # model, cv_score, n_components = train_pls_model(X_train, y_train)
        model, cv_score, n_components = train_pls_model(X_train, y_train)
        print(f"Train R2 score: {cv_score} for {n_components} components")
        # estimate on test set
        yhat = model.predict(X_test)
        # yhat = y_scaler.inverse_transform(yhat)

    if isinstance(yhat, torch.Tensor):
        yhat = yhat.cpu().numpy()
    try:
        print(f"MSE: {np.linalg.norm(y_test - yhat, 2, axis=1).mean()}")
        print(f"MAE: {np.linalg.norm(y_test - yhat, 1, axis=1).mean()}")
        rsqs = r2_score(y_test, yhat)
        corr = np.mean([pearsonr(y_test[:, i], yhat[:, i])[0] for i in range(y_test.shape[1])])
        # rsqs = r2_modified(y_test, yhat)
        # rsqs_custom = r2_modified(y_test, yhat_custom)
        if rsqs is not None:
            rsqs_perc = np.percentile(rsqs, percentile)
            rsqs_mean = np.mean(rsqs)
            rsqs_mean_no_neg = np.mean(rsqs[rsqs >= 0])
        else:
            rsqs_perc = np.nan
            rsqs_mean = np.nan
        print(f"R2 score at {percentile} percentile: {rsqs_perc}")
        print(f"R2 MAX score: {np.max(rsqs)}")
        print(f"Correlation: {corr}")
        print(f"Mean R2 score: {rsqs_mean}")
        print(f"Mean R2 score without negatives: {rsqs_mean_no_neg}")
    except ValueError:  # debugging for NaNs in subj 5
        print("Ytest: NaNs? Finite?")
        print(np.any(np.isnan(y_test)))
        print(np.all(np.isfinite(y_test)))
        print("Yhat: NaNs? Finite?")
        print(np.any(np.isnan(yhat)))
        print(np.all(np.isfinite(yhat)))

    corrs = [pearsonr(y_test[:, i], yhat[:, i])[0] for i in range(y_test.shape[1])]

    return (
        corrs,
        rsqs,
        cv_score,
        n_components,
        [yhat, y_test],
        model.named_steps['pls'].coef_,
        model.named_steps['pls'].intercept_,
        model,
        model,
    )


def fit_encoding_model(args,
    X,
    y,
    full_data=None,
    model_name=None,
    brain_roi_name=None,
    subj=1,
    fix_testing=False,
    cv=False,
    saving=True,
    saving_dir=None,
):

    model_name += f"_{brain_roi_name}" if brain_roi_name is not None else "_whole_brain"

    if cv:
        print("Running cross validation")

    outpath = "%s/%s/subj%s" % (saving_dir, args.run_name, subj)
    if not os.path.isdir(outpath):
        os.makedirs(outpath)

    assert (
        y.shape[0] == X.shape[0]
    )  # test that shape of features spaces and the brain are the same

    if args.encoding_model == 'ridge':
        assert (
                y.shape[0] == X.shape[0]
        )  # test that shape of features spaces and the brain are the same

        if args.encoding_model == 'ridge':
            # Split large brain regions into chunks of 100 voxels
            # if y.shape[1] > 100: # and args.chunked_ridge:
            #     cv_outputs = chunked_ridge(X, y, full_data=full_data, cv=cv, fix_testing=fix_testing)
            # else:
            #     # Original code for small brain regions
            cv_outputs = ridge_cv(
                X,
                y,
                full_data=full_data,
                cv=True,
                fix_testing=fix_testing,
            )
    elif args.encoding_model == 'pls':
        cv_outputs = pls(
            X,
            y,
            full_data=full_data,
            cv=True,
            fix_testing=fix_testing,
        )

    if saving and cv_outputs is not None:
        pickle.dump(cv_outputs[0], open(outpath + "/corr_%s.p" % model_name, "wb"))

        if len(cv_outputs) > 0:
            pickle.dump(cv_outputs[1], open(outpath + "/rsq_%s.p" % model_name, "wb"))
            pickle.dump(
                cv_outputs[2],
                open(outpath + "/cv_score_%s.p" % model_name, "wb"),
            )
            # pickle.dump(
            #     cv_outputs[3],
            #     open(outpath + "/l_score_%s.p" % model_name, "wb"),
            # )
            pickle.dump(
                cv_outputs[4],
                open(outpath + "/pred_gt_results_%s.p" % model_name, "wb"),
            )

            # if fix_testing:
            #     pickle.dump(
            #         cv_outputs[5],
            #         open(outpath + "/pred_%s.p" % model_name, "wb"),
            #     )
            #
            # np.save("%s/weights_%s.npy" % (outpath, model_name), cv_outputs[6])
            # np.save("%s/bias_%s.npy" % (outpath, model_name), cv_outputs[7])
            # pickle.dump(
            #     cv_outputs[8], open("%s/clf_%s.pkl" % (outpath, model_name), "wb")
            # )

    return cv_outputs


def bootstrap_sampling(weights, bias, X_mean, X_test, y_test, repeat, seed):
    np.random.seed(seed)
    rsq_dist = list()
    label_idx = np.arange(X_test.shape[0])
    yhat = (X_test - X_mean) @ weights + bias
    for _ in tqdm(range(repeat)):
        sampled_idx = np.random.choice(label_idx, replace=True, size=len(label_idx))
        y_test_sampled = y_test[sampled_idx, :]
        rsqs = r2_modified(y_test_sampled, yhat.cpu().numpy())
        rsq_dist.append(rsqs)

    return rsq_dist


def chunked_ridge(X, y, full_data=None, cv=True, fix_testing=False):
    print(f"Large brain region detected with {y.shape[1]} voxels. Processing in chunks.")
    chunk_size = 500
    n_chunks = int(np.ceil(y.shape[1] / chunk_size))
    corrs_all = []
    rsqs_all = []
    mean_cv_scores_all = []
    best_l_scores_all = []
    best_l_idxs_all = []
    yhat_all = None
    ytest_all = None
    weights_all = []
    bias_all = []

    for chunk_idx in range(n_chunks):
        start_idx = chunk_idx * chunk_size
        end_idx = min((chunk_idx + 1) * chunk_size, y.shape[1])
        print(f"Processing chunk {chunk_idx + 1}/{n_chunks}, voxels {start_idx} to {end_idx - 1}")

        # Create chunk of data
        y_chunk = y[:, start_idx:end_idx]

        # If using full_data, create chunk version
        chunk_full_data = None
        if full_data is not None:
            chunk_full_data = {
                "X_train": full_data["X_train"],
                "Y_train": full_data["Y_train"][:, start_idx:end_idx],
                "X_test": full_data["X_test"],
                "Y_test": full_data["Y_test"][:, start_idx:end_idx]
            }

        # Run ridge regression on this chunk
        cv_outputs_chunk = ridge_cv(
            X,
            y_chunk,
            full_data=chunk_full_data,
            cv=True,
            fix_testing=fix_testing,
        )

        if cv_outputs_chunk is None:
            continue

        # Append results
        corrs_all.extend(cv_outputs_chunk[0])
        rsqs_all.extend(cv_outputs_chunk[1])
        mean_cv_scores_all.append(cv_outputs_chunk[2])
        best_l_scores_all.append(cv_outputs_chunk[3])
        best_l_idxs_all.append(cv_outputs_chunk[4])

        # Handle predictions
        if yhat_all is None:
            yhat_all = cv_outputs_chunk[5][0]
            ytest_all = cv_outputs_chunk[5][1]
        else:
            yhat_all = np.hstack((yhat_all, cv_outputs_chunk[5][0]))
            ytest_all = np.hstack((ytest_all, cv_outputs_chunk[5][1]))

        weights_all.append(cv_outputs_chunk[6])
        bias_all.append(cv_outputs_chunk[7])

    # Combine results
    if len(corrs_all) > 0:
        # Combine all outputs into the expected format
        mean_cv_scores = np.concatenate(mean_cv_scores_all) if mean_cv_scores_all else np.array([])
        best_l_scores = np.concatenate(best_l_scores_all) if best_l_scores_all else np.array([])
        best_l_idxs = np.concatenate(best_l_idxs_all) if best_l_idxs_all else np.array([])
        weights = np.hstack(weights_all) if weights_all else np.array([])
        bias = np.concatenate(bias_all) if bias_all else np.array([])

        # Last classifier is arbitrary since we've combined results
        cv_outputs = (
            corrs_all,
            np.array(rsqs_all),
            mean_cv_scores,
            best_l_scores,
            best_l_idxs,
            [yhat_all, ytest_all],
            weights,
            bias,
            cv_outputs_chunk[8]  # Use the last classifier as representative
        )
    else:
        cv_outputs = None

    return cv_outputs

def bootstrap_test(
    X,
    y,
    model_name,
    repeat=2000,
    subj=1,
    saving_dir=None,
):
    print("Running bootstrap test of {} for {} times".format(model_name, repeat))

    # save rsq
    outpath = "%s/bootstrap/subj%s/" % (saving_dir, subj)
    if not os.path.isdir(outpath):
        os.makedirs(outpath)

    try:
        weights = np.load(
            "%s/encoding_results/subj%d/weights_%s_whole_brain.npy"
            % (saving_dir, subj, model_name)
        )
        bias = np.load(
            "%s/encoding_results/subj%d/bias_%s_whole_brain.npy"
            % (saving_dir, subj, model_name)
        )

    except FileNotFoundError:
        print("Running encoding models for bootstrap test")
        cv_outputs = fit_encoding_model(
            X,
            y,
            model_name=model_name,
            subj=subj,
            cv=False,
            saving=True,
            fix_testing=42,
            saving_dir=saving_dir,
        )
        weights, bias = cv_outputs[6], cv_outputs[7]
        print(weights.shape)

    X_train, X_test, _, y_test = train_test_split(X, y, test_size=0.15, random_state=42)
    X_train = torch.from_numpy(X_train).to(dtype=torch.float32).to(device)
    X_test = torch.from_numpy(X_test).to(dtype=torch.float32).to(device)
    weights = torch.from_numpy(weights).to(dtype=torch.float32).to(device)
    bias = torch.from_numpy(bias).to(dtype=torch.float32).to(device)

    X_mean = X_train.mean(dim=0, keepdim=True)

    rsq_dists = bootstrap_sampling(
        weights, bias, X_mean, X_test, y_test, repeat=repeat, seed=41
    )
    np.save("%s/rsq_dist_%s_whole_brain.npy" % (outpath, model_name), rsq_dists)
