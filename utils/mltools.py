"""
This module contains useful methods for training and evaluating
machine learning models, primarily XGBoost
"""

from typing import Final, TypedDict
from pandas import DataFrame, Series
from sklearn.model_selection import (  # type: ignore
    GridSearchCV,
    KFold,
    # cross_validate,
    train_test_split,
)  # type: ignore
from rich.traceback import install
import numpy as np
import xgboost as xgb
from scipy.stats import linregress, pearsonr
from shap import TreeExplainer, Explanation  # type: ignore
import optuna
from optuna import Study, Trial
import warnings

install()
warnings.filterwarnings("ignore")


# ==== Types ==== #
class ShapResults(TypedDict):
    explainer: TreeExplainer
    x_df: DataFrame
    shap_values: Explanation


class XgboostHyperParams(TypedDict):
    learning_rate: float
    max_depth: int
    colsample_bytree: float
    num_trees: int


class XGBoostWorkflowResult(TypedDict):
    explainer: TreeExplainer
    shap_values: Explanation
    x_sample: DataFrame
    best_params: XgboostHyperParams
    best_r2: float
    best_model: xgb.XGBRegressor
    r2_train: float
    r2_test: float
    rmse_train: float
    rmse_test: float


class XgbOptunaResult(TypedDict):
    best_model: xgb.XGBRegressor
    x_train: DataFrame
    y_train: Series
    x_test: DataFrame
    y_test: Series
    best_params: dict
    study: Study
    r2_train: float
    r2_test: float
    rmse_train: float
    rmse_test: float
    y_pred_train: Series
    y_pred_test: Series


class SubsetShapResult(TypedDict):
    base_model: XgbOptunaResult
    sub_model: XgbOptunaResult
    sub_shap_values: ShapResults


class XgbParamRanges(TypedDict):
    eta: tuple[float, float]
    gamma: tuple[float, float]
    n_estimators: tuple[int, int]
    max_depth: tuple[int, int]
    min_child_weight: tuple[int, int]
    subsample: tuple[float, float]
    colsample_bytree: tuple[float, float]
    lambda_val: tuple[float, float]
    alpha_val: tuple[float, float]


# ================ #

# ==== Constants ==== #
DEFAULT_RANDOM_SEED: Final[int] = 0
DEFAULT_NUM_TRIALS: Final[int] = 100
# =================== #


def train_xgb_regressor(
    x: DataFrame,
    y: Series,
    params: XgbParamRanges,
    test_prop: float = 0.2,
    num_trials: int = DEFAULT_NUM_TRIALS,
    random_seed: int = DEFAULT_RANDOM_SEED,
    n_jobs: int = 10,
    n_folds: int = 5,
    print_values: bool = False,
    gap_factor: float = 1.0,
    gap_power: float = 1.0,
    early_stopping_rounds: int = 10,
    verbose: bool = True,
) -> XgbOptunaResult:
    """Use Optuna to find and train the optimal XGBoost Regressor"""

    print(f"Starting training with y description: {y.describe()}")

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=test_prop, shuffle=True, random_state=random_seed
    )

    def objective(trial: Trial) -> float:
        """
        Objective function for the Optuna hyperparameter tuning process.
        """
        n_estimators: int = trial.suggest_int("n_estimators", *params["n_estimators"])
        max_depth: int = trial.suggest_int("max_depth", *params["max_depth"])
        subsample: float = trial.suggest_float("subsample", *params["subsample"])
        colsample_bytree: float = trial.suggest_float(
            "colsample_bytree", *params["colsample_bytree"]
        )
        lambda_val: float = trial.suggest_float("lambda", *params["lambda_val"])
        alpha_val: float = trial.suggest_float("alpha", *params["alpha_val"])
        min_child_weight: float = trial.suggest_float(
            "min_child_weight", *params["min_child_weight"]
        )

        cv = KFold(n_splits=n_folds, shuffle=True, random_state=random_seed)
        mean_train_scores = np.zeros(n_folds, dtype=float)
        mean_val_scores = np.zeros(n_folds, dtype=float)

        for i, (train_idx, val_idx) in enumerate(cv.split(x_train)):
            x_train_fold, x_val_fold = x_train.iloc[train_idx], x_train.iloc[val_idx]
            y_train_fold, y_val_fold = y_train.iloc[train_idx], y_train.iloc[val_idx]
            model = xgb.XGBRegressor(
                n_estimators=n_estimators,
                max_depth=max_depth,
                subsample=subsample,
                colsample_bytree=colsample_bytree,
                reg_lambda=lambda_val,
                reg_alpha=alpha_val,
                min_child_weight=min_child_weight,
                random_state=random_seed,
                tree_method="hist",
                objective="reg:squarederror",
                n_jobs=1,
            )
            model.fit(
                x_train_fold,
                y_train_fold,
                eval_set=[(x_val_fold, y_val_fold)],
                verbose=False,
            )

            y_train_pred = model.predict(x_train_fold)
            y_val_pred = model.predict(x_val_fold)

            train_res = pearsonr(y_train_pred, y_train_fold)
            val_res = pearsonr(y_val_pred, y_val_fold)

            mean_train_scores[i] = train_res.statistic**2
            mean_val_scores[i] = val_res.statistic**2

        scores = {"train_score": mean_train_scores, "test_score": mean_val_scores}

        mean_train_score = scores["train_score"].mean()
        mean_test_score = scores["test_score"].mean()

        trial.set_user_attr("mean_train_score", mean_train_score)
        trial.set_user_attr("mean_val_score", mean_test_score)
        gap = mean_train_score - mean_test_score

        if verbose:
            print(
                f"\nTrain: {round(mean_train_score, 2)}, Test: {round(mean_test_score, 2)}, Gap: {round(gap, 2)}"
            )

        return mean_test_score - gap_factor * max(0, gap) ** gap_power

    sampler = optuna.samplers.TPESampler(seed=random_seed)
    study: Study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(
        objective, n_trials=num_trials, show_progress_bar=verbose, n_jobs=n_jobs
    )

    best_params = study.best_params

    best_model = xgb.XGBRegressor(
        random_state=random_seed,
        **best_params,
        tree_method="hist",
        objective="reg:squarederror",
        n_jobs=1,
    )

    best_model.fit(x_train, y_train)

    # r2_train: float = best_model.score(x_train, y_train)  # type: ignore
    y_pred_train: Series = Series(best_model.predict(x_train), index=x_train.index)
    y_pred_test: Series = Series(best_model.predict(x_test), index=x_test.index)
    r2_train: float = pearsonr(y_pred_train, y_train.to_numpy()).statistic ** 2  # type: ignore
    r2_test: float = pearsonr(y_pred_test, y_test.to_numpy()).statistic ** 2  # type: ignore

    rmse_train: float = np.sqrt(
        np.nanmean((y_train - best_model.predict(x_train)) ** 2)
    )
    rmse_test: float = np.sqrt(np.nanmean((y_test - best_model.predict(x_test)) ** 2))

    return {
        "best_model": best_model,
        "x_train": x_train,
        "y_train": y_train,
        "x_test": x_test,
        "y_test": y_test,
        "best_params": best_params,
        "study": study,
        "r2_train": r2_train,
        "r2_test": r2_test,
        "rmse_train": rmse_train,
        "rmse_test": rmse_test,
        "y_pred_train": y_pred_train,
        "y_pred_test": y_pred_test,
    }


def tune_xgboost_hyperparameters(
    x: DataFrame,
    y: Series,
    learning_rates: list[float],
    max_depths: list[int],
    colsample_bytrees: list[float],
    num_trees: list[int],
    random_seed: int = DEFAULT_RANDOM_SEED,
    n_folds: int = 5,
    n_jobs: int = 10,
) -> tuple[XgboostHyperParams, float]:
    """Performs hyperparameter tuning for an XGBoost Regressor model using GridSearchCV.

    This function systematically works through multiple combinations of hyperparameter
    values, using cross-validation to determine which combination of parameters
    results in the best performance on the data. It is optimized to run on a GPU
    if available (`tree_method="hist", device="cuda"`).

    Args:
        x (DataFrame): The input features for the model.
        y (Series): The target variable.
        learning_rates (list[float]): List of learning rates to try.
        max_depths (list[int]): List of maximum tree depths to try.
        colsample_bytrees (list[float]): List of subsample ratios of columns
            when constructing each tree.
        num_trees (list[int]): List of the number of boosting rounds (estimators)
            to try.
        random_seed (int, optional): Seed for reproducibility of the model and
            the cross-validation splits. Defaults to `DEFAULT_RANDOM_SEED`.
        n_folds (int, optional): The number of folds to use for K-Fold
            cross-validation. Defaults to 5.
        n_jobs (int, optional): The number of jobs to run in parallel for
            GridSearchCV. -1 means using all available processors. Defaults to -1.

    Returns:
        tuple[XgboostHyperParams, float]: A tuple containing:
            - best_params (XgboostHyperParams): A dictionary of the best
              hyperparameters found.
            - best_score (float): The mean cross-validated R-squared score of
              the best estimator.
    """
    model = xgb.XGBRegressor(
        random_state=random_seed,
        objective="reg:squarederror",
        tree_method="hist",
    )

    grid_search = GridSearchCV(
        estimator=model,
        param_grid={
            "learning_rate": learning_rates,
            "max_depth": max_depths,
            "colsample_bytree": colsample_bytrees,
            "n_estimators": num_trees,
        },
        scoring="r2",
        cv=KFold(n_splits=n_folds, random_state=random_seed, shuffle=True),
        n_jobs=n_jobs,
        verbose=4,
    )

    grid_search.fit(x, y)

    best_params: XgboostHyperParams = grid_search.best_params_  # type: ignore
    best_score: float = grid_search.best_score_

    return best_params, best_score


def create_shap_explainer(
    model: xgb.XGBRegressor,
    x_train: DataFrame,
    x_test: DataFrame,
    num_sample: int,
    random_state: int = DEFAULT_RANDOM_SEED,
) -> ShapResults:
    """
    Creates a SHAP TreeExplainer for a given XGBoost model.

    This function initializes a `shap.TreeExplainer` using a background dataset,
    which is a representative sample of the provided data `x`. This background
    dataset is used to estimate the expected model output, which serves as the
    baseline for explanations.

    Note: This function does not compute the SHAP values for a specific dataset.
    Instead, it returns the configured explainer object and the background data
    sample. The explainer can then be used to compute SHAP values for any
    dataset (e.g., a training or test set).

    Args:
        model (xgb.XGBRegressor): The trained XGBoost model to be explained.
        x (DataFrame): The full dataset (typically the training set) from which
            to draw a representative sample for the background data.
        num_sample (int): The number of samples to draw from `x` to form the
            background dataset. A larger sample provides a more accurate
            representation but increases computation time.
        random_state (int, optional): Seed for the random number generator used
            for sampling, ensuring reproducibility. Defaults to
            `DEFAULT_RANDOM_SEED`.

    Returns:
        tuple[TreeExplainer, DataFrame]: A tuple containing:
            - explainer (shap.TreeExplainer): The initialized SHAP explainer object.
            - x_sample (DataFrame): The sampled background dataset that was
              passed to the explainer.

    Example:
        >>> model = xgb.XGBRegressor().fit(X_train, y_train)
        >>> explainer, x_sample = calculate_shap_values(model, X_train, 100)
        >>> shap_values = explainer(X_test) # Calculate values for a test set
    """
    explainer: TreeExplainer = TreeExplainer(model, x_train)
    if num_sample > 0:
        x_sample: DataFrame = x_test.sample(num_sample, random_state=random_state)
    else:
        x_sample = x_test
    shap_values: Explanation = explainer(x_sample)

    return {"explainer": explainer, "x_df": x_sample, "shap_values": shap_values}


def run_xgboost_workflow(
    x: DataFrame,
    y: Series,
    learning_rates: list[float],
    max_depths: list[int],
    colsample_bytrees: list[float],
    num_trees: list[int],
    random_seed: int = DEFAULT_RANDOM_SEED,
    n_folds: int = 5,
    n_jobs: int = 12,
    test_size: float = 0.2,
    num_sample: int = 10_000,
) -> XGBoostWorkflowResult:
    """Executes a complete machine learning workflow for an XGBoost model.

    This high-level function orchestrates the following steps:
    1. Splits the data into training and testing sets.
    2. Performs hyperparameter tuning using `find_best_params` on the training data
       to find the optimal model configuration.
    3. Trains a final XGBoost model on the full training set using the best
       hyperparameters found.
    4. Initializes a SHAP `TreeExplainer` for the trained model to enable
       model interpretability analysis.

    Args:
        x (DataFrame): The input features for the model.
        y (Series): The target variable.
        learning_rates (list[float]): List of learning rates to try.
        max_depths (list[int]): List of maximum tree depths to try.
        colsample_bytrees (list[float]): List of subsample ratios of columns
            when constructing each tree.
        num_trees (list[int]): List of the number of boosting rounds (estimators)
            to try.
        random_seed (int, optional): Seed for reproducibility of the train/test
            split, model training, and cross-validation. Defaults to
            `DEFAULT_RANDOM_SEED`.
        n_folds (int, optional): The number of folds for K-Fold cross-validation
            during hyperparameter tuning. Defaults to 5.
        n_jobs (int, optional): The number of jobs to run in parallel for
            hyperparameter tuning. -1 means using all available processors.
            Defaults to -1.
        test_size (float, optional): The proportion of the dataset to include in
            the test split. Defaults to 0.2.
        num_sample (int, optional): The number of samples to use for the SHAP
            background dataset. Defaults to 10_000.

    Returns:
        XGBoostWorkflowResult: A dictionary-like object containing the results of
            the workflow:
            - explainer (shap.TreeExplainer): The initialized SHAP explainer.
            - x_sample (DataFrame): The background data sample used by the
              explainer.
            - best_params (XgboostHyperParams): A dictionary of the best
              hyperparameters found.
            - best_r2 (float): The mean cross-validated R-squared score of the
              best model from the tuning step.
            - best_model (xgb.XGBRegressor): The final model trained on the
              full training set with the best parameters.
    """

    y_mask: Series = y.notna()
    x = x[y_mask]
    y = y[y_mask]

    print(f"Starting XGBoost workflow for {y.name} with {len(y)} observations")

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=test_size, random_state=random_seed, shuffle=True
    )

    print("Starting hyperparameter tuning")
    best_params, best_r2 = tune_xgboost_hyperparameters(
        x_train,
        y_train,
        learning_rates,
        max_depths,
        colsample_bytrees,
        num_trees,
        random_seed=random_seed,
        n_folds=n_folds,
        n_jobs=n_jobs,
    )

    best_model = xgb.XGBRegressor(
        random_state=random_seed,
        n_jobs=n_jobs,
        objective="reg:squarederror",
        tree_method="hist",
        **best_params,
    )

    best_model.fit(x_train, y_train)

    y_pred_test = best_model.predict(x_test)
    y_pred_train = best_model.predict(x_train)

    r2_train = linregress(y_train, y_pred_train).rvalue ** 2
    r2_test = linregress(y_test, y_pred_test).rvalue ** 2
    rmse_train = np.sqrt(np.nanmean((y_train - y_pred_train) ** 2))
    rmse_test = np.sqrt(np.nanmean((y_test - y_pred_test) ** 2))

    print("Starting SHAP calculation")
    res: ShapResults = create_shap_explainer(
        best_model,
        x_train,
        x_test,
        num_sample,
        random_state=random_seed,
    )
    tree = res["explainer"]
    x_sample = res["x_df"]
    shap_values: Explanation = res["shap_values"]

    return {
        "explainer": tree,
        "x_sample": x_sample,
        "shap_values": shap_values,
        "best_params": best_params,
        "best_r2": best_r2,
        "best_model": best_model,
        "r2_train": r2_train,
        "r2_test": r2_test,
        "rmse_train": rmse_train,
        "rmse_test": rmse_test,
    }


def select_xgb_subset(
    x: DataFrame,
    y: Series,
    params: XgbParamRanges,
    num_subset: int = 15,
    test_prop: float = 0.2,
    num_trials: int = DEFAULT_NUM_TRIALS,
    random_seed: int = DEFAULT_RANDOM_SEED,
    n_jobs: int = 10,
    n_folds: int = 5,
    print_values: bool = False,
    num_sample: int = -1,
    gap_factor: float = 1.0,
    gap_power: float = 1.0,
    verbose: bool = True,
) -> SubsetShapResult:
    """
    Run hyperparameter tuning to find the `num_subset` most important features,
    and then re-train a model with this number of features
    """
    base_model: XgbOptunaResult = train_xgb_regressor(
        x,
        y,
        params,
        test_prop=test_prop,
        num_trials=num_trials,
        random_seed=random_seed,
        n_jobs=n_jobs,
        n_folds=n_folds,
        print_values=print_values,
        gap_factor=gap_factor,
        gap_power=gap_power,
        verbose=verbose,
    )

    feature_importances: Series = Series(
        base_model["best_model"].feature_importances_, index=x.columns
    )

    top_features: list[str] = feature_importances.nlargest(num_subset).index.tolist()

    x_sub: DataFrame = x[top_features]

    sub_model: XgbOptunaResult = train_xgb_regressor(
        x_sub,
        y,
        params,
        test_prop=test_prop,
        num_trials=num_trials,
        random_seed=random_seed,
        n_jobs=n_jobs,
        n_folds=n_folds,
        print_values=print_values,
        gap_factor=gap_factor,
        gap_power=gap_power,
    )

    # Calculate the shape values on the the best model
    shap_values: ShapResults = create_shap_explainer(
        sub_model["best_model"],
        sub_model["x_train"],
        sub_model["x_test"],
        num_sample=num_sample,
        random_state=random_seed,
    )

    return {
        "base_model": base_model,
        "sub_model": sub_model,
        "sub_shap_values": shap_values,
    }
