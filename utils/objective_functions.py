import numpy as np
from torch import Tensor
from scipy.stats import pearsonr


def nse(y_pred: Tensor, y_act: Tensor) -> float:
    """
    Nash-Sutcliffe efficiency
    """
    y_pred_np = y_pred.detach().cpu().numpy()
    y_act_np = y_act.detach().cpu().numpy()
    mask = np.isfinite(y_pred_np) & np.isfinite(y_act_np)
    y_pred_np = y_pred_np[mask]
    y_act_np = y_act_np[mask]
    numerator = np.sum((y_pred_np - y_act_np) ** 2)
    denominator = np.sum((y_act_np - np.mean(y_act_np)) ** 2)
    return 1 - numerator / denominator


def kge(y_pred: Tensor, y_act: Tensor) -> float:
    """
    Nash-Sutcliffe efficiency
    """
    try:
        y_pred_np = y_pred.detach().cpu().numpy()
        y_act_np = y_act.detach().cpu().numpy()
        mask = np.isfinite(y_pred_np) & np.isfinite(y_act_np)
        y_pred_np = y_pred_np[mask]
        y_act_np = y_act_np[mask]
        alpha: float = float(y_pred.std() / y_act.std())
        beta: float = float(y_pred.mean() / y_act.mean())
        r: float = float(pearsonr(y_pred_np, y_act_np).statistic)
        return 1 - ((1 - r) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2) ** 0.5

    except Exception as e:
        # print(e)
        return np.nan
