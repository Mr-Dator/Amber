import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error
from .dataImputer import DataImputer  # adjust import path as needed


def evaluateImputation(
    df: pd.DataFrame,
    method: str,
    alpha: float = 0.15,
    bin_size: int = 5,
    random_state: int = 42,
    transformation: str | None = None,
    **imputer_kwargs
) -> pd.DataFrame:
    """
    Evaluate imputation performance by injecting artificial gaps.

    Parameters
    ----------
    df : pd.DataFrame
        Original time series (with natural gaps).
    method : str
        Imputation method name (must match a DataImputer method).
        Supported: "vecmCor", "arima", "fill", "linear".
    alpha : float, default=0.15
        Fraction of observed values to randomly mask for evaluation.
    bin_size : int, default=5
        Bin width for grouping series by % missing.
    random_state : int, default=42
        Random seed for reproducibility.
    transformation : str, optional
        Transformation to apply in DataImputer.
    imputer_kwargs : dict
        Extra arguments passed to the imputation method.

    Returns
    -------
    results : pd.DataFrame
        DataFrame with metrics per bin.
    """
    rng = np.random.default_rng(random_state)

    # % missing per column
    missing_perc = df.isna().mean() * 100
    bins = np.arange(0, 101, bin_size)
    labels = [f"[{bins[i]},{bins[i+1]})" for i in range(len(bins)-1)]
    bin_assign = pd.cut(missing_perc, bins=bins, labels=labels, include_lowest=True, right=False)

    results = []

    # --- Loop over bins ---
    for bin_label in labels:
        cols_in_bin = missing_perc[bin_assign == bin_label].index.tolist()
        if not cols_in_bin:
            continue

        dfSub = df[cols_in_bin].copy()
        dfMasked = dfSub.copy()

        artificial_mask = pd.DataFrame(False, index=df.index, columns=cols_in_bin)

        # Inject artificial gaps
        for col in cols_in_bin:
            observed_idx = dfSub[col].dropna().index
            n_mask = int(len(observed_idx) * alpha)
            if n_mask == 0:
                continue
            chosen_idx = rng.choice(observed_idx, size=n_mask, replace=False)
            dfMasked.loc[chosen_idx, col] = np.nan
            artificial_mask.loc[chosen_idx, col] = True

        # Create a fresh DataImputer for this masked dataset
        imputer = DataImputer(data=dfMasked, transformation=transformation)

        # Run the chosen imputation method (updates imputer.processedData in place)
        if method == "vecmCor":
            imputer.imputeVecmCorrelated()
        elif method == "arima":
            imputer.biArimaAcross()
        elif method == "fill":
            imputer.averageFill()
        elif method == "linear":
            imputer.linearInterpolate()
        else:
            raise ValueError(f"Unknown imputation method: {method}")

        # Grab the imputed result
        dfImputed = imputer.getTransformedData()

        # Collect metrics
        y_true, y_pred = [], []
        for col in cols_in_bin:
            mask_idx = artificial_mask.index[artificial_mask[col]]
            y_true.extend(dfSub.loc[mask_idx, col].values)
            y_pred.extend(dfImputed.loc[mask_idx, col].values)

        if y_true:
            y_true = np.array(y_true)
            y_pred = np.array(y_pred)

            mae = mean_absolute_error(y_true, y_pred)
            rmse = np.sqrt(mean_squared_error(y_true, y_pred))

            nonzero_mask = y_true != 0
            mape = (
                np.mean(np.abs((y_true[nonzero_mask] - y_pred[nonzero_mask]) / y_true[nonzero_mask])) * 100
                if nonzero_mask.sum() > 0 else np.nan
            )

            results.append({
                "bin": bin_label,
                "n_series": len(cols_in_bin),
                "n_masked": len(y_true),
                "MAE": mae,
                "RMSE": rmse,
                "MAPE": mape
            })

    return pd.DataFrame(results)
