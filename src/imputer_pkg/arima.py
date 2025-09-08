import numpy as np
import pandas as pd
from itertools import groupby
from pmdarima import auto_arima
from joblib import Parallel, delayed


def _runLengthEncode(boolSeries: pd.Series) -> tuple[list[int], list[bool]]:
    lengths = []
    values = []
    count = 1
    for i in range(1, len(boolSeries)):
        if boolSeries.iloc[i] == boolSeries.iloc[i - 1]:
            count += 1
        else:
            lengths.append(count)
            values.append(boolSeries.iloc[i - 1])
            count = 1
    lengths.append(count)
    values.append(boolSeries.iloc[-1])
    return lengths, values


def bidirectionalArima(tsData: pd.Series) -> pd.Series:
    """
    Impute missing values in a time series using bidirectional ARIMA forecasts.
    Works with any type of index (DatetimeIndex, RangeIndex, etc.).
    """

    # If too few data points, return all-NaN series
    if tsData.dropna().shape[0] < 6:
        print("Too few valid values, skipping imputation.")
        return pd.Series(np.nan, index=tsData.index)

    isMissing = tsData.isna()

    # Run-length encoding of missing/non-missing blocks
    rle = [(val, sum(1 for _ in group)) for val, group in groupby(isMissing)]
    starts = np.cumsum([0] + [length for _, length in rle[:-1]])
    naBlocks = [i for i, (val, _) in enumerate(rle) if val]

    imputed = tsData.copy()

    for block in naBlocks:
        blockStart = int(starts[block])
        blockLength = int(rle[block][1])
        blockEnd = blockStart + blockLength

        fcForward = [np.nan] * blockLength
        fcBackward = [np.nan] * blockLength

        # Forward ARIMA (before the missing block)
        if blockStart > 5 and imputed.iloc[:blockStart].dropna().shape[0] > 14:
            trainForward = imputed.iloc[:blockStart].dropna()
            try:
                modelForward = auto_arima(
                    trainForward,
                    seasonal=False,
                    stepwise=True,
                    suppress_warnings=True
                )
                fcForward = modelForward.predict(n_periods=blockLength)
            except Exception as e:
                print(f"Forward ARIMA failed: {e}")

        # Backward ARIMA (after the missing block, reversed)
        if blockEnd < len(imputed) - 5 and imputed.iloc[blockEnd:].dropna().shape[0] > 14:
            trainBackward = imputed.iloc[blockEnd:].dropna()[::-1]
            try:
                modelBackward = auto_arima(
                    trainBackward,
                    seasonal=False,
                    stepwise=True,
                    suppress_warnings=True
                )
                fcBackward = modelBackward.predict(n_periods=blockLength)[::-1]
            except Exception as e:
                print(f"Backward ARIMA failed: {e}")

        # Combine forward & backward forecasts
        combined = []
        idxBlock = imputed.index[blockStart:blockEnd]

        fcForward = np.array(fcForward, dtype=float)
        fcBackward = np.array(fcBackward, dtype=float)

        # Compute interpolation weights
        if blockLength == 1:
            alpha = np.array([0.5])
        else:
            alpha = np.linspace(0, 1, blockLength)

        # Start with NaNs
        combined = np.full(blockLength, np.nan)

        # Both forward & backward forecasts available
        maskFB = ~np.isnan(fcForward) & ~np.isnan(fcBackward)
        combined[maskFB] = (1 - alpha[maskFB]) * fcForward[maskFB] + alpha[maskFB] * fcBackward[maskFB]

        # Only forward available
        maskF = ~np.isnan(fcForward) & np.isnan(fcBackward)
        combined[maskF] = fcForward[maskF]

        # Only backward available
        maskB = np.isnan(fcForward) & ~np.isnan(fcBackward)
        combined[maskB] = fcBackward[maskB]

        # Report missing ones if any
        maskMissing = np.isnan(combined)
        if maskMissing.any():
            print(f"Could not impute indices {list(idxBlock[maskMissing])}")

        # Assign with alignment
        imputed.iloc[blockStart:blockEnd] = pd.Series(combined, index=idxBlock)

        # Assign with correct index alignment
        imputed.iloc[blockStart:blockEnd] = pd.Series(
            combined,
            index=imputed.index[blockStart:blockEnd]
        )

    return imputed


def biArimaAcross(df: pd.DataFrame, n_jobs=-1) -> pd.DataFrame:
    def process_col(col):
        if pd.api.types.is_numeric_dtype(df[col]):
            return bidirectionalArima(df[col])
        return df[col]

    results = Parallel(n_jobs=n_jobs)(
        delayed(process_col)(col) for col in df.columns
    )
    return pd.DataFrame(dict(zip(df.columns, results)), index=df.index)
