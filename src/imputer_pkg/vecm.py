import numpy as np
import pandas as pd
from numpy.linalg import LinAlgError
from sklearn.decomposition import PCA
from statsmodels.tsa.vector_ar.vecm import VECM, select_coint_rank
from .arima import biArimaAcross


def imputeVecm(dfTs: pd.DataFrame, dfOg: pd.DataFrame) -> pd.DataFrame:
    pcaModel = PCA(n_components=8)
    pcs = pcaModel.fit_transform(dfTs)

    rankResult = select_coint_rank(pcs, det_order=2, k_ar_diff=2, method="trace", signif=0.05)
    r = rankResult.rank

    vecmModel = VECM(pcs, k_ar_diff=2, coint_rank=r, deterministic="ct")
    vecmModelFit = vecmModel.fit()  # fit to set up shapes; predictions come from sub-windows

    approx = pcaModel.inverse_transform(pcs)
    offset = dfTs.values - approx
    imputedDf = dfOg.copy()

    for colName in dfOg.columns:
        tsData = dfOg[colName]
        isMissing = tsData.isna()

        if isMissing.sum() == 0:
            continue

        # RLE over boolean mask
        rleLengths = []
        rleValues = []
        count = 1
        for i in range(1, len(isMissing)):
            if isMissing.iloc[i] == isMissing.iloc[i - 1]:
                count += 1
            else:
                rleLengths.append(count)
                rleValues.append(isMissing.iloc[i - 1])
                count = 1
        rleLengths.append(count)
        rleValues.append(isMissing.iloc[-1])

        starts = np.cumsum([0] + rleLengths[:-1])
        naBlocks = [i for i, val in enumerate(rleValues) if val]

        for block in naBlocks:
            blockStart = int(starts[block])
            blockLength = int(rleLengths[block])
            blockEnd = blockStart + blockLength

            pcsMasked = pcs.copy()
            pcsMasked[blockStart:blockEnd, :] = np.nan

            fcFwd = np.full((blockLength, 8), np.nan)
            fcBwd = np.full((blockLength, 8), np.nan)

            if blockStart > 40:
                pcsForward = pcsMasked[:blockStart, :]
                pcsForward = pcsForward[~np.isnan(pcsForward).any(axis=1)]
                if pcsForward.shape[0] > 30:
                    try:
                        if abs(np.linalg.det(np.cov(pcsForward.T))) >= 1e-3:
                            vecmFwd = VECM(pcsForward, k_ar_diff=2, coint_rank=r, deterministic="ct").fit()
                            fcFwd = vecmFwd.predict(steps=blockLength)
                    except LinAlgError:
                        pass

            if blockEnd < pcs.shape[0] - 40:
                pcsBackward = pcsMasked[blockEnd:, :]
                pcsBackward = pcsBackward[~np.isnan(pcsBackward).any(axis=1)]
                if pcsBackward.shape[0] > 30:
                    pcsBackwardRev = pcsBackward[::-1]
                    try:
                        if abs(np.linalg.det(np.cov(pcsBackwardRev.T))) >= 1e-3:
                            vecmBwd = VECM(pcsBackwardRev, k_ar_diff=2, coint_rank=r, deterministic="ct").fit()
                            fcBwd = vecmBwd.predict(steps=blockLength)[::-1]
                    except LinAlgError:
                        pass

            pcsCopy = pcs.copy()
            for i in range(blockLength):
                alpha = (i + 1) / (blockLength + 1)
                if not np.isnan(fcFwd[i, 0]) and not np.isnan(fcBwd[i, 0]):
                    pcsCopy[blockStart + i, :] = (1 - alpha) * fcFwd[i, :] + alpha * fcBwd[i, :]
                elif not np.isnan(fcFwd[i, 0]):
                    pcsCopy[blockStart + i, :] = fcFwd[i, :]
                elif not np.isnan(fcBwd[i, 0]):
                    pcsCopy[blockStart + i, :] = fcBwd[i, :]

            reconstructed = pcaModel.inverse_transform(pcsCopy)
            colIdx = dfOg.columns.get_loc(colName)
            imputedDf.iloc[blockStart:blockEnd, colIdx] = (
                reconstructed[blockStart:blockEnd, colIdx] + offset[blockStart:blockEnd, colIdx]
            )

    return imputedDf

def imputeVecmCorrelated(dfTs: pd.DataFrame, dfOg : pd.DataFrame,
                         n_neighbors: int = 9,
                         corrMatrix: pd.DataFrame = None) -> pd.DataFrame:
    """
    Impute missing values using VECM with correlated neighbors.

    Parameters
    ----------
    dfTs : pd.DataFrame
        Time series with rough imputation.
    dfOg : pd.DataFrame
        Original dataframe to retrieve gaps.
    n_neighbors : int, default=9
        Number of most correlated neighbors to include with each target series.
    corrMatrix : pd.DataFrame, optional
        Precomputed correlation matrix. If None, computed from dfTs.

    Returns
    -------
    imputedDf : pd.DataFrame
        DataFrame with missing values imputed.
    """
    dfTs = biArimaAcross(dfTs)
    imputedDf = dfOg.copy()

    # Compute correlation matrix if not provided
    if corrMatrix is None:
        corrMatrix = dfTs.corr().abs()

    # Cache top neighbors for each series
    neighbors = {}
    for col in dfTs.columns:
        top_corr = corrMatrix[col].drop(col).nlargest(n_neighbors).index.tolist()
        neighbors[col] = top_corr

    # Loop over each series
    for colName in dfTs.columns:
        tsData = imputedDf[colName]
        isMissing = tsData.isna()
        if isMissing.sum() == 0:
            continue

        # Build submatrix with target + its neighbors
        subCols = [colName] + neighbors[colName]
        subDf = dfTs[subCols] #Subset of columns with their rough imputation

        # RLE for missing blocks
        rleLengths, rleValues = [], []
        count = 1
        for i in range(1, len(isMissing)):
            if isMissing.iloc[i] == isMissing.iloc[i - 1]:
                count += 1
            else:
                rleLengths.append(count)
                rleValues.append(isMissing.iloc[i - 1])
                count = 1
        rleLengths.append(count)
        rleValues.append(isMissing.iloc[-1])

        starts = np.cumsum([0] + rleLengths[:-1])
        naBlocks = [i for i, val in enumerate(rleValues) if val]

        # Impute block by block
        for block in naBlocks:
            blockStart = int(starts[block])
            blockLength = int(rleLengths[block])
            blockEnd = blockStart + blockLength

            subMasked = subDf.copy()
            subMasked.iloc[blockStart:blockEnd, 0] = np.nan  # mask target only

            fcFwd = np.full((blockLength, len(subCols)), np.nan)
            fcBwd = np.full((blockLength, len(subCols)), np.nan)

            # --- Forward ---
            if blockStart > 40:
                forwardData = subMasked.iloc[:blockStart].dropna()
                if forwardData.shape[0] > 30:
                    forwardData = forwardData.copy()
                    forwardData.index = pd.RangeIndex(len(forwardData))
                    try:
                        rankResult = select_coint_rank(forwardData, det_order=1,
                                                       k_ar_diff=2, method="trace", signif=0.05)
                        r = rankResult.rank
                        print(r)
                        if abs(np.linalg.det(np.cov(forwardData.T))) >= 1e-3:
                            vecmFwd = VECM(forwardData, k_ar_diff=2, coint_rank=r,
                                           deterministic="ct").fit()
                            fcFwd = vecmFwd.predict(steps=blockLength)
                    except LinAlgError:
                        pass

            # --- Backward ---
            if blockEnd < subDf.shape[0] - 40:
                backwardData = subMasked.iloc[blockEnd:].dropna()
                if backwardData.shape[0] > 30:
                    backwardRev = backwardData.iloc[::-1].copy()
                    backwardRev.index = pd.RangeIndex(len(backwardRev))
                    try:
                        rankResult = select_coint_rank(backwardRev, det_order=1,
                                                       k_ar_diff=2, method="trace", signif=0.05)
                        r = rankResult.rank
                        if abs(np.linalg.det(np.cov(backwardRev.T))) >= 1e-3:
                            vecmBwd = VECM(backwardRev, k_ar_diff=2, coint_rank=r,
                                           deterministic="ct").fit()
                            fcBwd = vecmBwd.predict(steps=blockLength)[::-1]
                    except LinAlgError:
                        pass

            # --- Combine ---
            for i in range(blockLength):
                alpha = (i + 1) / (blockLength + 1)
                if not np.isnan(fcFwd[i, 0]) and not np.isnan(fcBwd[i, 0]):
                    val = (1 - alpha) * fcFwd[i, 0] + alpha * fcBwd[i, 0]
                elif not np.isnan(fcFwd[i, 0]):
                    val = fcFwd[i, 0]
                elif not np.isnan(fcBwd[i, 0]):
                    val = fcBwd[i, 0]
                else:
                    # Fallback: use old rough imputation from dfTs
                    val = dfTs.iloc[blockStart + i, dfTs.columns.get_loc(colName)]
                imputedDf.iloc[blockStart + i, dfTs.columns.get_loc(colName)] = val

    return imputedDf
