import pandas as pd


def computeCorrelationMatrix(dfTs: pd.DataFrame) -> pd.DataFrame:
    zeroVarCols = dfTs.columns[dfTs.std(skipna=True) == 0]
    print("Number of zero variance columns to remove:", len(zeroVarCols))

    if len(zeroVarCols) > 0:
        dfTsClean = dfTs.drop(columns=zeroVarCols)
    else:
        dfTsClean = dfTs

    print("Number of variables after removing zero variance:", dfTsClean.shape[1])

    corMatrixClean = dfTsClean.corr(method="pearson", min_periods=1)
    print("Initial correlation matrix computed.")

    naCount = corMatrixClean.isna().sum().sum()
    print("Number of NA values in corMatrixClean to replace:", naCount)

    corMatrixClean = corMatrixClean.fillna(0)
    print("Final size of correlation matrix:", corMatrixClean.shape)

    return corMatrixClean
