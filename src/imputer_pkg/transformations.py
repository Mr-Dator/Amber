import numpy as np
import pandas as pd


def applyTransformation(df: pd.DataFrame, transformation: str | None, alpha: float) -> pd.DataFrame:
    dfTransformed = df.copy()
    numericCols = dfTransformed.select_dtypes(include=[np.number]).columns

    if transformation == "log":
        dfTransformed[numericCols] = np.log(dfTransformed[numericCols])
    elif transformation == "exp":
        dfTransformed[numericCols] = np.exp(dfTransformed[numericCols])
    elif transformation == "power":
        dfTransformed[numericCols] = np.power(dfTransformed[numericCols], alpha)

    return dfTransformed


def inverseTransform(df: pd.DataFrame, transformation: str | None, alpha: float) -> pd.DataFrame:
    dfInverse = df.copy()
    numericCols = dfInverse.select_dtypes(include=[np.number]).columns

    if transformation == "log":
        dfInverse[numericCols] = np.exp(dfInverse[numericCols])
    elif transformation == "exp":
        dfInverse[numericCols] = np.log(dfInverse[numericCols])
    elif transformation == "power":
        dfInverse[numericCols] = np.power(dfInverse[numericCols], 1 / alpha)

    return dfInverse
