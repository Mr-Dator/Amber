import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression


def groupedRegressionImputation(
    imputedDf: pd.DataFrame, originalDf: pd.DataFrame, start: int, end: int, nPcs: int = 8
) -> pd.DataFrame:
    naIndex = list(range(start, end + 1))
    outsideFrame = list(set(range(len(originalDf))) - set(naIndex))
    missingProp = originalDf.iloc[outsideFrame].isna().mean()

    colsMoreThan50 = missingProp[missingProp > 0.5].index.tolist()
    cols50OrLess = missingProp[missingProp <= 0.5].index.tolist()

    regressorDf = imputedDf[cols50OrLess]
    missingDf = imputedDf[colsMoreThan50]

    pca = PCA(n_components=nPcs)
    pcs = pca.fit_transform(regressorDf)

    predictions: dict[str, np.ndarray] = {}

    for target in missingDf.columns:
        y = missingDf[target].values
        nonNaIndex = np.where(~np.isnan(y))[0]
        validTrainIndex = nonNaIndex[nonNaIndex < min(naIndex)] if len(naIndex) > 0 else nonNaIndex

        if len(validTrainIndex) == 0:
            print(f"No valid training data for {target}")
            continue

        yTrain = y[validTrainIndex]
        xTrain = pcs[validTrainIndex, :]

        model = LinearRegression()
        model.fit(xTrain, yTrain)

        xPred = pcs[naIndex, :]
        predPca = model.predict(xPred)

        reconstructed = xPred @ pca.components_

        originalRegressorScaled = (regressorDf.iloc[naIndex] - pca.mean_) / np.sqrt(pca.explained_variance_)
        idiosyncratic = originalRegressorScaled.values - reconstructed
        predFinal = predPca + np.nanmean(idiosyncratic, axis=1)

        predictions[target] = predFinal

    for target, predValues in predictions.items():
        missingDf.loc[naIndex, target] = predValues

    imputedDf.update(missingDf)
    return imputedDf
