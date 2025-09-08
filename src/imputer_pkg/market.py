import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist


def imputeMissingMarkets(processedData: pd.DataFrame, marketList: list, marketCoords: pd.DataFrame, k: int = 3) -> pd.DataFrame:
    """
    Impute missing commodity-market columns using K-nearest weighted average based on geographic proximity.

    Parameters:
    - marketList: list of market names to ensure each commodity has a column.
    - marketCoords: DataFrame with columns ['market', 'latitude', 'longitude'].
    - k: number of nearest markets to use for weighted average.
    """
    df = processedData.copy()
    allColumns = df.columns
    commodities = list(set(col.split("_")[0] for col in allColumns))
    existingPairs = set(allColumns)

    coords = marketCoords.set_index("market")
    distanceMatrix = pd.DataFrame(
        cdist(coords.values, coords.values),
        index=coords.index,
        columns=coords.index,
    )

    for commodity in commodities:
        for market in marketList:
            colName = f"{commodity}_{market}"
            if colName in existingPairs:
                continue

            availableCols = [c for c in allColumns if c.startswith(f"{commodity}_")]
            availableMarkets = [c.split("_")[1] for c in availableCols if c.split("_")[1] in coords.index]

            if market not in coords.index or len(availableMarkets) == 0:
                print(f"Skipping {colName}: market not in coordinates or no available data.")
                continue

            distances = distanceMatrix.loc[market, availableMarkets]
            closest = distances.nsmallest(min(k, len(distances)))

            weights = 1 / (closest + 1e-6)
            weights = weights / weights.sum()

            weightedSeries = sum(df[f"{commodity}_{m}"] * w for m, w in weights.items())
            df[colName] = weightedSeries

    return df
