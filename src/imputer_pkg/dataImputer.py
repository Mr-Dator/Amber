import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import average

from .transformations import applyTransformation, inverseTransform
from .correlation import computeCorrelationMatrix as _computeCorrelationMatrixFn
from .plotting import (
    plotCorrelationHeatmap as _plotCorrelationHeatmapFn,
    plotImputedComparison as _plotImputedComparisonFn,
    plotFacetedImputationComparison as _plotFacetedImputationComparisonFn,
    visMiss as _visMissFn,
)
from .arima import bidirectionalArima as _bidirectionalArimaFn, biArimaAcross as _biArimaAcrossFn
from .vecm import imputeVecm as _imputeVecmFn, imputeVecmCorrelated as _imputeVecmCorrelatedFn
from .regression import groupedRegressionImputation as _groupedRegressionImputationFn
from .market import imputeMissingMarkets as _imputeMissingMarketsFn


class DataImputer:
    def __init__(self, data: pd.DataFrame | None = None, transformation: str | None = None, alpha: float = 0.5):
        """
            Initialize the DataImputer.

            Parameters
            ----------
            data : pd.DataFrame, optional
                The raw input dataset with potential missing values.
            transformation : str, optional
                Transformation to apply to the data. Supported values are:
                - "log"
                - "exp"
                - "power"
            alpha : float, default=0.5
                Exponent used if transformation="power". Must be > 0.

            Notes
            -----
            The data is stored in both raw and transformed forms.
            A correlation matrix is computed from the raw data at initialization.
        """
        self.rawData = data
        self.transformation = transformation
        self.alpha = alpha if alpha > 0 else 0.5
        self.processedData: pd.DataFrame | None = None
        self.correlationMatrix: pd.DataFrame | None = None

        if data is not None:
            self.processedData = applyTransformation(data, transformation=self.transformation, alpha=self.alpha)

        self.correlationMatrix = self.computeCorrelationMatrix(self.rawData)

    # Transformations
    def getTransformedData(self) -> pd.DataFrame:
        """
            Inverse-transform the processed data back to its original scale.

            Returns
            -------
            pd.DataFrame
                DataFrame after reversing the specified transformation.
        """
        return inverseTransform(self.processedData, transformation=self.transformation, alpha=self.alpha)

    # Correlation
    def computeCorrelationMatrix(self, dfTs: pd.DataFrame) -> pd.DataFrame:
        """
        Compute and store the correlation matrix of the provided time series.

        Parameters
        ----------
        dfTs : pd.DataFrame
            DataFrame of time series data.

        Returns
        -------
        pd.DataFrame
            The computed correlation matrix.
        """
        self.correlationMatrix = _computeCorrelationMatrixFn(dfTs)
        return self.correlationMatrix

    # Plotting
    def plotCorrelationHeatmap(self) -> None:
        """
        Plot a heatmap of the correlation matrix.

        Notes
        -----
        Requires that a correlation matrix has been computed beforehand.
        """
        if self.correlationMatrix is None:
            print("Correlation matrix not computed yet.")
            return
        _plotCorrelationHeatmapFn(self.correlationMatrix)

    def plotImputedComparison(self, originalDf: pd.DataFrame, imputedDf: pd.DataFrame, n: int = 6) -> None:
        """
        Plot a comparison of original vs imputed series for a subset of variables.

        Parameters
        ----------
        originalDf : pd.DataFrame
            Original dataset with missing values.
        imputedDf : pd.DataFrame
            Dataset after imputation.
        n : int, default=6
            Number of series to display.
        """
        _plotImputedComparisonFn(originalDf, imputedDf, n=n)

    def plotFacetedImputationComparison(self, originalDf: pd.DataFrame, imputedDf: pd.DataFrame, n: int = 6) -> None:
        """
        Plot faceted comparisons of original vs imputed series.

        Parameters
        ----------
        originalDf : pd.DataFrame
            Original dataset with missing values.
        imputedDf : pd.DataFrame
            Dataset after imputation.
        n : int, default=6
            Number of series to display in facets.
        """
        _plotFacetedImputationComparisonFn(originalDf, imputedDf, n=n)

    def visMiss(self, df: pd.DataFrame, sortMiss: bool = True) -> None:
        """
        Visualize missing values in the dataset.

        Parameters
        ----------
        df : pd.DataFrame
            Dataset with missing values.
        sortMiss : bool, default=True
            If True, variables are sorted by number of missing values.
        """
        _visMissFn(df, sortMiss=sortMiss)

    # Imputation methods
    def averageFill(self, df: pd.DataFrame | None = None) -> None:
        """
        Impute missing values by averaging forward fill and backward fill.

        Parameters
        ----------
        df : pd.DataFrame, optional
            Input dataset. If None, uses self.processedData.

        Notes
        -----
        - If both forward and backward values exist, their average is taken.
        - If only one direction has values, that value is used.
        - Guarantees no NaNs remain if the column has at least one non-missing entry.
        """
        target_df = df if df is not None else self.processedData
        if target_df is None:
            raise ValueError("No data available for average fill.")

        ffill = target_df.ffill()
        bfill = target_df.bfill()

        # Take average where both exist, otherwise pick whichever is not NaN
        result = (ffill + bfill) / 2
        result = result.where(ffill.notna() & bfill.notna(), ffill.combine_first(bfill))

        self.processedData = result

    def linearInterpolate(self, df: pd.DataFrame | None = None, method: str = "linear") -> pd.DataFrame:
        """
        Impute missing values using interpolation.

        Parameters
        ----------
        df : pd.DataFrame, optional
            Input dataset. If None, uses self.processedData.
        method : str, default="linear"
            Interpolation method (see pandas.DataFrame.interpolate).

        Returns
        -------
        pd.DataFrame
            DataFrame with interpolated values.
        """
        target_df = df if df is not None else self.processedData
        if target_df is None:
            raise ValueError("No data available for interpolation.")
        return target_df.interpolate(method=method)

    def bidirectionalArima(self, tsData: pd.Series) -> pd.Series:
        """
        Apply bidirectional ARIMA imputation on a univariate time series.

        Parameters
        ----------
        tsData : pd.Series
            Input time series with missing values.

        Returns
        -------
        pd.Series
            Series with imputed values using bidirectional ARIMA.
        """
        return _bidirectionalArimaFn(tsData)

    def biArimaAcross(self) -> None:
        """
        Apply bidirectional ARIMA imputation across all series in the dataset.

        Notes
        -----
        Updates self.processedData with imputed values.
        """
        self.processedData = _biArimaAcrossFn(self.processedData)

    def imputeVecm(self) -> None:
        """
        Impute missing values using a Vector Error Correction Model (VECM).

        Notes
        -----
        Uses both processedData and rawData to estimate cointegration and dynamics.
        Updates self.processedData with imputed values.
        """
        self.processedData = _imputeVecmFn(self.processedData, self.rawData)

    def imputeVecmCorrelated(self, n_neighbors: int = 9,
                         corrMatrix: pd.DataFrame = None) -> None:
        """
        Impute missing values using VECM with correlation-based neighbors.

        Parameters
        ----------
        n_neighbors : int, default=9
            Number of correlated series to use for imputation.
        corrMatrix : pd.DataFrame, optional
            Precomputed correlation matrix. If None, computed from data.

        Notes
        -----
        Updates self.processedData with imputed values.
        """
        dfOg = applyTransformation(self.rawData, transformation=self.transformation, alpha=self.alpha)
        self.averageFill()
        self.processedData = _imputeVecmCorrelatedFn(self.processedData, dfOg, n_neighbors, corrMatrix)

    def groupedRegressionImputation(self, imputedDf: pd.DataFrame, originalDf: pd.DataFrame, start: int, end: int,
                                    nPcs: int = 8) -> pd.DataFrame:
        """
        Perform grouped regression-based imputation using principal components.

        Parameters
        ----------
        imputedDf : pd.DataFrame
            DataFrame after initial imputation.
        originalDf : pd.DataFrame
            Original dataset with missing values.
        start : int
            Start index for training window.
        end : int
            End index for training window.
        nPcs : int, default=8
            Number of principal components to use.

        Returns
        -------
        pd.DataFrame
            DataFrame with refined imputation from regression.
        """
        return _groupedRegressionImputationFn(imputedDf, originalDf, start, end, nPcs=nPcs)

    def imputeMissingMarkets(self, marketList: list, marketCoords: pd.DataFrame, k: int = 3) -> None:
        """
        Impute missing values across markets using spatial nearest neighbors.

        Parameters
        ----------
        marketList : list
            List of markets to impute.
        marketCoords : pd.DataFrame
            Coordinates of markets used for distance computation.
        k : int, default=3
            Number of nearest neighbors to use for imputation.

        Notes
        -----
        Updates self.processedData with imputed values.
        """
        if self.processedData is None:
            print("processedData is None; nothing to impute.")
            return
        self.processedData = _imputeMissingMarketsFn(self.processedData, marketList, marketCoords, k=k)


