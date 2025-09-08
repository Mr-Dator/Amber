import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


def plotCorrelationHeatmap(correlationMatrix: pd.DataFrame) -> None:
    sns.clustermap(
        correlationMatrix,
        method="complete",
        cmap=sns.color_palette("coolwarm", as_cmap=True),
        xticklabels=False,
        yticklabels=False,
    )
    plt.title("Correlation Heatmap with Clustering")
    plt.show()


def plotImputedComparison(originalDf: pd.DataFrame, imputedDf: pd.DataFrame, n: int = 6) -> None:
    numericCols = [col for col in originalDf.columns if pd.api.types.is_numeric_dtype(originalDf[col])]
    selectedCols = numericCols[:n]

    plotData = pd.DataFrame()
    for colName in selectedCols:
        tmpDf = pd.DataFrame(
            {
                "Time": originalDf.index,
                "Original": originalDf[colName],
                "Imputed": imputedDf[colName],
                "Variable": colName,
            }
        )
        plotData = pd.concat([plotData, tmpDf], axis=0)

    plotDataMelted = plotData.melt(
        id_vars=["Time", "Variable"], value_vars=["Original", "Imputed"], var_name="Type", value_name="Value"
    )

    g = sns.FacetGrid(plotDataMelted, col="Variable", col_wrap=3, height=3.5, sharey=False)
    g.map_dataframe(sns.lineplot, x="Time", y="Value", hue="Type")
    g.add_legend()
    g.set_titles("{col_name}")
    g.set_axis_labels("Time", "Value")
    plt.subplots_adjust(top=0.9)
    g.fig.suptitle("Original vs Imputed Time Series Comparison")
    plt.show()


def plotFacetedImputationComparison(originalDf: pd.DataFrame, imputedDf: pd.DataFrame, n: int = 6) -> None:
    numericCols = [col for col in originalDf.columns if pd.api.types.is_numeric_dtype(originalDf[col])]
    selectedCols = numericCols[:n]

    plotData = pd.DataFrame()
    for colName in selectedCols:
        tmpDf = pd.DataFrame(
            {
                "Time": originalDf.index,
                "Original": originalDf[colName],
                "Imputed": imputedDf[colName],
                "Series": colName,
            }
        )
        plotData = pd.concat([plotData, tmpDf], axis=0)

    plotDataLong = plotData.melt(
        id_vars=["Time", "Series"], value_vars=["Original", "Imputed"], var_name="Type", value_name="Value"
    )

    g = sns.FacetGrid(plotDataLong, col="Series", col_wrap=3, height=3.5, sharey=False)
    g.map_dataframe(sns.lineplot, x="Time", y="Value", hue="Type")
    g.add_legend()
    g.set_titles("{col_name}")
    g.set_axis_labels("Time", "Value")
    plt.subplots_adjust(top=0.9)
    g.fig.suptitle("Original vs Imputed Time Series")
    plt.show()


def visMiss(df: pd.DataFrame, sortMiss: bool = True) -> None:
    missDf = df.isnull()

    if sortMiss:
        missCounts = missDf.sum().sort_values(ascending=False)
        missDf = missDf[missCounts.index]

    plt.figure(figsize=(12, 6))
    sns.heatmap(missDf.T, cmap=["#ffffff", "#000000"], cbar=False, linewidths=0.5, linecolor="gray")
    plt.xlabel("Observations")
    plt.ylabel("Variables")
    plt.title("Missing Data Visualization")
    plt.tight_layout()
    plt.show()
