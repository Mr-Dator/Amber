import pandas as pd
import numpy as np
from imputer_pkg import DataImputer
from imputer_pkg.performanceMetrics import evaluateImputation  # adjust path if needed



# Load your data
df = pd.read_csv("Df Prices original.csv", index_col=0, parse_dates=True)

imputer = DataImputer(data=df, transformation="log")

imputer.plotCorrelationHeatmap()
imputer.visMiss(df)