import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from scipy.signal import periodogram, detrend

from constants import *

class Dataset:
    def __init__(self, data: pd.DataFrame):
        if data.empty:
            raise ValueError("Dataset is empty.")

        if len(data) < MIN_DATA_AMOUNT:
            raise ValueError(
                f"Dataset must have at least {str(MIN_DATA_AMOUNT)} observations."
            )

        if len(data.columns) < MIN_VAR_AMOUNT:
            raise ValueError(
                f"Dataset must contain a time column and at least {str(MIN_VAR_AMOUNT)} variables."
            )

        self._data = data.copy()
        self._time_column = self._data.columns[0]
        self._metadata: dict[str, int] = {}
        self._periods: dict[str, int] = {}
        self._update_metadata()

    @property
    def time(self) -> pd.Series:
        return self._data[self._time_column]

    @property
    def variables(self) -> pd.DataFrame:
        return self._data.drop(columns=[self._time_column])

    @property
    def metadata(self) -> dict[str, int]:
        return self._metadata

    @property
    def periods(self) -> dict[str, int]:
        return self._periods
    
    # Periods
    def set_periods(self, min_cycles: float = 3.0, max_period_ratio: float = 0.4):
        if len(self._periods) != 0:
            raise ValueError("Period list is already filled.")
    
        # Sampling frequency
        time_diff = self.time.diff().dropna()
        sampling_interval = time_diff.median().total_seconds() # type: ignore
        fs = 1.0 / sampling_interval
    
        for col_name, col_data in self.variables.items():
            x = np.asarray(col_data, dtype=float)
            n = len(x)

            # Detrend
            x = detrend(x, type="linear")
    
            # Calculate power spectrum
            frequencies, power = periodogram(x, fs=fs, window="hann")

            # Skip DC
            power = np.argmax(power[1:])
            frequencies = frequencies[1:]
    
            # Stronger peaks
            order = np.argsort(power)[::-1]

            period = None
            for idx in order:
                freq = frequencies[idx]
                if freq < 1e-12:
                    continue

                cand = fs / freq
                n_cycles = n / cand

                if n_cycles >= min_cycles and cand <= max_period_ratio * n:
                    period = cand
                    break

            # Fallback
            if period is None:
                period = max(10, int(0.15 * n))

            self._periods[str(col_name)] = round(period)

    def normalize(self) -> pd.DataFrame:
        scaler = StandardScaler()

        normalized = scaler.fit_transform(
            self.variables
        )

        return pd.DataFrame(
            normalized,
            columns=self.variables.columns,
            index=self.variables.index
        )

    def _update_metadata(self):
        time = pd.to_datetime(
            self._data[self._time_column],
            errors="coerce"
        )

        self._metadata.update({
            "rows": len(self._data),
            "columns": len(self._data.columns),
            "missing_values": int(self._data.isna().sum().sum()),
            "duplicated_values": int(self._data.duplicated().sum()),
            "duplicated_dates": int(time.duplicated().sum()),
            "invalid_dates": int(time.isna().sum())
        })

    def has_positive_values(self, var: str) -> bool:
        return bool((self.variables[var] > 0).all())

    def etl(self, duplicate_dates="mean", missing_values="interpolate"):
        # Convert time column
        self._data[self._time_column] = pd.to_datetime(
            self._data[self._time_column],
            errors="coerce"
        )

        # Remove invalid dates
        invalid = self._data[self._time_column].isna()

        self._data = self._data.loc[~invalid].copy()

        if self._data.empty:
            raise ValueError("No valid dates found.")

        # Sort chronologically
        self._data = self._data.sort_values(
            self._time_column
        ).reset_index(drop=True)

        # Handle duplicated dates
        duplicated = self._data[self._time_column].duplicated(
            keep=False
        )

        if duplicated.any():
            if duplicate_dates == "mean":
                numeric = self.variables.select_dtypes(
                    include="number"
                ).columns

                aggregation = {
                    col: "mean" if col in numeric else "first"
                    for col in self.variables.columns
                }

                self._data = (
                    self._data
                    .groupby(self._time_column, as_index=False)
                    .agg(aggregation)
                )

            elif duplicate_dates in ("first", "last"):
                self._data = self._data.drop_duplicates(
                    subset=[self._time_column],
                    keep=duplicate_dates
                )

            else:
                raise ValueError(
                    "Invalid duplicate_dates strategy"
                )
        # Replace infinite values
        numeric = self.variables.select_dtypes(
            include="number"
        ).columns

        self._data[numeric] = self._data[numeric].replace(
            [np.inf, -np.inf],
            np.nan
        )

        if missing_values == "interpolate":
            indexed = self._data.set_index(self._time_column)

            indexed[numeric] = indexed[numeric].interpolate(
                method="time",
                limit_area = "inside"
            )

            self._data = indexed.reset_index()

        elif missing_values == "ffill":
            self._data[numeric] = self.variables[numeric].ffill()

        elif missing_values == "drop":
            self._data = self._data.dropna().reset_index(drop=True)

        elif missing_values != "none":
            raise ValueError(
                "Invalid missing_values strategy."
            )

        # Final validation
        numeric_columns = self.variables.select_dtypes(
            include="number"
        ).columns

        if len(numeric_columns) < 2:
            raise ValueError(
                "At least two numeric variables are required."
            )

        if len(self._data) < 2:
            raise ValueError(
                "Insufficient observations after ETL."
            )

        # Update metadata
        self._update_metadata()

        return self