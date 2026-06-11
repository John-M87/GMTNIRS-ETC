import numpy as np
import pandas as pd

#from gollum.sonora import SonoraSpectrum
#from gollum.phoenix import PHOENIXSpectrum, PHOENIXGrid
#import astropy.units as u
#import astropy.constants as const

THROUGHPUT_BANDS = ["J", "H", "K", "L1", "L2", "M"]

def load_throughput_data(file_path):
    """Load the throughput data from a csv file and return it as a pandas dataframe"""
    df = pd.read_csv(file_path)
    return df

def format_throughput_data(throughput_data_df: pd.DataFrame, bands: list[str]=THROUGHPUT_BANDS) -> pd.DataFrame:
    """
    Format the throughput data frame into a new dataframe
    """
    throughput_data_df_formatted = throughput_data_df.copy()#pd.DataFrame()
    for i, band in enumerate(bands):
        # for each band, check if the column band.1 exists. If it does then swap that column as the throughput for the band
        if f"{band}.1" in throughput_data_df.columns:
            #thrpt_per_band[band] = throughput_data_df[f"{band}.1"]
            throughput_data_df_formatted.rename(columns={f"{band}.1": band, band: f"{band}.bool"}, inplace=True)
        else:
            throughput_data_df_formatted[band] = throughput_data_df[band]
        # move the band columns to start at the 3rd column, after Object and Composition
        cols = throughput_data_df_formatted.columns.tolist()
        band_col = cols.pop(cols.index(band))
        cols.insert(2 + i, band_col)
        throughput_data_df_formatted = throughput_data_df_formatted[cols]
    # drop other columns, making sure to not introduce new bands that were not already in the table
    #thrpt_per_band = thrpt_per_band[bands]
    return throughput_data_df_formatted

def get_throughput_per_band(throughput_data_df_formatted: pd.DataFrame, bands: list[str]=THROUGHPUT_BANDS) -> pd.DataFrame:
    """
    Get the throughput per band by multiplying the throughput values for each component in the band together
    
    Returns:
        A dataframe with the bands as columns and the total throughput for each band as the values, with index 'total_band_throughput'
    """
    thrpt_per_band = pd.DataFrame(
        [{band: throughput_data_df_formatted[band].prod() for band in bands}],
        index=["total_band_throughput"]
    )
    return thrpt_per_band

if __name__ == "__main__":
    # Load the throughput data
    df = load_throughput_data("/Users/johnny/Documents/GitHub/UTREU/Gollum-streamlit/data/throughput_sheets/GMTNIRS/GMTNIRS_Throughput.csv")
    # Format the throughput data
    df_formatted = format_throughput_data(df)
    thrpt_per_band = get_throughput_per_band(df_formatted)
    print(thrpt_per_band)