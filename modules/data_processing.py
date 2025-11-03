import pandas as pd
import numpy as np

from imblearn.under_sampling import RandomUnderSampler

import os
import zipfile


def load_data(file_path):
    """
    Load data from a txt file, unzipping if necessary.

    Parameters:
    file_path (str): Path to the txt file of JSON records.

    Returns:
    pd.DataFrame: DataFrame containing the loaded data.
    """
    # check if file exists
    if not os.path.exists(file_path):
        # unzip the compressed file
        with zipfile.ZipFile(file_path.replace('.txt','.zip'), 'r') as zip_ref:
            zip_ref.extractall(os.path.dirname(file_path))
    
    # load the data into a DataFrame
    data = pd.read_json(file_path, orient='records', typ='frame', lines=True)

    return data

def get_dupe_transactions(transactions):
    """
    Identify multi-swipe transactions in the dataframe.

    Parameters:
    df (pd.DataFrame): DataFrame containing transaction data with columns
        'transactionAmount', 'merchantName', 'accountNumber',
        'transactionDateTime', and 'transactionType'.

    Returns:
    pd.DataFrame: DataFrame containing identified duplicate transactions.
    """
    # get duplicates, excluding the original purchase
    merge_col = ['transactionAmount', 'merchantName', 'accountNumber']
    dupe_transactions = transactions.loc[
        (
            transactions.duplicated(subset=merge_col) &
            # exclude address verifications and known reverals
            ~transactions.transactionType.isin(['ADDRESS_VERIFICATION', 'REVERSAL'])
        ),
        merge_col + ['transactionDateTime', 'transactionType']
    ].rename(columns={'transactionDateTime': 'datetimeDupe'})

    # if transactionDateTime is not datetime, convert it
    if not pd.api.types.is_datetime64_any_dtype(dupe_transactions.datetimeDupe):
        dupe_transactions['datetimeDupe'] = pd.to_datetime(dupe_transactions.datetimeDupe)

    # get the original purchases
    original_purchase = transactions.drop_duplicates(
        subset=merge_col)[merge_col + ['transactionDateTime']].rename(columns={'transactionDateTime': 'datetimeOriginal'})

    if not pd.api.types.is_datetime64_any_dtype(original_purchase.datetimeOriginal):
        original_purchase['datetimeOriginal'] = pd.to_datetime(original_purchase.datetimeOriginal)

    # merge with time of original purchase
    dupe_transactions = dupe_transactions.merge(
        original_purchase, how='left', on=merge_col)

    dupe_transactions['timedelta'] = dupe_transactions.datetimeDupe - dupe_transactions.datetimeOriginal

    # avoid recurring transactions
    dupe_transactions = dupe_transactions[dupe_transactions.timedelta.dt.days < 1]

    return dupe_transactions

def multiswipe_cutoff(dupe_transactions):
    """
    Calculate the cutoff time for multi-swipe transactions using the IQR method.

    Parameters:
    dupe_transactions (pd.DataFrame): DataFrame containing duplicate transactions
        with a 'timedelta' column.

    Returns:
    pd.Timedelta: Cutoff time for multi-swipe transactions.
    """

    iqr = dupe_transactions.timedelta.quantile(0.75) - dupe_transactions.timedelta.quantile(0.25)
    cutoff = dupe_transactions.timedelta.quantile(0.75) + 1.5*iqr
    return cutoff

def column_transformations(df, inplace=False):
    """
    Apply common transformations to the DataFrame columns.

    Parameters:
    df (pd.DataFrame): Transaction data to transform.

    Returns:
    pd.DataFrame: Transformed data.
    """
    if not inplace:
        df = df.copy()

    for col in ('transactionDateTime','accountOpenDate','dateOfLastAddressChange'):
        if not pd.api.types.is_datetime64_any_dtype(df[col]):
            df[col] = pd.to_datetime(df[col])
    
    # cannot use log transform because of 0s
    df['log_transactionAmount'] = np.log1p(df['transactionAmount'])
    df['cbrt_availableMoney'] = np.cbrt(df['availableMoney'])

    df['merchantName_clean'] = (
        df.merchantName.str.replace('[^a-zA-Z0-9 ]', '', regex=True)
        .str.lower()
        .str.strip()
    )
    
    return df

def undersample_the_majority(x, y, p_keep, random_state, majority_label=0, minority_label=1):
    """
    Parameters
    ----------
    x : array-like
        Features
    y : array-like
        Target labels
    random_state : int
        Random seed for reproducibility
    p_keep : float
        Proportion of majority samples to keep
    majority_label : int
        Label for the majority class
    minority_label : int
        Label for the minority class

    Returns
    -------
    Resampled versions of x and y
    """
    if (p_keep <= 0) or (p_keep > 1):
        raise ValueError("p_keep must be in the range (0, 1]")
    
    n_majority = round(sum(y == majority_label)*p_keep)
    n_minority = sum(y == minority_label)
    sampler = RandomUnderSampler(
        sampling_strategy={majority_label: n_majority, minority_label: n_minority},
        random_state=random_state)
    return sampler.fit_resample(x, y)