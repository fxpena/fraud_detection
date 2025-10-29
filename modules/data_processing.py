import pandas as pd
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
