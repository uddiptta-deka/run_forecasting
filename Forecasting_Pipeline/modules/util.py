# Util class
import pandas as pd

class Util():
    '''
    Class for util functions
    '''

    def __init__(self):
        pass

    def fill_missing_process_dates_with_flag(self, df: pd.DataFrame, ignore_date_closed=False) -> pd.DataFrame:
        """
        For each AccountKey:
        - Fills missing daily ProcessDate values from the first ProcessDate
            up to the account's DateClosed if present, otherwise up to the global max(ProcessDate).
        - Purges any original rows that occur after an account's DateClosed.
        - Handles mixed/invalid DateClosed dtypes (e.g. float, string, NaT).
        - Forward-fills attributes so new rows inherit the previous valid values,
            except ProcessDate which is updated to the new date.
        - Adds 'Forward_Filled' column: 0 for original rows, 1 for added rows.
        """
        # Empty / None guard
        if df is None or df.empty:
            # preserve schema where possible and add Forward_Filled
            cols = list(df.columns) if df is not None else []
            if "Forward_Filled" not in cols:
                cols = cols + ["Forward_Filled"]
            return pd.DataFrame(columns=cols)

        # Work on a copy
        d = df.copy()

        # --- Ensure date columns are datetime ---
        for c in ["ProcessDate", "DateOpened", "DateClosed"]:
            if c in d.columns:
                d[c] = pd.to_datetime(d[c], errors="coerce")

        # Drop rows missing required keys
        d = d.dropna(subset=["AccountKey", "ProcessDate"]).copy()
        d = d.sort_values(["AccountKey", "ProcessDate"])

        # Global max ProcessDate (used when DateClosed is not present for an account)
        global_max_process = d["ProcessDate"].max(skipna=True)

        filled_groups = []

        # Process each account
        for acc, grp in d.groupby("AccountKey", sort=False):
            # sort within group
            grp = grp.sort_values("ProcessDate").copy()

            # if no valid ProcessDate remain skip
            if grp["ProcessDate"].isna().all():
                continue

            # compute account-level DateClosed max (NaT-safe)
            dc_max = grp["DateClosed"].max(skipna=True)
            # choose end: if dc_max present -> dc_max else global_max_process
            if pd.notna(dc_max):
                end = dc_max
            else:
                end = global_max_process
            
            if ignore_date_closed:
                end = global_max_process

            # If end is NaT or no valid end, skip
            if pd.isna(end):
                continue

            # Purge any original records beyond DateClosed (if DateClosed exists).
            # If DateClosed is NaT we keep all original records up to global_max_process (no purge).
            if pd.notna(dc_max):
                # keep only original rows with ProcessDate <= DateClosed
                grp = grp[grp["ProcessDate"] <= end].copy()

            if grp.empty:
                # nothing to fill for this account after purge
                continue

            start = grp["ProcessDate"].min()
            if pd.isna(start) or end < start:
                continue

            # Build full daily index from start to end inclusive
            full_range = pd.date_range(start=start, end=end, freq="D")

            # For deterministic behavior when multiple records exist per ProcessDate,
            # keep the last record for that date (mimics existing .set_index behavior)
            grp_unique = grp.drop_duplicates(subset="ProcessDate", keep="last").set_index("ProcessDate")

            # Reindex to the full range and forward fill
            reindexed = grp_unique.reindex(full_range).ffill()

            # Create a boolean mask marking which dates were present in the filtered original grp
            original_dates = pd.DatetimeIndex(grp_unique.index).normalize()
            idx = pd.DatetimeIndex(full_range).normalize()
            original_mask = idx.isin(original_dates)

            # Assign Forward_Filled: 0 if original date, 1 if newly-filled
            reindexed = reindexed.reset_index().rename(columns={"index": "ProcessDate"})
            reindexed["AccountKey"] = acc
            reindexed["Forward_Filled"] = (~pd.Series(original_mask)).astype(int).values

            # NOTE: reindexed rows for original dates will have their original values (ffill keeps them).
            # For added rows, attributes are filled forward from the most recent prior row.

            filled_groups.append(reindexed)

        if not filled_groups:
            # preserve columns and add Forward_Filled if missing
            out_cols = list(d.columns)
            if "Forward_Filled" not in out_cols:
                out_cols = out_cols + ["Forward_Filled"]
            return pd.DataFrame(columns=out_cols)

        # concatenate and sort
        df_filled = pd.concat(filled_groups, ignore_index=True)
        df_filled = df_filled.sort_values(["AccountKey", "ProcessDate"]).reset_index(drop=True)

        # Ensure Forward_Filled column exists and is int
        if "Forward_Filled" not in df_filled.columns:
            df_filled["Forward_Filled"] = 1
        df_filled["Forward_Filled"] = df_filled["Forward_Filled"].astype(int)

        return df_filled

    def drop_accounts_closed_as_of_date(
        self,
        df: pd.DataFrame,
        last_date: str | pd.Timestamp,
        date_col: str = "ProcessDate",
        acct_col: str = "AccountKey",
        status_col: str = "Status",
        closed_values: tuple[str, ...] = ("Closed",)
    ) -> tuple[pd.DataFrame, pd.Index]:
        """
        Remove ALL rows for accounts whose Status is 'Closed' as of the specified last_date.

        Parameters
        ----------
        df : DataFrame
            Input deposits dataframe (must contain date, account, and status columns).
        last_date : str or pd.Timestamp
            The final observation date to check (e.g., '2025-10-29').
        date_col, acct_col, status_col : str
            Column names for date, account id, and status.
        closed_values : tuple[str,...]
            Status values that count as closed (case-insensitive match).

        Returns
        -------
        df_filtered : DataFrame
            DataFrame with all rows for those closed-on-last-date accounts removed.
        closed_accounts : pd.Index
            The list of AccountKey values that were removed.
        """
        df = df.copy()

        # Ensure datetime for comparison and normalize to date (handles timestamps with time)
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        last_ts = pd.to_datetime(last_date).normalize()

        # Build a case-insensitive set of "closed" labels
        closed_set = {s.strip().casefold() for s in closed_values}

        # Identify accounts whose status is closed on the last_date
        is_last_day = df[date_col].dt.normalize().eq(last_ts)
        status_norm = df[status_col].astype(str).str.strip().str.casefold()
        closed_on_last = df.loc[is_last_day & status_norm.isin(closed_set), acct_col].dropna().unique()

        # Filter out all rows for those accounts
        df_filtered = df.loc[~df[acct_col].isin(closed_on_last)].copy()

        return df_filtered, pd.Index(closed_on_last)

    def drop_inconsistent_accounts(
            self,
            df,
            group_col="AccountKey",
            check_cols=["BusinessConsumerAccountType", "ApplicationGroup"],
            max_unique=1
            ):
        """
        Remove accounts where any of the check_cols has more than `max_unique` unique values.

        Parameters
        ----------
        df : pd.DataFrame
            Input dataframe.
        group_col : str
            Column to group by (e.g. AccountKey).
        check_cols : list
            Columns in which to check uniqueness.
        max_unique : int, optional
            Maximum allowed unique values per column (default = 1).

        Returns
        -------
        pd.DataFrame
            Filtered dataframe with inconsistent accounts removed.
        """

        # Compute n_unique per account for each column
        check = (
            df.groupby(group_col)[check_cols]
            .nunique()
            .reset_index()
        )

        # Identify inconsistent accounts
        mask = (check[check_cols] > max_unique).any(axis=1)
        bad_keys = check.loc[mask, group_col].unique()

        # Filter original df
        df_filtered = df[~df[group_col].isin(bad_keys)].copy()

        return df_filtered

    def count_accounts_with_min_records(
            self,
            df: pd.DataFrame,
            account_col: str = "AccountKey",
            min_records: int = 90,
            ) -> int:
        """
        Count how many unique accounts have at least `min_records` rows.

        Parameters
        ----------
        df : pd.DataFrame
            Input dataframe
        account_col : str, keyword-only
            Column containing account identifiers
        min_records : int, keyword-only
            Minimum number of records required per account

        Returns
        -------
        int
            Number of accounts meeting the minimum record threshold
        """
        return (df[account_col].value_counts() >= min_records).sum()

    def get_last_predicted_date(self, df):
        # df = pd.read_csv(path_to_predictions)
        return df["ProcessDate"].max()

    def get_first_last_known_balance_dates(self, df):
        # df = pd.read_csv(path_to_predictions)
        mask = df["CurrentBalance"].notna()

        earliest_date = df.loc[mask, "ProcessDate"].min()
        last_date     = df.loc[mask, "ProcessDate"].max()

        return earliest_date, last_date




util = Util()
    