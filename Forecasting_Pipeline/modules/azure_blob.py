from azure.storage.blob import BlobServiceClient
import pandas as pd
from io import StringIO
import io

class AzureBlob:

    def __init__(self, conn_str, container_name):
        # conn_str = "DefaultEndpointsProtocol=https;AccountName=predictiondata;AccountKey=BfqUrN9BV+SAD5OkB+5JgZooGPfgvFkTMzZBK5p8Szxo6gze7q8ns0YcOyP/j8OUtPl2U/MZS07L+ASt3vIOKg==;EndpointSuffix=core.windows.net"
        # container_name = "sirius-ai-data"
        self.conn_str = conn_str
        self.container_name = container_name
        self.blob_service_client = BlobServiceClient.from_connection_string(conn_str)
        self.container_client = self.blob_service_client.get_container_client(container_name)

    def move_files_to_blob(self, df, blob_path):
        """
        Upload a pandas DataFrame to Azure Blob Storage as CSV (in-memory, no local files).

        :param df: pandas DataFrame
        :param blob_path: path inside container, e.g. "data/output/myfile.csv"
        """
        blob_client = self.container_client.get_blob_client(blob_path)

        # Create an in-memory text buffer
        buffer = io.StringIO()
        df.to_csv(buffer, index=False)  # CSV only, no extra libraries required
        buffer.seek(0)

        # Upload to blob
        blob_client.upload_blob(
            buffer.getvalue(),
            overwrite=True
        )
            
    def get_static_features(self, df):
        static_df = (
            df.sort_values("ProcessDate")
            .groupby("AccountKey", as_index=False)
            .last()
        )

        columns = ['AffiliateCustomerKey', 'AccountKey', 'AccountNumber',
       'BusinessConsumerAccountType', 'ShortName', 'CurrentBalance',
       'DateOpened', 'DateClosed', 'ApplicationGroup', 'AccountType', 'Status',
       'BranchDescription', 'AffiliatePrimary', 'AffiliateCode', 'LOB',
       'AffiliateCustomerName', 'NAICSCode', 'NAICSDescription',
       'StabilityTier']

        return static_df[columns]
    
    def split_into_static_dynamic(self, df):
        # df = pd.read_csv(csv_file)
        static_df = self.get_static_features(df[~df["StabilityTier"].isna()])
        dynamic_df = df[["AccountKey","ProcessDate", "CurrentBalance", "prediction"]]

        # Ensure datetime
        dynamic_df["ProcessDate"] = pd.to_datetime(dynamic_df["ProcessDate"])

        # Compute max date per account where balance is not null
        max_process_dates = (
            dynamic_df[dynamic_df["CurrentBalance"].notna()]
            .groupby("AccountKey", as_index=False)["ProcessDate"]
            .max()
            .rename(columns={"ProcessDate": "Max_ProcessDate"})
        )

        # Merge into static_df
        static_df = static_df.merge(
            max_process_dates,
            on="AccountKey",
            how="left"
        )
        return static_df, dynamic_df

    def get_data_from_blob(self, file_path):
        # ---- Create Blob Service Client ----
        blob_service_client = BlobServiceClient.from_connection_string(self.conn_str)

        blob_client = blob_service_client.get_blob_client(
            container=self.container_name,
            blob=file_path
        )

        # ---- Download blob content ----
        blob_data = blob_client.download_blob().readall()

        # ---- Load into pandas DataFrame ----
        csv_text = blob_data.decode("utf-8")
        df = pd.read_csv(StringIO(csv_text))

        return df
