from sqlalchemy import create_engine, URL, text
import pandas as pd
from config.configloader import DatabaseConfig

database_config_obj = DatabaseConfig()


class Database:

    def __init__(self):
        self.server   = database_config_obj.server
        self.database = database_config_obj.database
        self.username = database_config_obj.username
        self.password = database_config_obj.password

    def get_time_period_data(self, start, end):

        query = f"""
            SELECT * 
            FROM [Finance Forecasting].dbo.DepositCK_SV_TD
            WHERE ProcessDate >= '{start}'
            AND ProcessDate <=  '{end}'
            AND LOWER(AccountType) NOT LIKE '%broker%';
        """

        connection_url = URL.create(
        "mssql+pyodbc",
        username=self.username,
        password=self.password,
        host=self.server,
        port=1433,
        database=self.database,
        query={
            "driver": "ODBC Driver 17 for SQL Server",
            "Encrypt": "yes",
            "TrustServerCertificate": "no"
        },
        )

        engine = create_engine(connection_url, pool_pre_ping=True, pool_recycle=180)
        
        with engine.connect() as conn:
            query = text(query)
            
            df = pd.read_sql(query, conn)
        
        engine.dispose()

        return df
    
database_obj = Database()
