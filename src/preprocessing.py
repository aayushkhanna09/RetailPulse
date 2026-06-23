import pandas as pd
import logging
import os

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class DataPreprocessor:
    def __init__(self):
        pass

    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Removes nulls, returns, and invalid prices."""
        logging.info(f"Starting cleaning. Initial rows: {len(df)}")
        
        # 1. Drop missing CustomerIDs
        df_clean = df.dropna(subset=['CustomerID']).copy()
        logging.info(f"Rows after dropping null CustomerIDs: {len(df_clean)}")
        
        # 2. Remove negative/zero Quantities and UnitPrices
        df_clean = df_clean[(df_clean['Quantity'] > 0) & (df_clean['UnitPrice'] > 0)]
        logging.info(f"Rows after filtering negative/zero quantities & prices: {len(df_clean)}")
        
        # 3. Drop cancellations
        df_clean = df_clean[~df_clean['InvoiceNo'].astype(str).str.startswith('C')]
        
        return df_clean

    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Creates TotalPrice, datetime features, and enforces data types."""
        logging.info("Engineering features and enforcing strict data types...")
        
        # --- THE FIX: Enforce string types for Parquet compatibility ---
        df['InvoiceNo'] = df['InvoiceNo'].astype(str)
        df['StockCode'] = df['StockCode'].astype(str)
        # Convert CustomerID from float to int (to remove the .0) then to string
        df['CustomerID'] = df['CustomerID'].astype(int).astype(str)
        
        # 1. Calculate Total Spend
        df['TotalPrice'] = df['Quantity'] * df['UnitPrice']
        
        # 2. Parse DateTime
        df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
        
        # 3. Extract Time Features
        df['YearMonth'] = df['InvoiceDate'].dt.to_period('M').astype(str)
        df['DayOfWeek'] = df['InvoiceDate'].dt.dayofweek
        df['Hour'] = df['InvoiceDate'].dt.hour
        
        return df
        
    def process_and_save(self, df: pd.DataFrame, output_path: str = "data/processed/retail_clean.parquet"):
        """Runs the full pipeline and exports to Parquet."""
        df_cleaned = self.clean_data(df)
        df_final = self.engineer_features(df_cleaned)
        
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        logging.info(f"Saving cleaned dataset to {output_path}...")
        df_final.to_parquet(output_path, index=False)
        logging.info("Day 2 processing complete! Data is ready for ML.")
        
        return df_final

if __name__ == "__main__":
    from data_loader import DataLoader
    
    loader = DataLoader(raw_data_path="data/raw")
    raw_df = loader.load_and_merge()
    
    preprocessor = DataPreprocessor()
    clean_df = preprocessor.process_and_save(raw_df)
    
    print("\nPreview of ML-ready data:")
    print(clean_df[['InvoiceNo', 'CustomerID', 'TotalPrice', 'YearMonth']].head())