import pandas as pd
import os
import logging

# Set up logging so we can track execution time and row counts
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class DataLoader:
    def __init__(self, raw_data_path: str = "data/raw"):
        """
        Initializes the DataLoader with the path to the raw data files.
        """
        self.raw_data_path = raw_data_path
        self.file_1 = os.path.join(raw_data_path, "Online Retail.xlsx")
        self.file_2 = os.path.join(raw_data_path, "online_retail_II.xlsx")

    def load_and_merge(self) -> pd.DataFrame:
        """
        Loads both Excel datasets, harmonizes schemas, and merges them.
        """
        logging.info("Loading Online Retail.xlsx (This may take a minute)...")
        df1 = pd.read_excel(self.file_1)
        
        logging.info("Loading online_retail_II.xlsx (Reading both sheets)...")
        df2_sheet1 = pd.read_excel(self.file_2, sheet_name="Year 2009-2010")
        df2_sheet2 = pd.read_excel(self.file_2, sheet_name="Year 2010-2011")
        df2 = pd.concat([df2_sheet1, df2_sheet2], ignore_index=True)

        logging.info("Harmonizing column names...")
        # df1 uses InvoiceNo, UnitPrice, CustomerID
        # df2 uses Invoice, Price, Customer ID
        df2 = df2.rename(columns={
            "Invoice": "InvoiceNo",
            "Price": "UnitPrice",
            "Customer ID": "CustomerID"
        })

        logging.info("Merging datasets...")
        df_merged = pd.concat([df1, df2], ignore_index=True)

        logging.info(f"Initial combined row count: {len(df_merged)}")
        
        # Deduplicate based on InvoiceNo and StockCode
        df_deduped = df_merged.drop_duplicates(subset=["InvoiceNo", "StockCode"], keep="last")
        logging.info(f"Row count after deduplication: {len(df_deduped)}")

        return df_deduped

if __name__ == "__main__":
    # Test execution: If we run this file directly, it will trigger the merge.
    loader = DataLoader(raw_data_path="data/raw")
    df = loader.load_and_merge()
    print("Success! Head of merged data:")
    print(df.head())
    