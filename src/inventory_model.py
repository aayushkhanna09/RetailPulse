import pandas as pd
import numpy as np
import os
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class InventoryOptimizer:
    def __init__(self, avg_lead_time=7, max_lead_time=10):
        # We assume it takes 7 days normally to get stock from a supplier, 
        # but up to 10 days during supply chain delays.
        self.avg_lead_time = avg_lead_time
        self.max_lead_time = max_lead_time

    def calculate_reorder_points(self, df: pd.DataFrame) -> pd.DataFrame:
        logging.info("Calculating daily sales velocity per product...")
        
        df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
        df['Date'] = df['InvoiceDate'].dt.date
        
        # Calculate how many days the product has been in the catalog to get a true average
        total_days = (df['Date'].max() - df['Date'].min()).days
        
        # 1. Calculate Daily Sales per Product
        daily_product_sales = df.groupby(['Description', 'Date'])['Quantity'].sum().reset_index()
        
        # 2. Aggregate Product Metrics
        inventory_df = daily_product_sales.groupby('Description').agg(
            TotalUnitsSold=('Quantity', 'sum'),
            MaxDailySales=('Quantity', 'max')
        ).reset_index()
        
        # Calculate Average Daily Sales (across the whole time period, not just days it sold)
        inventory_df['AvgDailySales'] = inventory_df['TotalUnitsSold'] / total_days
        
        # 3. Supply Chain Math: Safety Stock
        # Formula: (Max Daily Sales * Max Lead Time) - (Avg Daily Sales * Avg Lead Time)
        logging.info("Applying Safety Stock and ROP formulas...")
        inventory_df['SafetyStock'] = np.ceil(
            (inventory_df['MaxDailySales'] * self.max_lead_time) - 
            (inventory_df['AvgDailySales'] * self.avg_lead_time)
        )
        
        # Prevent negative safety stock for weird edge cases
        inventory_df['SafetyStock'] = inventory_df['SafetyStock'].clip(lower=0)
        
        # 4. Supply Chain Math: Reorder Point (ROP)
        # Formula: (Avg Daily Sales * Avg Lead Time) + Safety Stock
        inventory_df['ReorderPoint'] = np.ceil(
            (inventory_df['AvgDailySales'] * self.avg_lead_time) + inventory_df['SafetyStock']
        )
        
        # Sort by most critical/popular items first
        inventory_df = inventory_df.sort_values(by='TotalUnitsSold', ascending=False)
        
        logging.info(f"Calculated inventory metrics for {len(inventory_df)} unique products.")
        return inventory_df

    def export_data(self, df: pd.DataFrame, output_dir: str = "data/exports/"):
        os.makedirs(output_dir, exist_ok=True)
        export_path = os.path.join(output_dir, "inventory_risk.csv")
        
        # Export top 1000 products for the dashboard to keep it lightweight
        df.head(1000).to_csv(export_path, index=False)
        logging.info(f"Inventory recommendations exported to {export_path}")

if __name__ == "__main__":
    print("Loading clean dataset...")
    try:
        df = pd.read_parquet("data/processed/retail_clean.parquet")
        out_dir = "data/exports/"
    except FileNotFoundError:
        df = pd.read_parquet("../data/processed/retail_clean.parquet")
        out_dir = "../data/exports/"
        
    optimizer = InventoryOptimizer()
    inventory_data = optimizer.calculate_reorder_points(df)
    optimizer.export_data(inventory_data, output_dir=out_dir)
    
    print("\nTop 5 Products Reorder Strategy:")
    print(inventory_data[['Description', 'AvgDailySales', 'SafetyStock', 'ReorderPoint']].head())