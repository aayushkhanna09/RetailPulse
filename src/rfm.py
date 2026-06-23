import pandas as pd
import numpy as np
import logging
import os
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import joblib

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class RFMModeler:
    def __init__(self):
        self.scaler = StandardScaler()
        # n_init=10 ensures we run the algorithm 10 times with different centroid seeds and pick the best one
        self.kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
        
    def build_rfm_table(self, df: pd.DataFrame) -> pd.DataFrame:
        logging.info("Calculating Recency, Frequency, and Monetary values...")
        df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
        
        # Create a snapshot date (1 day after the very last transaction in the dataset)
        snapshot_date = df['InvoiceDate'].max() + pd.Timedelta(days=1)
        
        # Aggregate up to the Customer level
        rfm = df.groupby('CustomerID').agg({
            'InvoiceDate': lambda x: (snapshot_date - x.max()).days,
            'InvoiceNo': 'nunique',
            'TotalPrice': 'sum'
        }).reset_index()
        
        rfm.rename(columns={
            'InvoiceDate': 'Recency',
            'InvoiceNo': 'Frequency',
            'TotalPrice': 'Monetary'
        }, inplace=True)
        
        # Safety filter for any anomalies
        rfm = rfm[rfm['Monetary'] > 0]
        
        logging.info(f"RFM table built for {len(rfm)} unique customers.")
        return rfm

    def cluster_customers(self, rfm: pd.DataFrame) -> pd.DataFrame:
        logging.info("Log-transforming and scaling features...")
        # Handle right-skewed data (like massive spenders) with a log transform
        rfm_log = rfm[['Recency', 'Frequency', 'Monetary']].apply(lambda x: np.log1p(x))
        
        # Scale features so Recency (days) and Monetary (£) are on the same playing field
        rfm_scaled = self.scaler.fit_transform(rfm_log)
        
        logging.info("Fitting K-Means (k=4)...")
        rfm['Cluster'] = self.kmeans.fit_predict(rfm_scaled)
        
        # --- Business Logic: Naming the Clusters ---
        # K-Means cluster IDs (0,1,2,3) are random. We need deterministic business labels.
        cluster_means = rfm.groupby('Cluster')[['Recency', 'Frequency', 'Monetary']].mean()
        
        # Calculate a naive score: High Spend + High Freq - Low Recency = Best Customer
        cluster_means['Score'] = cluster_means['Monetary'].rank() + cluster_means['Frequency'].rank() - cluster_means['Recency'].rank()
        cluster_means = cluster_means.sort_values('Score', ascending=False)
        
        # Map the ranked clusters to human-readable names
        labels = ['Champions', 'Loyal', 'Hibernating', 'At-Risk']
        mapping = {cluster_id: label for cluster_id, label in zip(cluster_means.index, labels)}
        
        rfm['Segment'] = rfm['Cluster'].map(mapping)
        logging.info("Customers segmented and labeled successfully.")
        
        return rfm

    def save_artifacts(self, rfm: pd.DataFrame, output_dir: str = "models/"):
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs("data/exports/", exist_ok=True)
        
        # Save the machine learning objects
        joblib.dump(self.kmeans, os.path.join(output_dir, "kmeans_rfm.pkl"))
        joblib.dump(self.scaler, os.path.join(output_dir, "scaler_rfm.pkl"))
        logging.info("Models saved to models/ directory.")
        
        # Save the final data table
        export_path = "data/exports/rfm_clusters.csv"
        rfm.to_csv(export_path, index=False)
        logging.info(f"RFM data exported to {export_path}.")

if __name__ == "__main__":
    print("Loading clean dataset...")
    # Adjust path assuming we are running from the root RetailPulse directory or src
    try:
        df = pd.read_parquet("data/processed/retail_clean.parquet")
    except FileNotFoundError:
        df = pd.read_parquet("../data/processed/retail_clean.parquet")
    
    modeler = RFMModeler()
    rfm_table = modeler.build_rfm_table(df)
    rfm_clustered = modeler.cluster_customers(rfm_table)
    modeler.save_artifacts(rfm_clustered)
    
    print("\nSegment Distribution:")
    print(rfm_clustered['Segment'].value_counts())