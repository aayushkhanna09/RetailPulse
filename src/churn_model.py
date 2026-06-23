import pandas as pd
import numpy as np
import os
import logging
import joblib
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class ChurnPredictor:
    def __init__(self, churn_days=90):
        self.churn_days = churn_days
        # Removed the faulty scale_pos_weight and optimized trees
        self.model = xgb.XGBClassifier(
            n_estimators=300,        
            learning_rate=0.05,      
            max_depth=5,             
            subsample=0.8,           
            colsample_bytree=0.8,    
            random_state=42
        )

    def prepare_data(self, df: pd.DataFrame):
        logging.info("Preparing Final Point-in-Time features...")
        df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
        
        max_date = df['InvoiceDate'].max()
        cutoff_date = max_date - pd.Timedelta(days=self.churn_days)
        
        feature_data = df[df['InvoiceDate'] < cutoff_date]
        target_data = df[df['InvoiceDate'] >= cutoff_date]
        
        features = feature_data.groupby('CustomerID').agg(
            TenureDays=('InvoiceDate', lambda x: (cutoff_date - x.min()).days),
            RecencyDays=('InvoiceDate', lambda x: (cutoff_date - x.max()).days),
            TotalOrders=('InvoiceNo', 'nunique'),
            TotalSpend=('TotalPrice', 'sum'),
            AvgOrderValue=('TotalPrice', 'mean'),
            TotalItems=('Quantity', 'sum'),
            UniqueProducts=('StockCode', 'nunique') # NEW FEATURE
        ).reset_index()
        
        features['TenureDays'] = features['TenureDays'].replace(0, 1)
        
        # Advanced Behavioral Ratios
        features['OrderFrequency'] = features['TotalOrders'] / features['TenureDays']
        features['SpendPerDay'] = features['TotalSpend'] / features['TenureDays']
        features['RecencyRatio'] = features['RecencyDays'] / features['TenureDays']
        features['ItemsPerOrder'] = features['TotalItems'] / features['TotalOrders'] # NEW FEATURE
        
        retained_customers = target_data['CustomerID'].unique()
        features['Churn'] = np.where(features['CustomerID'].isin(retained_customers), 0, 1)
        
        return features

    def train_and_evaluate(self, features_df: pd.DataFrame, output_dir: str = "models/"):
        logging.info("Training Final XGBoost Churn Model...")
        
        X = features_df.drop(columns=['CustomerID', 'Churn'])
        y = features_df['Churn']
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        
        self.model.fit(X_train, y_train)
        
        y_pred = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)[:, 1] 
        
        accuracy = accuracy_score(y_test, y_pred)
        auc_score = roc_auc_score(y_test, y_pred_proba)
        
        logging.info(f"--- MODEL METRICS ---")
        logging.info(f"Accuracy: {accuracy:.4f}")
        logging.info(f"AUC-ROC Score: {auc_score:.4f}")
        
        os.makedirs(output_dir, exist_ok=True)
        joblib.dump(self.model, os.path.join(output_dir, "xgboost_churn.pkl"))
        joblib.dump(list(X.columns), os.path.join(output_dir, "churn_features.pkl"))
        logging.info("Model successfully saved!")

if __name__ == "__main__":
    try:
        df = pd.read_parquet("data/processed/retail_clean.parquet")
        out_dir = "models/"
    except FileNotFoundError:
        df = pd.read_parquet("../data/processed/retail_clean.parquet")
        out_dir = "../models/"
        
    predictor = ChurnPredictor()
    ml_data = predictor.prepare_data(df)
    predictor.train_and_evaluate(ml_data, output_dir=out_dir)