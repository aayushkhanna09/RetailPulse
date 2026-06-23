import pandas as pd
import numpy as np
import os
import logging
from prophet import Prophet
from sklearn.metrics import mean_absolute_percentage_error

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class DemandForecaster:
    def __init__(self):
        # UPGRADE 1: Tuned hyperparameters for volatile retail data
        self.model = Prophet(
            yearly_seasonality=True, 
            weekly_seasonality=True, 
            daily_seasonality=False,
            changepoint_prior_scale=0.1 # Allows the model to react to recent trends faster
        )
        # UPGRADE 2: Inject UK Bank Holidays so the model understands calendar anomalies
        self.model.add_country_holidays(country_name='GB')

    def prepare_data(self, df: pd.DataFrame) -> pd.DataFrame:
        logging.info("Aggregating daily sales and smoothing outliers...")
        df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
        
        daily_sales = df.groupby(df['InvoiceDate'].dt.date)['TotalPrice'].sum().reset_index()
        daily_sales.rename(columns={'InvoiceDate': 'ds', 'TotalPrice': 'y'}, inplace=True)
        daily_sales['ds'] = pd.to_datetime(daily_sales['ds'])
        
        # UPGRADE 3: Outlier Capping (Winsorization). 
        # Cap the top 5% of massive sales spikes so they don't break the algorithm's trendline.
        cap_value = daily_sales['y'].quantile(0.95)
        daily_sales['y'] = np.where(daily_sales['y'] > cap_value, cap_value, daily_sales['y'])
        
        logging.info(f"Prepared {len(daily_sales)} days. Massive wholesale spikes capped at £{cap_value:.2f}")
        return daily_sales

    def calculate_mape(self, df: pd.DataFrame):
        logging.info("Calculating MAPE (Target <= 12%)...")
        
        train = df.iloc[:-30]
        test = df.iloc[-30:]
        
        test_model = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False, changepoint_prior_scale=0.1)
        test_model.add_country_holidays(country_name='GB')
        test_model.fit(train)
        
        future = test_model.make_future_dataframe(periods=30)
        forecast = test_model.predict(future)
        
        # UPGRADE 4: Prevent negative sales predictions from blowing up the math
        predictions = np.clip(forecast.iloc[-30:]['yhat'].values, a_min=0, a_max=None)
        actuals = test['y'].values
        
        mape = mean_absolute_percentage_error(actuals, predictions)
        logging.info(f"--- FORECAST METRICS ---")
        logging.info(f"Validation MAPE: {mape:.2%}")
        return mape

    def train_and_forecast(self, df: pd.DataFrame, export_path: str = "data/exports/"):
        logging.info("Training final model on ALL historical data...")
        self.model.fit(df)
        
        logging.info("Predicting demand for the next 30 days...")
        future = self.model.make_future_dataframe(periods=30)
        forecast = self.model.predict(future)
        
        os.makedirs(export_path, exist_ok=True)
        file_path = os.path.join(export_path, "demand_forecast.csv")
        
        export_df = forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']]
        export_df.to_csv(file_path, index=False)
        logging.info(f"30-Day Forecast saved to {file_path}")

if __name__ == "__main__":
    print("Loading clean dataset...")
    try:
        df = pd.read_parquet("data/processed/retail_clean.parquet")
        out_dir = "data/exports/"
    except FileNotFoundError:
        df = pd.read_parquet("../data/processed/retail_clean.parquet")
        out_dir = "../data/exports/"
        
    forecaster = DemandForecaster()
    ts_data = forecaster.prepare_data(df)
    
    forecaster.calculate_mape(ts_data)
    forecaster.train_and_forecast(ts_data, export_path=out_dir)