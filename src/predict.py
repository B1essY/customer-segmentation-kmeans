"""
Inference Pipeline for Customer Segmentation
Loads trained KMeans model & scaler to predict customer segment for new data points.
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import sys
import warnings
warnings.filterwarnings("ignore")

import argparse
import numpy as np
import pandas as pd
import joblib


class CustomerSegmentationPredictor:
    """Predictor class that encapsulates the preprocessing and KMeans inference pipeline."""
    
    def __init__(self, models_dir: str = None):
        if models_dir is None:
            base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
            models_dir = os.path.join(base_dir, "models")
            
        self.models_dir = models_dir
        self.model_path = os.path.join(models_dir, "kmeans_model.joblib")
        self.scaler_path = os.path.join(models_dir, "scaler.joblib")
        self.meta_path = os.path.join(models_dir, "cluster_metadata.joblib")
        
        self._load_artifacts()
        
    def _load_artifacts(self):
        """Loads serialized model, scaler, and metadata."""
        if not os.path.exists(self.model_path) or not os.path.exists(self.scaler_path):
            raise FileNotFoundError(
                f"Model artifacts not found in {self.models_dir}. Please run 'python src/train.py' first."
            )
            
        self.kmeans = joblib.load(self.model_path)
        self.scaler = joblib.load(self.scaler_path)
        self.metadata = joblib.load(self.meta_path) if os.path.exists(self.meta_path) else {}
        
        self.features = self.metadata.get("features", ['Annual Income (k$)', 'Spending Score (1-100)'])
        self.persona_mapping = self.metadata.get("persona_mapping", {})
        
    def predict(self, annual_income: float, spending_score: float) -> dict:
        """
        Predicts cluster assignment and persona description for a single customer.
        
        Parameters:
            annual_income (float): Annual Income in k$ (e.g. 15 to 140)
            spending_score (float): Spending Score from 1 to 100
            
        Returns:
            dict: Prediction result containing cluster_id, persona, and input features
        """
        # Create DataFrame with exact column names used during training to preserve feature names
        input_df = pd.DataFrame([[annual_income, spending_score]], columns=self.features)
        
        # Apply identical StandardScaler transformation
        input_scaled = self.scaler.transform(input_df)
        
        # Predict cluster
        cluster_id = int(self.kmeans.predict(input_scaled)[0])
        persona = self.persona_mapping.get(cluster_id, "Unknown Segment")
        
        # Calculate distance to cluster centroid
        centroid_scaled = self.kmeans.cluster_centers_[cluster_id]
        distance_to_center = float(np.linalg.norm(input_scaled[0] - centroid_scaled))
        
        return {
            "annual_income_k$": annual_income,
            "spending_score": spending_score,
            "cluster_id": cluster_id,
            "cluster_persona": persona,
            "distance_to_centroid": round(distance_to_center, 4)
        }


def predict_customer(annual_income: float, spending_score: float) -> dict:
    """Standalone convenience function to predict a customer segment."""
    predictor = CustomerSegmentationPredictor()
    return predictor.predict(annual_income, spending_score)


def run_demo_predictions():
    """Runs a set of realistic customer profiles across various segments."""
    print("=" * 70)
    print("CUSTOMER SEGMENTATION - INFERENCE DEMONSTRATION")
    print("=" * 70)
    
    test_customers = [
        {"name": "Customer A (High Earner, Big Spender)", "income": 88, "spending": 85},
        {"name": "Customer B (High Earner, Frugal Saver)", "income": 95, "spending": 15},
        {"name": "Customer C (Low Earner, Trend Shopper)", "income": 22, "spending": 82},
        {"name": "Customer D (Low Earner, Budget Saver)", "income": 19, "spending": 10},
        {"name": "Customer E (Average Middle-Class Shopper)", "income": 55, "spending": 50},
    ]
    
    predictor = CustomerSegmentationPredictor()
    
    for cust in test_customers:
        res = predictor.predict(annual_income=cust["income"], spending_score=cust["spending"])
        print(f"\nProfile: {cust['name']}")
        print(f"  Input: Annual Income = ${res['annual_income_k$']}k, Spending Score = {res['spending_score']}/100")
        print(f"  -> Predicted Cluster : {res['cluster_id']}")
        print(f"  -> Customer Persona  : {res['cluster_persona']}")
        print(f"  -> Centroid Distance : {res['distance_to_centroid']}")
        
    print("\n" + "=" * 70)


def main():
    parser = argparse.ArgumentParser(description="Predict Customer Segment using Trained K-Means Model")
    parser.add_argument("--income", type=float, help="Annual Income in k$ (e.g. 75)")
    parser.add_argument("--spending", type=float, help="Spending Score from 1 to 100 (e.g. 80)")
    
    args = parser.parse_args()
    
    if args.income is not None and args.spending is not None:
        result = predict_customer(args.income, args.spending)
        print("\n--- Prediction Result ---")
        print(f"Annual Income: ${result['annual_income_k$']}k")
        print(f"Spending Score: {result['spending_score']}/100")
        print(f"Cluster ID: {result['cluster_id']}")
        print(f"Persona: {result['cluster_persona']}")
    else:
        run_demo_predictions()


if __name__ == "__main__":
    main()
