from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import pandas as pd
import joblib
import traceback

# 1. Initialize FastAPI App with detailed metadata
app = FastAPI(
    title="💳 Real-Time Credit Card Fraud Detection Pipeline",
    description="Developed a production-style Credit Card Fraud Detection System using XGBoost, SMOTE, SHAP Explainability, FastAPI, and threshold optimization. Achieved ROC-AUC of 0.987 and PR-AUC of 0.855 on a highly imbalanced dataset containing over 280,000 transactions. Implemented fraud risk scoring and model interpretability for real-time decision support.",
    version="1.0.0"
)

# 2. Global State: Load model artifacts safely at startup
try:
    model = joblib.load("credit_card_fraud_model.pkl")
    scaler = joblib.load("scaler.pkl")
    explainer = joblib.load("scaler.pkl")
except Exception as e:
    print(f"CRITICAL: Failed to load model artifacts. Error: {e}")
    raise SystemExit(1)


# 3. Pydantic Model with Metadata Examples for Swagger UI
class Transaction(BaseModel):
    Time: float = Field(..., description="Seconds elapsed between this transaction and the first transaction in the dataset", example=0.0)
    V1: float = Field(..., example=-1.359); V2: float = Field(..., example=-0.072)
    V3: float = Field(..., example=2.536); V4: float = Field(..., example=1.378)
    V5: float = Field(..., example=-0.338); V6: float = Field(..., example=0.462)
    V7: float = Field(..., example=0.239); V8: float = Field(..., example=0.098)
    V9: float = Field(..., example=0.363); V10: float = Field(..., example=0.090)
    V11: float = Field(..., example=-0.551); V12: float = Field(..., example=-0.617)
    V13: float = Field(..., example=-0.991); V14: float = Field(..., example=-4.210)
    V15: float = Field(..., example=1.468); V16: float = Field(..., example=-0.470)
    V17: float = Field(..., example=0.207); V18: float = Field(..., example=0.025)
    V19: float = Field(..., example=0.403); V20: float = Field(..., example=0.251)
    V21: float = Field(..., example=-0.018); V22: float = Field(..., example=0.277)
    V23: float = Field(..., example=-0.110); V24: float = Field(..., example=0.066)
    V25: float = Field(..., example=0.128); V26: float = Field(..., example=-0.189)
    V27: float = Field(..., example=0.133); V28: float = Field(..., example=-0.021)
    Amount: float = Field(..., description="Transaction volume amount", example=149.62)


def get_risk_level(prob: float) -> str:
    """Helper function mapping raw probability thresholds to risk tiers."""
    if prob >= 0.9:
        return "HIGH"
    elif prob >= 0.5:
        return "MEDIUM"
    return "LOW"


# 4. Production-Ready Inference Endpoint
@app.post(
    "/predict", 
    summary="Evaluate Single Transaction", 
    response_description="Detailed fraud risk analysis and feature explanations."
)
def predict(transaction: Transaction):
    try:
        # Pydantic V2 standard parsing method
        input_dict = transaction.model_dump()
        data = pd.DataFrame([input_dict]) 

        # Step 1: Feature Transformation
        data[["Time", "Amount"]] = scaler.transform(data[["Time", "Amount"]])

        # Step 2: Model Inference
        probability = float(model.predict_proba(data)[0][1])
        
        # Deploy optimized precision-recalled production threshold (0.9)
        fraud_flag = int(probability >= 0.9)

        # Step 3: Fast SHAP Feature Contribution Calculation
        shap_values = explainer.shap_values(data)
        feature_contributions = pd.Series(shap_values[0], index=data.columns)
        
        # Isolate top 3 features actively driving up the risk score (+)
        top_positive_features = feature_contributions.sort_values(ascending=False).head(3)
        
        # Build human-readable audit trail strings
        top_reasons = [
            f"{feature} contributed +{value:.2f}" 
            for feature, value in top_positive_features.items() if value > 0
        ]

        # Step 4: Return optimized payload response
        return {
            "fraud": fraud_flag,
            "fraud_probability": round(probability, 4),
            "risk_score": round(probability * 100, 2),
            "risk_level": get_risk_level(probability),
            "top_reasons": top_reasons
        }

    except Exception as api_err:
        # Logs the detailed error structure to the terminal but hides it safely from an external attacker
        print(f"Error handling inference request:")
        traceback.print_exc()
        raise HTTPException(
            status_code=500, 
            detail="Internal inference server processing error."
        )


# 5. Operational Health Check Endpoint (Essential for modern cloud deployments)
@app.get("/health", summary="API Health Check", tags=["Infrastructure"])
def health_check():
    return {"status": "healthy", "model_loaded": model is not None}