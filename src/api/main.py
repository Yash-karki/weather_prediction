from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from typing import Any, Dict
from api.schemas import SequenceRequest, PredictResponse
from api.predictor import predict_from_latest, sequence_to_array, load_model
import uvicorn

app = FastAPI(title="ClimaPredict API", version="1.0.0")

app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

@app.post("/predict", response_model=PredictResponse)
async def predict(req: SequenceRequest) -> Dict[str, Any]:
    try:
        return predict_from_latest([item.dict() for item in req.sequence])
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/model-info")
async def model_info():
    try:
        m = load_model()
        return {"A": m.A.tolist(), "pi": m.pi.tolist(), "means": m.means.tolist()}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000)