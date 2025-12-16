from pydantic import BaseModel
from typing import List

class ObsItem(BaseModel):
    temp: float
    humidity: float
    pressure: float

class SequenceRequest(BaseModel):
    sequence: List[ObsItem]

class PredictResponse(BaseModel):
    next_probs: dict
    note: str = ""