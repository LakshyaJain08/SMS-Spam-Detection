from fastapi import FastAPI
from src.predict import predict_sms

app = FastAPI()

@app.get("/")
def home():
    return {"message":"SMS Spam Classifier API"}

@app.post("/predict")

def predict(message:str):

    result = predict_sms(message)

    return {"prediction":result}