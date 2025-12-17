from fastapi import FastAPI, Request, Form #type: ignore
from fastapi.responses import HTMLResponse #type: ignore
from fastapi.templating import Jinja2Templates #type: ignore
from fastapi.staticfiles import StaticFiles #type: ignore
import mysql.connector #type: ignore
import joblib #type: ignore
import numpy as np #type: ignore

app = FastAPI()

# Load model
model, scaler = joblib.load("artifacts/model.joblib")

# Templates & static files
templates = Jinja2Templates(directory="templates")
app.mount("/static", StaticFiles(directory="static"), name="static")

# MySQL connection
db = mysql.connector.connect(
    host="localhost",
    user="root",
    password="Abcd@1234",
    database="microloan_db"
)
cursor = db.cursor()

@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/submit", response_class=HTMLResponse)
def submit(
    request: Request,
    income: int = Form(...),
    age: int = Form(...),
    employment_years: int = Form(...),
    loan_amount: int = Form(...),
    credit_history: int = Form(...)
):
    data = np.array([[income, age, employment_years, loan_amount, credit_history]])
    data_scaled = scaler.transform(data)

    probability = model.predict_proba(data_scaled)[0][1]
    decision = "Approved" if probability >= 0.5 else "Rejected"

    # Insert into database
    cursor.execute(
        "INSERT INTO loan_applications (income, age, employment_years, loan_amount, credit_history, decision, probability) "
        "VALUES (%s,%s,%s,%s,%s,%s,%s)",
        (income, age, employment_years, loan_amount, credit_history, decision, round(probability,2))
    )
    db.commit()

    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "result": decision,
            "probability": round(probability, 2)
        }
    )
