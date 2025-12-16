# 🌦️ ClimaPredict — Weather Forecasting using Markov Chain & HMM

ClimaPredict ek simple weather forecasting project hai jo **Markov Chain + Hidden Markov Model (HMM)** ka use karta hai.

Is project ka goal hai:

* CSV data se weather patterns seekhna
* Temperature, Humidity, Pressure ke basis par
* **Next day weather probabilities** predict karna

---

## 📁 Project Structure

```
weather_forecast/
├── data/
│   └── sample_weather.csv      # Cleaned CSV dataset
├── models/
│   └── latest_model.json       # Trained model (auto-generated)
├── src/
│   ├── api/                    # FastAPI backend
│   │   └── main.py
│   ├── core/                   # Markov + HMM logic
│   ├── scripts/
│   │   └── train_from_csv.py   # Training script
│   └── ui/
│       ├── app.py              # Streamlit UI
│       └── weather_anim.py
├── .venv/                      # Python virtual environment
└── README.md
```

---

## ⚙️ Requirements

Ensure karo ki tumhare system me ye cheezein installed ho:

* Python 3.9 or higher
* pip (Python package manager)
* Internet connection (libraries install karne ke liye)

---

## 🚀 How to Run the Project (Step-by-Step)

### ✅ Step 1: Virtual Environment Activate karo

Project root me terminal open karo:

```powershell
D:\weather_forecast\.venv\Scripts\activate
```

Agar terminal me `(.venv)` dikh raha hai, matlab environment activate ho chuka hai.

---

### ✅ Step 2: Required Libraries Install karo

Agar `requirements.txt` file hai:

```powershell
pip install -r requirements.txt
```

Agar nahi hai, manually install karo:

```powershell
pip install pandas numpy fastapi uvicorn streamlit requests
```

---

### ✅ Step 3: Dataset Place karo

Ensure karo ki tumhari cleaned CSV file yahan rakhi ho:

```
weather_forecast/data/sample_weather.csv
```

CSV ka format **exactly** aisa hona chahiye:

```
date,temp,humidity,pressure,label
```

Example:

```
2010-01-01,25.1,48,1012,Sunny
2010-01-02,24.3,60,1009,Rainy
```

---

### ✅ Step 4: Model Train karo

`src` folder ke andar jaakar training script run karo:

```powershell
cd src
python -m scripts.train_from_csv
```

Successful training ke baad ye message aayega:

```
Saved model to models/latest_model.json
```

---

### ✅ Step 5: Backend (FastAPI) Start karo

Ab backend start karo (abhi bhi `src` folder ke andar):

```powershell
python -m uvicorn api.main:app --reload
```

Backend run hoga:

```
http://127.0.0.1:8000
```

---

### ✅ Step 6: Frontend (Streamlit UI) Start karo

Naya terminal open karo aur project root me jao:

```powershell
cd D:\weather_forecast
streamlit run src/ui/app.py
```

Browser automatically open hoga:

```
http://localhost:8501
```

---

## 🧪 How Prediction Works (Simple Language)

1. CSV data se model weather patterns seekhta hai
2. HMM current weather state identify karta hai
3. Markov Chain next day ke weather ki probability batata hai

Example output:

```
Sunny   : 55%
Cloudy : 25%
Rainy  : 15%
Stormy : 5%
```

---

## 🧠 Labels Used in Project

Possible weather states:

* Sunny
* Cloudy
* Rainy
* Stormy

Label banane ka logic:

* RainTomorrow = Yes → Rainy
* Cloud3pm ≥ 6 → Cloudy
* WindGustSpeed > 60 → Stormy
* Else → Sunny

---

## ❗ Common Errors & Fix

### ❌ ModuleNotFoundError: ui

✔ `app.py` me `sys.path.append(src)` already added hai

### ❌ Backend se response nahi aa raha

✔ Ensure karo ki FastAPI backend port 8000 pe running ho

### ❌ CSV load nahi ho rahi

✔ Check path: `data/sample_weather.csv`

---

## 🎓 Viva / PBL ke liye One-Line Explanation

> “This project uses Hidden Markov Model to estimate the current weather state and Markov Chain to predict next-day weather probabilities.”

---

## 🙌 Note

Project run karne ka **order hamesha yaad rakho**:

1. Dataset ready
2. Model training
3. Backend start
4. Frontend start

Is order ko follow karoge to project smoothly chalega.
