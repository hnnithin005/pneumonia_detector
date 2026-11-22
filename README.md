# 🫁 Pneumonia Detector

A multimodal, multi-agent web application that detects pneumonia by combining **clinical tabular data** (Machine Learning) and **chest X-ray imaging** (Deep Learning).

Built with **FastAPI**, **Streamlit**, **PyTorch**, and **scikit-learn**.

---

## 🏗️ Architecture

The system uses three modular agents coordinated by a FastAPI backend:

1. **Clinical Agent (`agents/clinical_agent.py`)**  
   Reads patient clinical metrics from an Excel (`.xlsx`) file and predicts pneumonia risk (%) using a trained **Logistic Regression** model (`models/clinical_model.pkl`).
2. **X-ray Agent (`agents/xray_agent.py`)**  
   Processes a chest X-ray image (`.jpg`, `.jpeg`, `.png`) through a fine-tuned **ResNet-18** model (`models/xray_model.pt`) to classify it as `Normal` or `Pneumonia` with a confidence score.
3. **Decision Agent (`agents/decision_agent.py`)**  
   Aggregates the outputs from both the Clinical Agent and the X-ray Agent to produce the final diagnosis.

---

## 📂 Project Structure

```text
pneumonia_detector/
├── agents/
│   ├── __init__.py
│   ├── clinical_agent.py      # Tabular ML inference agent
│   ├── xray_agent.py          # ResNet-18 image inference agent
│   └── decision_agent.py      # Final diagnosis logic
├── backend/
│   └── main.py                # FastAPI server (/analyze/ endpoint)
├── frontend/
│   └── app.py                 # Streamlit web UI
├── models/
│   ├── clinical_model.pkl     # Trained clinical Logistic Regression model
│   ├── xray_model.pt          # Trained ResNet-18 weights (generate via training script)
│   ├── train_clinical_model.py
│   └── train_xray_model.py
├── requirements.txt
└── README.md
```

---

## ⚙️ Tech Stack

| Layer | Technology |
|---|---|
| **Frontend** | Streamlit |
| **Backend API** | FastAPI, Uvicorn |
| **Clinical ML** | scikit-learn (Logistic Regression), Pandas, OpenPyXL |
| **X-ray Deep Learning** | PyTorch, Torchvision (ResNet-18), Pillow |

---

## 🚀 Getting Started

### 1. Clone the Repository
```bash
git clone [https://github.com/hnnithin005/pneumonia_detector.git](https://github.com/hnnithin005/pneumonia_detector.git)
cd pneumonia_detector
```

### 2. Create a Virtual Environment & Install Dependencies
```bash
python -m venv venv

# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

pip install -r requirements.txt
```

### 3. Train the Models (If `xray_model.pt` is not present)
Ensure your datasets are placed in the expected directories before running the training scripts:
- **Clinical data:** `data/clinical/synthetic_pneumonia_clinical_data.xlsx`
- **X-ray images:** `data/chest_xray/train/` and `data/chest_xray/val/` (organized in `NORMAL/` and `PNEUMONIA/` subfolders)

```bash
# Train clinical model -> saves models/clinical_model.pkl
python models/train_clinical_model.py

# Train X-ray model -> saves models/xray_model.pt
python models/train_xray_model.py
```

---

## 🖥️ Running the Application

Run both the **FastAPI backend** and the **Streamlit frontend** from the project root directory.

### 1. Start the FastAPI Backend
```bash
uvicorn backend.main:app --reload
```
- API root: `http://127.0.0.1:8000`
- Interactive Swagger docs: `http://127.0.0.1:8000/docs`

### 2. Start the Streamlit Frontend (in a new terminal)
```bash
streamlit run frontend/app.py
```
Open the local URL shown in your terminal (typically `http://localhost:8501`), upload a clinical `.xlsx` file and a chest X-ray image, and click **Analyze**.

---

## 🔌 API Reference

### `GET /`
Health check endpoint.
```json
{
  "message": "Pneumonia detection API is running!"
}
```

### `POST /analyze/`
Accepts multipart form data with two files:
- `clinical_file`: Patient clinical data (`.xlsx`)
- `xray_image`: Chest X-ray image (`.jpg`, `.jpeg`, `.png`)

**Sample Response:**
```json
{
  "final_diagnosis": "Pneumonia Detected",
  "clinical_summary": {
    "agent": "Clinical Agent",
    "pneumonia_risk": 82.45,
    "message": "Risk predicted using ML model"
  },
  "xray_summary": {
    "agent": "X-ray Agent",
    "prediction": "Pneumonia",
    "confidence": 0.94
  }
}
```

---

## ⚠️ Disclaimer

This project is intended for **educational and research purposes only**. It is not a certified medical device and should not be used for real-world clinical diagnosis or treatment decisions.
