# Cotton Leaf Disease Detection System

<img width="1221" height="1280" alt="WhatsApp Image 2026-12-16 at 11 00 51 PM" src="https://github.com/user-attachments/assets/42a8bb87-bb34-40a1-8be5-f124e82879ac" />


A complete AI-powered Deep Learning Cotton Leaf Disease Detection web application with a Convolutional Neural Network (CNN) backend built with TensorFlow/Keras, Flask REST API, SQLite database, and an interactive agricultural diagnostic frontend.

---

## 1. Project Overview & Architecture

- **Frontend:** HTML5, Modern Vanilla CSS, JavaScript (Fetch API, Canvas API, MediaDevices Camera Stream).
- **Backend:** Python, Flask, Flask-CORS, Werkzeug.
- **Deep Learning / CNN:** TensorFlow 2.x, Keras, Pillow, NumPy, Scikit-learn.
- **Database:** SQLite with salted PBKDF2 password hashing (`backend/database/app.db`).
- **Target Diseases Supported (8 Classes):**
  1. `Healthy Leaf` (Disease-free foliage)
  2. `Areolate Mildew` (*Ramularia areola*)
  3. `Bacterial Blight` (*Xanthomonas citri pv. malvacearum*)
  4. `Brown Spot` (*Cercospora gossypina* / *Alternaria alternata*)
  5. `Curl Virus` (*Cotton Leaf Curl Begomovirus*, vector: Whitefly)
  6. `Fusarium Wilt` (*Fusarium oxysporum f. sp. vasinfectum*)
  7. `Target Spot` (*Corynespora cassiicola*)
  8. `Verticillium Wilt` (*Verticillium dahliae*)

---

## 2. Prerequisites & Environment Setup

This project uses Python 3.10–3.13 (recommended: Python 3.13 64-bit on Windows).

### Step 1: Open Terminal (PowerShell or Command Prompt)
Navigate to the project root directory:
```powershell
cd "c:\Users\Nitin\OneDrive\Desktop\cotton disease"
```

### Step 2: Create Virtual Environment
```powershell
py -3.13 -m venv .venv
```
*(Or use `python -m venv .venv` if Python 3.13 is your default).*

### Step 3: Activate Virtual Environment on Windows
In PowerShell:
```powershell
.\.venv\Scripts\Activate.ps1
```
*(If PowerShell restricts scripts, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first).*

In Command Prompt (cmd.exe):
```cmd
.venv\Scripts\activate.bat
```

### Step 4: Install Dependencies
```powershell
pip install -r requirements.txt
```
The required packages include:
- `Flask>=3.0.0`
- `Flask-Cors>=4.0.0`
- `tensorflow>=2.16.0`
- `numpy>=1.26.0`
- `Pillow>=10.0.0`
- `scikit-learn>=1.4.0`
- `werkzeug>=3.0.0`

---

## 3. Dataset Setup

Place your real cotton leaf dataset into `backend/dataset/`:

```
backend/
└── dataset/
    ├── train/
    │   ├── Areolate Mildew/
    │   ├── Bacterial Blight/
    │   ├── Brown Spot/
    │   ├── Curl Virus/
    │   ├── Fusarium Wilt/
    │   ├── Healthy Leaf/
    │   ├── Target Spot/
    │   └── Verticillium Wilt/
    ├── validation/
    │   ├── Areolate Mildew/
    │   ├── Bacterial Blight/
    │   ├── Brown Spot/
    │   ├── Curl Virus/
    │   ├── Fusarium Wilt/
    │   ├── Healthy Leaf/
    │   ├── Target Spot/
    │   └── Verticillium Wilt/
    └── test/
        ├── Areolate Mildew/
        ├── Bacterial Blight/
        ├── Brown Spot/
        ├── Curl Virus/
        ├── Fusarium Wilt/
        ├── Healthy Leaf/
        ├── Target Spot/
        └── Verticillium Wilt/
```

> **Note on Datasets:**
> - Supported image extensions: `.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp`.
> - If `validation/` is left empty, the training pipeline automatically creates an internal 20% validation split from `train/`.
> - The training script automatically discovers all subdirectories inside `train/`, so if your dataset contains custom classes, they will be registered dynamically.

---

## 4. How to Train the CNN Model

Once images are placed in `backend/dataset/train/`:

### Option A: Using the Windows Batch File
Double-click or run:
```cmd
start_training.bat
```

### Option B: Using the Command Line
```powershell
cd backend
python training/train_model.py --epochs 25 --batch-size 32 --lr 0.0005
```

The script will:
1. Detect and display all dataset class folders.
2. Load and augment images (random rotation, flips, zoom, contrast).
3. Build the 4-stage Conv2D + BatchNormalization + Dropout + GlobalAveragePooling CNN.
4. Train with `EarlyStopping`, `ReduceLROnPlateau`, and `ModelCheckpoint`.
5. Save the trained model to:
   - `backend/model/cotton_cnn.keras`
6. Save class mappings to:
   - `backend/model/class_names.json`
7. Save full loss/accuracy epoch curves to:
   - `backend/model/training_history.json`

---

## 5. How to Evaluate the Trained CNN

To evaluate the model's test performance against unobserved images:

```powershell
cd backend
python training/evaluate_model.py
```

This generates:
- Overall Test Accuracy
- Per-class Precision, Recall, and F1-Score
- Confusion Matrix
- Comprehensive evaluation metrics saved to `backend/model/evaluation_report.json`

---

## 6. How to Start the Flask Backend

### Option A: Using the Windows Batch File
Double-click or run:
```cmd
start_backend.bat
```

### Option B: Using the Command Line
```powershell
cd backend
python app.py
```

The Flask server will start on:
`http://127.0.0.1:5000`

Verify server health by opening in your browser:
`http://127.0.0.1:5000/api/health`

---

## 7. How to Start the Frontend

Open a new terminal window:
```powershell
.\start_website.bat
```
This runs a local HTTP server on port 8000 and opens `http://localhost:8000/index.html`.

---

## 8. End-to-End User Flow & Testing

1. **Farmer Login:**
   - Navigate to `http://localhost:8000/farmer-login.html`.
   - Click **Quick Fill Demo Credentials** (`9823456789` / `farmer@123`) or enter registered credentials.
   - Click **Login to Dashboard**.

2. **Dashboard Overview:**
   - Real KPI cards (**Total Predictions**, **Healthy Leaves**, **Diseased Leaves**, **Recent Detection**) load dynamically from the SQLite database via `GET /api/dashboard/stats`.

3. **Upload Real Cotton Leaf Image:**
   - Go to `http://localhost:8000/detect.html`.
   - Drag & drop or browse a real cotton leaf image (`.jpg`, `.jpeg`, `.png`, `.webp`).
   - Click **Analyze Leaf Diagnosis**.
   - The image is transmitted via `POST /api/predict` as `multipart/form-data`.
   - The backend validates file integrity, passes the preprocessed 224x224 RGB tensor to the CNN, calculates class probabilities and confidence score, queries agronomic advisories, and stores the record in SQLite.
   - The browser automatically navigates to `result.html` showing the diagnosis, confidence, and treatment guidelines.

4. **Camera Capture (Take Photo):**
   - Click the **Live Camera Scan** tab on `detect.html`.
   - Allow camera permissions in your browser.
   - Point your camera at a cotton leaf and click **Capture Photo**.
   - The frame is captured as a high-resolution JPEG Blob and submitted to `POST /api/predict`.

5. **Scan History:**
   - Visit `http://localhost:8000/history.html`.
   - View all past scans fetched from SQLite (`GET /api/history`).
   - Filter by disease or severity, view full diagnostic reports, or delete records (`DELETE /api/prediction/<id>`).

---

## 9. Backend REST API Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Service status, TensorFlow version, model load status, detected classes |
| `GET` | `/api/model/info` | Architecture specifications, input shape, evaluation metrics |
| `POST` | `/api/register` | Farmer account registration (hashes password with PBKDF2) |
| `POST` | `/api/login` | Farmer authentication |
| `POST` | `/api/logout` | Session logout |
| `GET` | `/api/profile` | Get active farmer profile |
| `PUT` | `/api/profile` | Update farmer profile details |
| `POST` | `/api/predict` | Real CNN disease prediction (`image` form-data) |
| `GET` | `/api/history` | List scan history from SQLite |
| `GET` | `/api/prediction/<id>` | Fetch specific scan record by ID or scan code |
| `DELETE` | `/api/prediction/<id>` | Delete scan record from SQLite |
| `GET` | `/api/dashboard/stats` | Dynamic KPI calculations (total, healthy, diseased, recent) |
| `GET` | `/api/diseases` | All disease descriptions and treatment guidelines |
| `GET` | `/api/disease/<name>` | Single disease agronomic information |

---

## 10. Troubleshooting

- **Error: "Dataset is required before real CNN prediction can work" or "No trained CNN model is available yet"**
  - Place your cotton leaf images into `backend/dataset/train/<Class_Name>/`.
  - Run `start_training.bat` or `python backend/training/train_model.py`.
- **CORS or Network Connection Errors:**
  - Verify that the Flask backend is running on `http://127.0.0.1:5000`.
  - Ensure `flask-cors` is installed (`pip install flask-cors`).
- **Low Confidence Warning:**
  - If confidence is below the threshold (default: 60%), the system returns an advisory advising the farmer to take a clearer, sharper photo. This threshold is configurable in `backend/config.py` via `CONFIDENCE_THRESHOLD`.
- **Severity Note:**
  - Disease classification identifies the pathogen; severity requires lesion pixel segmentation (decoupled in `backend/services/severity.py`). In the absence of a lesion mask model, severity returns `"Not available"` to preserve scientific integrity.
