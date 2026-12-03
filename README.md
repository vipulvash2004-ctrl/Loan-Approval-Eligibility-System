# Loan Approval Eligibility System (Group G03)

A supervised machine-learning mini project using a loan application CSV, SVM and Random Forest, model evaluation, and a Streamlit web app.

## What's included
- `data/train.csv` — **synthetic demo/dummy dataset** with the commonly used Loan Prediction columns. It is included so the project runs immediately. Replace it with your verified Kaggle/Analytics Vidhya training CSV for your final submission.
- `train_model.py` — data inspection, train/test split, preprocessing, model training, evaluation, and artifact creation.
- `app.py` — Streamlit eligibility demonstration.
- `requirements.txt` — Python packages.
- `models/` and `outputs/` — generated after training.

## 1. Run on Windows (VS Code)
Open this folder in VS Code, then run in Terminal:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python train_model.py --data data/train.csv
streamlit run app.py
```

If PowerShell blocks activation, use:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train_model.py --data data/train.csv
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Streamlit normally opens at http://localhost:8501.

## 2. Use your real dataset
Download the training CSV from the exact Kaggle/Analytics Vidhya dataset version approved by your instructor. Replace `data/train.csv` (keep a backup first). The target should be `Loan_Status`, `loan_status`, `target`, or `Target`. If your target column has another name, edit `find_target()` in `train_model.py`.

Then rerun training. Do not report dummy-data metrics as real project results.

## 3. GitHub
1. Create a new public or private GitHub repository.
2. Upload/commit this complete project folder.
3. Ensure the trained `models/loan_eligibility_model.joblib` and `models/metadata.json` files are included after running training.
4. Do not upload `.venv/`, cache folders, or private applicant data.

Suggested commands:

```bash
git init
git add .
git commit -m "Initial loan approval ML project"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
git push -u origin main
```

## 4. Deploy with Streamlit Community Cloud
1. Sign in to Streamlit Community Cloud using GitHub.
2. Create an app and select your repository, branch (`main`) and main file (`app.py`).
3. Deploy. Check that the model and metadata files exist in the repository.
4. Test the public URL with sample data.

## Project workflow
CSV -> inspect/clean -> train/test split -> imputation/encoding/scaling -> SVM + Random Forest -> Precision/Recall/F1 + confusion matrix -> save best pipeline -> Streamlit app.

## Important notes
- The included CSV is synthetic dummy data for testing the complete code path; it is not an official dataset.
- Metrics depend on the dataset and split. Use the values actually generated in `outputs/model_comparison.csv`.
- The app is for academic demonstration only, not actual lending decisions.
- Do not enter real confidential applicant data.

## Team responsibilities (from the project brief)
- Member 1: dataset, data cleaning and EDA.
- Member 2: model training and evaluation.
- Member 3: Streamlit app, GitHub and deployment.
