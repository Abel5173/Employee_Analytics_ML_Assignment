# Streamlit Community Cloud Deployment Checklist

Use this checklist before sharing the app URL with your teacher.

## 1) Required Files

- `streamlit_app.py`
- `requirements.txt`
- `runtime.txt`
- `models/random_forest_attrition.pkl`

## 2) Local Smoke Test

From project root:

```bash
source .venv/bin/activate
streamlit run streamlit_app.py
```

Open the local URL (usually `http://localhost:8501`) and run at least one prediction.

## 3) Push to GitHub

```bash
git add .
git commit -m "Prepare Streamlit cloud deployment"
git push -u origin main
```

## 4) Deploy on Streamlit Community Cloud

1. Go to [https://share.streamlit.io/](https://share.streamlit.io/)
2. Click **New app**
3. Select your repo and branch
4. Set **Main file path** to `streamlit_app.py`
5. Click **Deploy**

## 5) Share

- Copy the deployed public URL.
- Share the URL in your report/presentation for testing.
