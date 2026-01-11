# Streamlit Cancer Detection

Local Streamlit app for BUSI ultrasound images. The app runs a segmentation model
and a classification model, shows the predicted mask and class, and lets a user
correct both to build a clean feedback dataset.

## What the app does

- Upload a BUSI ultrasound image (jpg/png).
- Optional square crop to focus the region of interest (keeps model ratio).
- Segmentation prediction (lesion vs background).
- Classification prediction (benign / malignant / normal) with confidence.
- Feedback capture: draw a corrected mask and confirm or correct the class.
- Saves feedback locally for later re-training.

## Run locally

1. Create a virtual environment and install dependencies:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

2. Ensure the exported models and metadata are in `exports_streamlit/`:

- `segmentation_attention_unet.keras`
- `classification_image_only.keras`
- `metadata.json`

3. Run the app:

```bash
streamlit run streamlit_app.py
```

## Feedback storage

Feedback is saved to `exports_streamlit/user_feedback/`:

- Original image
- Predicted mask
- Corrected mask
- CSV log with prediction + user corrections

## Notes

- Models expect square inputs (default 256x256; read from `metadata.json`).
- This project is for research/educational use only.
