---
title: AI Skin Lesion Classifier
emoji: 🩺
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
short_description: ResNet50 + patient metadata fusion model (HAM10000, 7 classes)
---

# AI Skin Lesion Classifier

Upload a skin lesion photo with age, sex and location. The model (ResNet50 image branch fused with a metadata branch, trained on HAM10000) predicts one of 7 conditions, shows a Grad-CAM heatmap and builds a PDF report.

For education and research only, not a medical diagnosis.

Run locally: `pip install -r requirements.txt && streamlit run app.py`
