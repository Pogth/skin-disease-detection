import streamlit as st
import torch
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import pandas as pd
import torch.nn.functional as F
import cv2
import io
import os
from datetime import datetime
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
from reportlab.platypus import Image as RLImage
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from model import FusionModel

# --------------------------------
# 1. Configuration & Constants
# --------------------------------
st.set_page_config(
    page_title="Skin Lesion Classifier",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="auto"
)

CLASSES = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']

CLASS_NAMES = {
    'akiec': 'Actinic Keratoses',
    'bcc':   'Basal Cell Carcinoma',
    'bkl':   'Benign Keratosis-like Lesions',
    'df':    'Dermatofibroma',
    'mel':   'Melanoma',
    'nv':    'Melanocytic Nevi',
    'vasc':  'Vascular Lesions'
}

HIGH_RISK_CLASSES = {'mel', 'bcc', 'akiec'}

CLASS_INFO = {
    'akiec': "A rough, scaly patch on the skin caused by years of sun exposure. It can sometimes turn into skin cancer if untreated.",
    'bcc':   "The most common type of skin cancer. It grows slowly and rarely spreads, but needs treatment.",
    'bkl':   "A non-cancerous skin growth that looks like a wart or mole. It is completely harmless.",
    'df':    "A small, harmless bump under the skin, usually on the legs. It is benign (not cancer).",
    'mel':   "The most dangerous form of skin cancer. Early detection is critical for survival.",
    'nv':    "A common mole. Usually harmless, but should be monitored for changes over time.",
    'vasc':  "Lesions related to blood vessels in the skin. Usually benign but should be checked by a doctor."
}

AGE_MEAN = 51.86
AGE_STD  = 16.96

# --------------------------------
# 1b. Session State — History
# --------------------------------
# st.session_state is like a memory box that survives page reruns.
# We store a list of dicts, one per prediction made this session.
if 'history' not in st.session_state:
    st.session_state['history'] = []

# --------------------------------
# 2. Styling (theme colours are in .streamlit/config.toml)
# --------------------------------
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "styles.css"), encoding="utf-8") as _f:
    st.markdown(f"<style>{_f.read()}</style>", unsafe_allow_html=True)

# --------------------------------
# 3. Helper Functions
# --------------------------------

@st.cache_resource
def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FusionModel(num_meta_features=19, num_classes=7)
    try:
        # Resolve next to this file so the app works from any working directory
        model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "best_fusion_model_finetuned.pth")
        state_dict = torch.load(model_path, map_location=device, weights_only=True)
        model.load_state_dict(state_dict)
    except FileNotFoundError:
        st.error("Model file 'best_fusion_model_finetuned.pth' not found.")
        return None, device
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, device
    model.to(device)
    model.eval()
    return model, device


def preprocess_metadata(age, sex, localization):
    norm_age = (age - AGE_MEAN) / AGE_STD
    features = {
        'age': norm_age,
        'sex_female': 0, 'sex_male': 0, 'sex_unknown': 0,
        'localization_abdomen': 0, 'localization_acral': 0, 'localization_back': 0,
        'localization_chest': 0, 'localization_ear': 0, 'localization_face': 0,
        'localization_foot': 0, 'localization_genital': 0, 'localization_hand': 0,
        'localization_lower extremity': 0, 'localization_neck': 0, 'localization_scalp': 0,
        'localization_trunk': 0, 'localization_unknown': 0, 'localization_upper extremity': 0
    }
    if f'sex_{sex}' in features:
        features[f'sex_{sex}'] = 1
    else:
        features['sex_unknown'] = 1
    if f'localization_{localization}' in features:
        features[f'localization_{localization}'] = 1
    else:
        features['localization_unknown'] = 1

    final_vector = [features['age']]
    sex_cols = sorted([k for k in features if k.startswith('sex_')])
    final_vector.extend([features[k] for k in sex_cols])
    loc_cols = sorted([k for k in features if k.startswith('localization_')])
    final_vector.extend([features[k] for k in loc_cols])
    return torch.tensor(final_vector, dtype=torch.float32)


def preprocess_image(image):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])
    return transform(image).unsqueeze(0)


def get_risk_level(class_code):
    return class_code in HIGH_RISK_CLASSES


def generate_gradcam(model, img_tensor, meta_tensor, target_class_idx, device):
    activations = {}
    gradients   = {}

    def save_activation(module, input, output):
        activations['layer4'] = output.detach()

    def save_gradient(module, input, output):
        output.register_hook(lambda grad: gradients.update({'layer4': grad.detach()}))

    target_layer = model.cnn.layer4
    fwd_hook     = target_layer.register_forward_hook(save_activation)
    bwd_hook     = target_layer.register_forward_hook(save_gradient)

    model.zero_grad()
    output = model(img_tensor.to(device), meta_tensor.to(device))

    one_hot = torch.zeros_like(output)
    one_hot[0][target_class_idx] = 1
    output.backward(gradient=one_hot)

    act  = activations['layer4']
    grad = gradients.get('layer4', activations['layer4'])

    weights = grad.mean(dim=[2, 3], keepdim=True)
    cam     = (weights * act).sum(dim=1, keepdim=True)
    cam     = F.relu(cam)

    cam = cam.squeeze().cpu().numpy()
    cam = cv2.resize(cam, (224, 224))
    cam = cam - cam.min()
    if cam.max() > 0:
        cam = cam / cam.max()
    cam = (cam * 255).astype(np.uint8)

    heatmap = cv2.applyColorMap(cam, cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    original_np = np.array(image.resize((224, 224))).astype(np.float32)
    overlay     = (0.6 * original_np + 0.4 * heatmap.astype(np.float32)).clip(0, 255).astype(np.uint8)

    fwd_hook.remove()
    bwd_hook.remove()

    return Image.fromarray(overlay), Image.fromarray(heatmap)


# ============================================================
# PDF REPORT GENERATOR
# ============================================================
def pil_image_to_reportlab(pil_img, width_cm, height_cm):
    """
    Converts a PIL image into a ReportLab Image object.
    We save it to a bytes buffer in memory (no file on disk needed).
    """
    buf = io.BytesIO()
    pil_img.save(buf, format='PNG')
    buf.seek(0)
    return RLImage(buf, width=width_cm * cm, height=height_cm * cm)


def generate_pdf_report(
    patient_age, patient_sex, patient_localization,
    top1_class, top1_conf, is_high_risk,
    sorted_indices, probabilities,
    original_image, gradcam_overlay
):
    """
    Builds a professional PDF report and returns it as bytes.
    The bytes can then be downloaded directly from Streamlit.
    """

    # --- Buffer: we build the PDF in memory, not on disk ---
    buffer = io.BytesIO()

    # --- Page setup ---
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=2 * cm,
        leftMargin=2 * cm,
        topMargin=2 * cm,
        bottomMargin=2 * cm
    )

    # --- Define custom styles ---
    styles = getSampleStyleSheet()

    style_title = ParagraphStyle(
        'ReportTitle',
        parent=styles['Title'],
        fontSize=22,
        textColor=colors.HexColor('#1a237e'),
        spaceAfter=6,
        alignment=TA_CENTER,
        fontName='Helvetica-Bold'
    )
    style_subtitle = ParagraphStyle(
        'ReportSubtitle',
        parent=styles['Normal'],
        fontSize=11,
        textColor=colors.HexColor('#455a64'),
        spaceAfter=4,
        alignment=TA_CENTER
    )
    style_section = ParagraphStyle(
        'SectionHeader',
        parent=styles['Heading2'],
        fontSize=13,
        textColor=colors.HexColor('#0d47a1'),
        spaceBefore=16,
        spaceAfter=8,
        fontName='Helvetica-Bold',
        borderPad=4
    )
    style_body = ParagraphStyle(
        'BodyText',
        parent=styles['Normal'],
        fontSize=10,
        textColor=colors.HexColor('#263238'),
        spaceAfter=4,
        leading=16
    )
    style_disclaimer = ParagraphStyle(
        'Disclaimer',
        parent=styles['Normal'],
        fontSize=8,
        textColor=colors.HexColor('#b71c1c'),
        spaceAfter=4,
        leading=13,
        alignment=TA_CENTER
    )

    # ---- Start building the story (list of elements) ----
    story = []

    # ======================
    # HEADER
    # ======================
    story.append(Paragraph("AI Skin Lesion Analysis Report", style_title))
    story.append(Paragraph("Powered by ResNet50 + Metadata Fusion Deep Learning Model", style_subtitle))
    story.append(Paragraph(
        f"Report Generated: {datetime.now().strftime('%d %B %Y, %I:%M %p')}",
        style_subtitle
    ))
    story.append(HRFlowable(width="100%", thickness=2, color=colors.HexColor('#1565c0'), spaceAfter=12))

    # ======================
    # PATIENT INFORMATION
    # ======================
    story.append(Paragraph("Patient Information", style_section))

    patient_data = [
        ['Field', 'Value'],
        ['Age', str(patient_age) + ' years'],
        ['Sex', patient_sex.capitalize()],
        ['Lesion Location', patient_localization.capitalize()],
    ]

    patient_table = Table(patient_data, colWidths=[5 * cm, 10 * cm])
    patient_table.setStyle(TableStyle([
        ('BACKGROUND',  (0, 0), (-1, 0), colors.HexColor('#1565c0')),
        ('TEXTCOLOR',   (0, 0), (-1, 0), colors.white),
        ('FONTNAME',    (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE',    (0, 0), (-1, 0), 11),
        ('BACKGROUND',  (0, 1), (-1, -1), colors.HexColor('#f5f5f5')),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.HexColor('#f5f5f5'), colors.white]),
        ('FONTNAME',    (0, 1), (0, -1), 'Helvetica-Bold'),
        ('FONTSIZE',    (0, 1), (-1, -1), 10),
        ('TEXTCOLOR',   (0, 1), (-1, -1), colors.HexColor('#263238')),
        ('GRID',        (0, 0), (-1, -1), 0.5, colors.HexColor('#cfd8dc')),
        ('ROWHEIGHT',   (0, 0), (-1, -1), 22),
        ('LEFTPADDING', (0, 0), (-1, -1), 10),
        ('VALIGN',      (0, 0), (-1, -1), 'MIDDLE'),
    ]))
    story.append(patient_table)

    # ======================
    # DIAGNOSIS RESULT
    # ======================
    story.append(Paragraph("Diagnosis Result", style_section))

    risk_label = "HIGH RISK - Malignant" if is_high_risk else "LOW RISK - Benign"
    risk_color = colors.HexColor('#b71c1c') if is_high_risk else colors.HexColor('#1b5e20')
    risk_bg    = colors.HexColor('#ffebee') if is_high_risk else colors.HexColor('#e8f5e9')

    diagnosis_data = [
        ['Field',             'Value'],
        ['Predicted Condition', CLASS_NAMES[top1_class]],
        ['Condition Code',    top1_class.upper()],
        ['Confidence Score',  f"{top1_conf:.2f}%"],
        ['Risk Level',        risk_label],
    ]

    diagnosis_table = Table(diagnosis_data, colWidths=[5 * cm, 10 * cm])
    diagnosis_table.setStyle(TableStyle([
        ('BACKGROUND',  (0, 0), (-1, 0), colors.HexColor('#1565c0')),
        ('TEXTCOLOR',   (0, 0), (-1, 0), colors.white),
        ('FONTNAME',    (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE',    (0, 0), (-1, 0), 11),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.HexColor('#f5f5f5'), colors.white]),
        ('FONTNAME',    (0, 1), (0, -1), 'Helvetica-Bold'),
        ('FONTSIZE',    (0, 1), (-1, -1), 10),
        ('TEXTCOLOR',   (0, 1), (-1, -1), colors.HexColor('#263238')),
        # Highlight risk level row (last row) specially
        ('BACKGROUND',  (0, 4), (-1, 4), risk_bg),
        ('TEXTCOLOR',   (1, 4), (1, 4), risk_color),
        ('FONTNAME',    (1, 4), (1, 4), 'Helvetica-Bold'),
        ('GRID',        (0, 0), (-1, -1), 0.5, colors.HexColor('#cfd8dc')),
        ('ROWHEIGHT',   (0, 0), (-1, -1), 22),
        ('LEFTPADDING', (0, 0), (-1, -1), 10),
        ('VALIGN',      (0, 0), (-1, -1), 'MIDDLE'),
    ]))
    story.append(diagnosis_table)

    # Description of condition
    story.append(Spacer(1, 8))
    story.append(Paragraph(
        f"<b>About this condition:</b> {CLASS_INFO[top1_class]}",
        style_body
    ))

    # ======================
    # TOP 3 PREDICTIONS
    # ======================
    story.append(Paragraph("Top 3 Predictions", style_section))

    top3_data = [['Rank', 'Condition', 'Code', 'Confidence', 'Risk Level']]
    rank_labels = ['1st', '2nd', '3rd']

    for i, idx in enumerate(sorted_indices[:3]):
        cls        = CLASSES[idx]
        conf       = probabilities[idx] * 100
        risk_text  = "High Risk" if get_risk_level(cls) else "Low Risk"
        top3_data.append([
            rank_labels[i],
            CLASS_NAMES[cls],
            cls.upper(),
            f"{conf:.2f}%",
            risk_text
        ])

    top3_table = Table(top3_data, colWidths=[1.5*cm, 6*cm, 1.8*cm, 2.5*cm, 2.5*cm])
    top3_table.setStyle(TableStyle([
        ('BACKGROUND',  (0, 0), (-1, 0), colors.HexColor('#1565c0')),
        ('TEXTCOLOR',   (0, 0), (-1, 0), colors.white),
        ('FONTNAME',    (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE',    (0, 0), (-1, 0), 10),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.HexColor('#e3f2fd'), colors.white, colors.HexColor('#f5f5f5')]),
        ('FONTSIZE',    (0, 1), (-1, -1), 9),
        ('TEXTCOLOR',   (0, 1), (-1, -1), colors.HexColor('#263238')),
        ('GRID',        (0, 0), (-1, -1), 0.5, colors.HexColor('#cfd8dc')),
        ('ROWHEIGHT',   (0, 0), (-1, -1), 20),
        ('LEFTPADDING', (0, 0), (-1, -1), 8),
        ('VALIGN',      (0, 0), (-1, -1), 'MIDDLE'),
        ('ALIGN',       (3, 0), (3, -1), 'CENTER'),
    ]))
    story.append(top3_table)

    # ======================
    # IMAGES SIDE BY SIDE
    # ======================
    story.append(Paragraph("Lesion Image & Grad-CAM Heatmap", style_section))
    story.append(Paragraph(
        "The left image is the original uploaded lesion. "
        "The right image is the Grad-CAM overlay showing where the AI focused "
        "during its analysis (red/yellow = high attention, blue = low attention).",
        style_body
    ))
    story.append(Spacer(1, 8))

    # Convert both PIL images to ReportLab images
    original_resized  = original_image.resize((224, 224))
    rl_original       = pil_image_to_reportlab(original_resized, 7, 7)
    rl_gradcam        = pil_image_to_reportlab(gradcam_overlay,  7, 7)

    # Put both images side by side in a table
    img_table = Table(
        [['Original Image', 'Grad-CAM Overlay'],
         [rl_original,       rl_gradcam]],
        colWidths=[8 * cm, 8 * cm]
    )
    img_table.setStyle(TableStyle([
        ('ALIGN',      (0, 0), (-1, -1), 'CENTER'),
        ('VALIGN',     (0, 0), (-1, -1), 'MIDDLE'),
        ('FONTNAME',   (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE',   (0, 0), (-1, 0), 10),
        ('TEXTCOLOR',  (0, 0), (-1, 0), colors.HexColor('#1565c0')),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 6),
        ('TOPPADDING', (0, 1), (-1, 1), 4),
    ]))
    story.append(img_table)

    # ======================
    # ALL CLASS PROBABILITIES
    # ======================
    story.append(Paragraph("All Class Probabilities", style_section))

    prob_data = [['Condition', 'Code', 'Probability', 'Risk Level']]
    # Sort by probability descending for the table
    sorted_all = np.argsort(probabilities)[::-1]
    for idx in sorted_all:
        cls       = CLASSES[idx]
        conf      = probabilities[idx] * 100
        risk_text = "High Risk" if get_risk_level(cls) else "Low Risk"
        prob_data.append([CLASS_NAMES[cls], cls.upper(), f"{conf:.2f}%", risk_text])

    prob_table = Table(prob_data, colWidths=[7*cm, 2*cm, 3*cm, 2.5*cm])
    prob_table.setStyle(TableStyle([
        ('BACKGROUND',  (0, 0), (-1, 0), colors.HexColor('#1565c0')),
        ('TEXTCOLOR',   (0, 0), (-1, 0), colors.white),
        ('FONTNAME',    (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE',    (0, 0), (-1, 0), 10),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1),
         [colors.HexColor('#f5f5f5'), colors.white] * 4),
        ('FONTSIZE',    (0, 1), (-1, -1), 9),
        ('TEXTCOLOR',   (0, 1), (-1, -1), colors.HexColor('#263238')),
        ('GRID',        (0, 0), (-1, -1), 0.5, colors.HexColor('#cfd8dc')),
        ('ROWHEIGHT',   (0, 0), (-1, -1), 20),
        ('LEFTPADDING', (0, 0), (-1, -1), 8),
        ('VALIGN',      (0, 0), (-1, -1), 'MIDDLE'),
        ('ALIGN',       (2, 0), (2, -1), 'CENTER'),
    ]))
    story.append(prob_table)

    # ======================
    # DISCLAIMER
    # ======================
    story.append(Spacer(1, 20))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor('#b71c1c'), spaceAfter=8))
    story.append(Paragraph(
        "MEDICAL DISCLAIMER: This report is generated by an AI system for educational "
        "and research purposes only. It is NOT a substitute for professional medical advice, "
        "diagnosis, or treatment. Always consult a qualified dermatologist or healthcare "
        "provider for any medical concerns. The developers of this system assume no liability "
        "for clinical decisions made based on this output.",
        style_disclaimer
    ))
    story.append(Paragraph(
        "Model: ResNet50 + Metadata Fusion  |  Dataset: HAM10000  |  Overall Accuracy: 89%",
        style_disclaimer
    ))

    # --- Build the PDF ---
    doc.build(story)

    # Return the PDF as bytes
    buffer.seek(0)
    return buffer.read()


# --------------------------------
# 4. Sidebar
# --------------------------------
WARN_ICON = ('<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
             'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M10.29 3.86 1.82 18a2 2 0 0 0 '
             '1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/>'
             '<line x1="12" y1="17" x2="12.01" y2="17"/></svg>')


def notice(html, kind=""):
    st.markdown(f'<div class="notice {kind}">{WARN_ICON}<span>{html}</span></div>', unsafe_allow_html=True)


def risk_tag(high):
    return '<span class="tag danger">High risk</span>' if high else '<span class="tag success">Low risk</span>'


with st.sidebar:
    class_rows = "".join(
        f'<div class="cls-row"><span class="pill">{code.upper()}</span><span class="name">{CLASS_NAMES[code]}</span>'
        f'<span class="dot {"danger" if get_risk_level(code) else "success"}" aria-label="{"High" if get_risk_level(code) else "Low"} risk"></span></div>'
        for code in CLASSES
    )
    st.markdown(f"""
<div class="side-section first">
<div class="side-title">About</div>
<p class="side-text">A fusion model that combines a ResNet50 image network with patient metadata (age, sex, lesion location). Each analysis includes a Grad-CAM heatmap and a PDF report.</p>
</div>
<div class="side-section">
<div class="side-title">Classes</div>
{class_rows}
<div class="legend"><span><i class="dot danger"></i>High risk</span><span><i class="dot success"></i>Low risk</span></div>
</div>
<div class="side-section">
<div class="side-title">Model</div>
<div class="kv"><span class="k">Model</span><span class="v">ResNet50 + metadata fusion</span></div>
<div class="kv"><span class="k">Dataset</span><span class="v">HAM10000</span></div>
<div class="kv"><span class="k">Accuracy</span><span class="v">89%</span></div>
</div>
""", unsafe_allow_html=True)

    # ---- SESSION HISTORY ----
    history = st.session_state['history']
    if history:
        rows = "".join(
            f'<div class="hist-row"><div class="top"><span class="dot {"danger" if e["is_high_risk"] else "success"}"></span>'
            f'{e["condition"]}</div><div class="meta">{e["confidence"]:.1f}% · {e["localization"].capitalize()} · '
            f'Age {e["age"]} · {e["sex"].capitalize()} · {e["time"]}</div></div>'
            for e in reversed(history)
        )
    else:
        rows = '<p class="muted" style="margin:0">No analyses yet.</p>'
    st.markdown(f'<div class="side-section"><div class="side-title">History</div>{rows}</div>', unsafe_allow_html=True)
    if history and st.button("Clear history", width="stretch"):
        st.session_state['history'] = []
        st.rerun()

# --------------------------------
# 5. Main Header
# --------------------------------
st.markdown("""
<div role="heading" aria-level="1" class="page-title">Skin Lesion Classifier</div>
<p class="page-subtitle">Classifies dermoscopic images into 7 conditions using the image plus patient details.</p>
""", unsafe_allow_html=True)
notice("For education and research only. Not a substitute for professional medical advice; always consult a qualified dermatologist.")

# --------------------------------
# 6. Load Model
# --------------------------------
model, device = load_model()

# --------------------------------
# 7. Input Layout
# --------------------------------
if 'upload_n' not in st.session_state:
    st.session_state['upload_n'] = 0


def remove_upload():
    # A new widget key gives an empty uploader.
    st.session_state['upload_n'] += 1


col1, col2 = st.columns([1, 1])

with col1:
    with st.container(key="card_image"):
        st.markdown('<div class="card-title">Image</div>', unsafe_allow_html=True)
        with st.container(key="uploader"):
            uploaded_file = st.file_uploader(
                "Dermoscopic image of the lesion",
                type=["jpg", "jpeg", "png"],
                label_visibility="collapsed",
                key=f"upload_{st.session_state['upload_n']}",
            )
        if uploaded_file is not None:
            # Hide the dropzone while a file is loaded; the widget stays rendered so the file is kept.
            st.markdown('<style>.st-key-uploader{display:none}</style>', unsafe_allow_html=True)
            image = Image.open(uploaded_file).convert("RGB")
            with st.container(key="preview"):
                st.image(image, width="stretch")
            name_col, btn_col = st.columns([4, 1], vertical_alignment="center")
            name_col.markdown(f'<div class="file-name" title="{uploaded_file.name}">{uploaded_file.name}</div>', unsafe_allow_html=True)
            btn_col.button("Remove", type="tertiary", on_click=remove_upload)

with col2:
    with st.container(key="card_patient"):
        st.markdown("""
<div class="card-title">Patient details</div>
<p class="card-caption">Accurate details improve the prediction.</p>
""", unsafe_allow_html=True)
        age          = st.number_input("Age", min_value=0, max_value=120, value=30)
        sex          = st.selectbox("Sex", ["male", "female", "unknown"])
        localization = st.selectbox(
            "Lesion location",
            ["back", "lower extremity", "trunk", "upper extremity", "abdomen",
             "face", "chest", "foot", "neck", "scalp", "hand", "ear", "genital", "acral"]
        )
        predict_btn = st.button("Analyze lesion", type="primary", width="stretch",
                                disabled=uploaded_file is None)

# --------------------------------
# 8. Prediction + Grad-CAM + PDF
# --------------------------------
if predict_btn and uploaded_file is not None and model is not None:
    with st.spinner("Analyzing the lesion and building the heatmap..."):

        # --- Normal prediction ---
        img_tensor  = preprocess_image(image).to(device)
        meta_tensor = preprocess_metadata(age, sex, localization).unsqueeze(0).to(device)

        with torch.no_grad():
            outputs       = model(img_tensor, meta_tensor)
            probabilities = F.softmax(outputs, dim=1).cpu().numpy()[0]

        sorted_indices = np.argsort(probabilities)[::-1]
        top1_idx       = sorted_indices[0]
        top1_class     = CLASSES[top1_idx]
        top1_conf      = probabilities[top1_idx] * 100
        is_high_risk   = get_risk_level(top1_class)

        # --- Grad-CAM ---
        img_tensor_gc  = preprocess_image(image).to(device)
        meta_tensor_gc = preprocess_metadata(age, sex, localization).unsqueeze(0).to(device)

        try:
            gradcam_overlay, gradcam_heatmap = generate_gradcam(
                model, img_tensor_gc, meta_tensor_gc, top1_idx, device
            )
            gradcam_success = True
        except Exception as e:
            gradcam_success = False
            gradcam_error   = str(e)
            gradcam_overlay = image.resize((224, 224))  # fallback

        # --- Save to Session History (last 5) ---
        st.session_state['history'].append({
            'time':        datetime.now().strftime("%H:%M:%S"),
            'condition':   CLASS_NAMES[top1_class],
            'code':        top1_class,
            'confidence':  top1_conf,
            'is_high_risk': is_high_risk,
            'age':         age,
            'sex':         sex,
            'localization': localization,
        })
        if len(st.session_state['history']) > 5:
            st.session_state['history'].pop(0)

    # =====================
    # RESULT
    # =====================
    with st.container(key="card_result"):
        st.markdown(f"""
<div class="result-head">
<div><div class="result-name">{CLASS_NAMES[top1_class]}</div>
<div class="result-conf">{top1_conf:.1f}% confidence · {top1_class.upper()}</div></div>
{risk_tag(is_high_risk)}
</div>
<p class="body-text">{CLASS_INFO[top1_class]}</p>
""", unsafe_allow_html=True)

        if top1_conf < 60:
            notice("Low confidence: the model is not certain about this result. A dermatologist should review it.")
        if is_high_risk:
            notice("This lesion was flagged as possibly malignant. Please see a dermatologist soon; early detection matters.", "danger")

        bar_rows = "".join(
            f'<div class="bar-row{" top" if i == top1_idx else ""}"><span>{CLASS_NAMES[CLASSES[i]]}</span>'
            f'<div class="bar-track" aria-hidden="true"><div class="bar-fill" style="width:{probabilities[i] * 100:.1f}%"></div></div>'
            f'<span class="bar-pct">{probabilities[i] * 100:.1f}%</span></div>'
            for i in sorted_indices
        )
        st.markdown(f'<div class="card-title">All classes</div><div class="bars">{bar_rows}</div>', unsafe_allow_html=True)

    # =====================
    # GRAD-CAM
    # =====================
    with st.container(key="card_gradcam"):
        st.markdown("""
<div class="card-title">Attention heatmap</div>
<p class="card-caption">Grad-CAM shows where the model looked. Red and yellow mark the strongest focus, blue the weakest.</p>
""", unsafe_allow_html=True)
        if gradcam_success:
            gc1, gc2, gc3 = st.columns(3)
            for col, label, img in ((gc1, "Original", image.resize((224, 224))),
                                    (gc2, "Heatmap", gradcam_heatmap),
                                    (gc3, "Overlay", gradcam_overlay)):
                col.markdown(f'<div class="img-label">{label}</div>', unsafe_allow_html=True)
                col.image(img, width="stretch")
        else:
            notice(f"The heatmap could not be generated: {gradcam_error}")

    # =====================
    # PDF REPORT
    # =====================
    with st.spinner("Building the PDF report..."):
        pdf_bytes = generate_pdf_report(
            patient_age          = age,
            patient_sex          = sex,
            patient_localization = localization,
            top1_class           = top1_class,
            top1_conf            = top1_conf,
            is_high_risk         = is_high_risk,
            sorted_indices       = sorted_indices,
            probabilities        = probabilities,
            original_image       = image,
            gradcam_overlay      = gradcam_overlay
        )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename  = f"skin_analysis_{top1_class}_{timestamp}.pdf"

    with st.container(key="card_report"):
        st.markdown("""
<div class="card-title">Report</div>
<p class="card-caption">PDF with the patient details, result, all class probabilities, the image and its heatmap.</p>
""", unsafe_allow_html=True)
        st.download_button(
            label     = "Download PDF report",
            data      = pdf_bytes,
            file_name = filename,
            mime      = "application/pdf",
            type      = "primary",
        )
        st.markdown(f'<div class="muted">Saved as {filename}</div>', unsafe_allow_html=True)

    st.markdown('<p class="muted" style="margin:0">For education and research only. Not a medical diagnosis.</p>', unsafe_allow_html=True)
