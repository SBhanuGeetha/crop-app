import warnings
warnings.filterwarnings("ignore", category=UserWarning)
import streamlit as st
import numpy as np
import joblib

# --------- Load model & encoders ----------
model = joblib.load("crop_model.pkl")
scaler = joblib.load("scaler.pkl")
label_encoder = joblib.load("label_encoder.pkl")  # trained in your notebook [file:81]

st.set_page_config(
    page_title="Smart Crop Recommendation",
    page_icon="🌾",
    layout="wide"
)

# ---------- Language selection & translations ----------
LANGUAGES = {
    "English": "en",
    "తెలుగు (Telugu)": "te",
    "हिन्दी (Hindi)": "hi",
    "தமிழ் (Tamil)": "ta"
}

lang_name = st.sidebar.selectbox(
    "Language / భాష / भाषा / மொழி",
    list(LANGUAGES.keys())
)
lang = LANGUAGES[lang_name]

def T(key):
    texts = {
        "title": {
            "en": "Smart Crop Recommendation System",
            "te": "స్మార్ట్ పంట సిఫార్సు వ్యవస్థ",
            "hi": "स्मार्ट फसल अनुशंसा प्रणाली",
            "ta": "ஸ்மார்ட் பயிர் பரிந்துரை அமைப்பு"
        },
        "subtitle": {
            "en": "Helps farmers choose a suitable crop using soil and weather conditions.",
            "te": "నేల మరియు వాతావరణ పరిస్థితులను ఆధారంగా రైతులకు సరైన పంటను సూచిస్తుంది.",
            "hi": "मिट्टी और मौसम के आधार पर उपयुक्त फसल चुनने में किसानों की मदद करती है.",
            "ta": "மண் மற்றும் வானிலை நிலையை வைத்து விவசாயிக்கு பொருத்தமான பயிரை தேர்வு செய்ய உதவுகிறது."
        },
        "info": {
            "en": "Enter values from soil test and local weather; the system will suggest a crop.",
            "te": "మట్టి పరీక్ష మరియు స్థానిక వాతావరణం నుండి వచ్చిన విలువలను నమోదు చేయండి; వ్యవస్థ పంటను సూచిస్తుంది.",
            "hi": "मिट्टी जाँच और स्थानीय मौसम से मिले मान दर्ज करें; प्रणाली फसल की सलाह देगी.",
            "ta": "மண் பரிசோதனை மற்றும் உள்ளூர் வானிலைக் கூறுகளை உள்ளிடவும்; அமைப்பு பயிரை பரிந்துரைக்கும்."
        },
        "nitrogen": {
            "en": "Nitrogen (N)",
            "te": "నైట్రోజన్ (N)",
            "hi": "नाइट्रोजन (N)",
            "ta": "நைட்ரஜன் (N)"
        },
        "phosphorus": {
            "en": "Phosphorus (P)",
            "te": "ఫాస్ఫరస్ (P)",
            "hi": "फास्फोरस (P)",
            "ta": "பாஸ்பரஸ் (P)"
        },
        "potassium": {
            "en": "Potassium (K)",
            "te": "పొటాషియం (K)",
            "hi": "पोटैशियम (K)",
            "ta": "பொட்டாசியம் (K)"
        },
        "temperature": {
            "en": "Temperature (°C)",
            "te": "ఉష్ణోగ్రత (°C)",
            "hi": "तापमान (°C)",
            "ta": "வெப்பநிலை (°C)"
        },
        "humidity": {
            "en": "Humidity (%)",
            "te": "తేమ (%)",
            "hi": "आर्द्रता (%)",
            "ta": "ஈரப்பதம் (%)"
        },
        "ph": {
            "en": "Soil pH",
            "te": "మట్టి pH",
            "hi": "मिट्टी pH",
            "ta": "மண் pH"
        },
        "rainfall": {
            "en": "Rainfall (mm)",
            "te": "వర్షపాతం (mm)",
            "hi": "वर्षा (mm)",
            "ta": "மழைவீழ்ச்சி (mm)"
        },
        "button": {
            "en": "🌱 Predict Recommended Crop",
            "te": "🌱 సిఫార్సు చేసిన పంటను చూపు",
            "hi": "🌱 अनुशंसित फसल बताएं",
            "ta": "🌱 பரிந்துரைக்கப்பட்ட பயிரை காட்டு"
        },
        "heading_result": {
            "en": "Recommended Crop",
            "te": "సిఫార్సు చేసిన పంట",
            "hi": "अनुशंसित फसल",
            "ta": "பரிந்துரைக்கப்பட்ட பயிர்"
        },
        "field_summary": {
            "en": "Field summary",
            "te": "పొలపు వివరాలు",
            "hi": "खेत का सारांश",
            "ta": "பயிர் நில விவரம்"
        },
        "tips_title": {
            "en": "Practical tips for this recommendation:",
            "te": "ఈ సిఫార్సు కోసం ఉపయోగకరమైన సూచనలు:",
            "hi": "इस अनुशंसा के लिए व्यावहारिक सुझाव:",
            "ta": "இந்த பரிந்துரைக்கு பயனுள்ள குறிப்புகள்:"
        },
        "conf_high": {
            "en": "High confidence: values lie within the range seen in the dataset.",
            "te": "అధిక నమ్మకం: విలువలు మా డేటాసెట్ పరిధిలోనే ఉన్నాయి.",
            "hi": "उच्च विश्वास: मान डेटासेट की सीमा के भीतर हैं.",
            "ta": "உயர் நம்பிக்கை: மதிப்புகள் தரவுத்தொகுப்பில் காணப்பட்ட வரம்புக்குள் உள்ளன."
        },
        "conf_low": {
            "en": "Uncertain: values are outside typical range. Please recheck measurements.",
            "te": "నిర్ధారణ తక్కువ: విలువలు సాధారణ పరిధికి బయట ఉన్నాయి. దయచేసి మళ్లీ తనిఖీ చేయండి.",
            "hi": "अनिश्चित: मान सामान्य सीमा से बाहर हैं. कृपया मापों की दोबारा जाँच करें.",
            "ta": "உறுதி குறைவு: மதிப்புகள் வழக்கமான வரம்புக்கு வெளியே உள்ளன. அளவீடுகளை மீண்டும் சரிபார்க்கவும்."
        }
    }
    return texts[key].get(lang, texts[key]["en"])

# --------- Background + styling with farming image ----------
st.markdown(
    """
    <style>
    html, body, [data-testid="stAppViewContainer"] {
        background: url("https://images.pexels.com/photos/158827/farmer-plowing-agriculture-tractor-158827.jpeg") no-repeat center fixed;
        background-size: cover;
    }

    .full-page {
        background: rgba(255, 255, 255, 0.92);
        padding: 30px 40px;
        border-radius: 20px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.25);
    }

    .stButton>button {
        background-color: #2e7d32;
        color: white;
        border-radius: 8px;
        height: 3rem;
        font-size: 1rem;
        border: none;
    }
    .stButton>button:hover {
        background-color: #1b5e20;
        color: #ffffff;
    }
    .result-card {
        background-color: #e8f5e9;
        padding: 20px;
        border-radius: 10px;
        border-left: 6px solid #2e7d32;
        margin-top: 10px;
    }
    .tips-card {
        background-color: #fffde7;
        padding: 16px;
        border-radius: 10px;
        border-left: 6px solid #f9a825;
        margin-top: 10px;
        font-size: 14px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# wrap main content card
st.markdown("<div class='full-page'>", unsafe_allow_html=True)

# --------- Sidebar (project info) ----------
st.sidebar.title("🌾 Project Info")
st.sidebar.markdown(
    """
**Crop Recommendation System**

Inputs:
- Soil N, P, K  
- Temperature, humidity  
- Soil pH and rainfall  

Deployed model: **Random Forest**.
"""
)

# --------- Title & explanation ----------
st.markdown(
    f"<h1 style='text-align:center; color:#1b5e20;'>{T('title')}</h1>",
    unsafe_allow_html=True,
)
st.markdown(
    f"<p style='text-align:center; color:#33691e;'>{T('subtitle')}</p>",
    unsafe_allow_html=True,
)
st.info(T("info"))
st.markdown("---")

# --------- Input layout ----------
col1, col2, col3 = st.columns(3)

with col1:
    N = st.number_input(T("nitrogen"),  min_value=0.0, max_value=200.0, value=50.0)
    P = st.number_input(T("phosphorus"),min_value=0.0, max_value=200.0, value=50.0)
with col2:
    K  = st.number_input(T("potassium"), min_value=0.0, max_value=200.0, value=50.0)
    ph = st.number_input(T("ph"),        min_value=0.0, max_value=14.0,  value=6.5)
with col3:
    temp     = st.number_input(T("temperature"), min_value=0.0, max_value=60.0,  value=25.0)
    humidity = st.number_input(T("humidity"),    min_value=0.0, max_value=100.0, value=60.0)

st.markdown("")
rainfall = st.slider(T("rainfall"), min_value=0, max_value=500, value=100, step=5)

st.markdown("")

# --------- Button ----------
clicked = st.button(T("button"), use_container_width=True)

# --------- Prediction + explanation ----------
if clicked:
    features = np.array([[N, P, K, temp, humidity, ph, rainfall]])
    encoded_pred = model.predict(features)[0]
    crop_name = label_encoder.inverse_transform([encoded_pred])[0]
    name = crop_name.lower()

    # multilingual crop display names
    native_names = {
        "rice": {
            "en": "Rice", "te": "బియ్యం", "hi": "धान", "ta": "அரிசி"
        },
        "paddy": {
            "en": "Paddy", "te": "వరి", "hi": "धान", "ta": "நெல்"
        },
        "wheat": {
            "en": "Wheat", "te": "గోధుమ", "hi": "गेहूं", "ta": "கோதுமை"
        },
        "maize": {
            "en": "Maize", "te": "మొక్కజొన్న", "hi": "मक्का", "ta": "சோளம்"
        },
        "corn": {
            "en": "Maize", "te": "మొక్కజొన్న", "hi": "मक्का", "ta": "சோளம்"
        },
        "cotton": {
            "en": "Cotton", "te": "పత్తి", "hi": "कपास", "ta": "பருத்தி"
        },
        "mango": {
            "en": "Mango", "te": "మామిడి", "hi": "आम", "ta": "மாம்பழம்"
        },
        "watermelon": {
            "en": "Watermelon", "te": "పుచ్చకాయ", "hi": "तरबूज", "ta": "தர்பூசணி"
        }
    }
    display_crop = native_names.get(name, {}).get(lang, crop_name)

    # color badge mapping
    crop_colors = {
        "rice": "#1b5e20",
        "paddy": "#1b5e20",
        "wheat": "#f9a825",
        "maize": "#ffb300",
        "corn": "#ffb300",
        "cotton": "#6d4c41",
        "mango": "#e67e22",
        "watermelon": "#ff5722"
    }
    badge_color = crop_colors.get(name, "#2e7d32")

    # description and tips (English text for now)
    if name in ["rice", "paddy"]:
        desc_en = "Good conditions for water‑intensive cereals like rice."
        tips = [
            "Ensure proper water availability or irrigation.",
            "Monitor standing water to avoid pest build‑up."
        ]
    elif name in ["wheat"]:
        desc_en = "Suitable for wheat with moderate temperature and rainfall."
        tips = [
            "Avoid very late sowing to reduce yield loss.",
            "Maintain balanced nitrogen for tillering."
        ]
    elif name in ["maize", "corn"]:
        desc_en = "Balanced profile for maize with proper nutrient levels."
        tips = [
            "Check for early weed control after sowing.",
            "Apply split nitrogen doses for better uptake."
        ]
    elif name in ["cotton"]:
        desc_en = "Warmer climate and soil profile support cotton cultivation."
        tips = [
            "Plan for pest monitoring (bollworm, whitefly).",
            "Prefer well‑drained fields to avoid waterlogging."
        ]
    elif name in ["mango"]:
        desc_en = "Soil and climate look favourable for mango orchards."
        tips = [
            "Consider long‑term orchard planning and spacing.",
            "Provide protection against strong winds in young plants."
        ]
    elif name in ["watermelon"]:
        desc_en = "Moist and warm conditions support watermelon cultivation."
        tips = [
            "Ensure regular irrigation during fruit development.",
            "Avoid waterlogging to reduce root diseases."
        ]
    else:
        desc_en = "Current soil and weather profile supports this crop."
        tips = [
            "Cross‑check with local agriculture officer.",
            "Adjust fertilizer plan based on crop nutrient needs."
        ]

    desc_text = desc_en

    # confidence message
    if temp < 10 or temp > 40 or ph < 4 or ph > 9:
        conf_text = T("conf_low")
    else:
        conf_text = T("conf_high")

    heading = T("heading_result")

    # result card with colored badge
    st.markdown(
        f"""
        <div class="result-card">
            <h3>
                {heading}:
                <span style="background-color:{badge_color}; color:white; padding:4px 10px; border-radius:12px;">
                    {display_crop}
                </span>
            </h3>
            <p>{desc_text}</p>
            <p style="font-size:14px; color:#2e7d32;">{conf_text}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # field summary
    st.markdown(
        f"""
        **{T('field_summary')}**

        - N = {N}, P = {P}, K = {K}  
        - Temperature = {temp} °C, Humidity = {humidity} %  
        - pH = {ph}, Rainfall = {rainfall} mm
        """
    )

    # tips card
    tips_html = "<ul>" + "".join([f"<li>{t}</li>" for t in tips]) + "</ul>"
    st.markdown(
        f"""
        <div class="tips-card">
            <b>{T('tips_title')}</b>
            {tips_html}
        </div>
        """,
        unsafe_allow_html=True,
    )

# close wrapper
st.markdown("</div>", unsafe_allow_html=True)
