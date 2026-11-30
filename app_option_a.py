import os
import re
import json
import hashlib
import html
from io import BytesIO
from typing import Any

import pandas as pd
import streamlit as st
from PIL import Image, ImageOps
from dotenv import load_dotenv
from google import genai
from google.genai import types


# =========================================================
# 1. PAGE SETUP + GEMINI CONFIGURATION
# =========================================================
st.set_page_config(
    page_title="Food Nutrition Studio",
    page_icon="🍑",
    layout="wide",
    initial_sidebar_state="collapsed",
)

load_dotenv()
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
API_KEY = os.getenv("GEMINI_API_KEY")


@st.cache_resource
def get_gemini_client(api_key: str):
    return genai.Client(api_key=api_key)


def get_client():
    if not API_KEY:
        raise RuntimeError(
            "Gemini API key was not found. Add GEMINI_API_KEY=your_key "
            "to the .env file beside app.py, then restart Streamlit."
        )
    return get_gemini_client(API_KEY)


# =========================================================
# 2. HELPERS
# =========================================================
def safe_number(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or pd.isna(value):
            return default
        number = float(value)
        if number < 0:
            return default
        return number
    except (TypeError, ValueError):
        return default


def extract_json(response_text: str) -> dict:
    if not response_text:
        raise ValueError("Gemini returned an empty response.")

    cleaned = response_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            raise ValueError("Gemini did not return valid JSON.")
        data = json.loads(match.group(0))

    if not isinstance(data, dict):
        raise ValueError("Gemini returned an unexpected response format.")
    return data


def clean_food_name(value: Any) -> str:
    name = str(value or "").strip()
    return name if name else "Unidentified food"


def food_icon(food_name: str) -> str:
    name = food_name.lower()
    icon_rules = [
        (("rice", "biryani", "pulao"), "🍚"),
        (("dosa", "pancake", "crepe"), "🥞"),
        (("idli",), "🍘"),
        (("burger", "hamburger", "cheeseburger"), "🍔"),
        (("pizza",), "🍕"),
        (("pasta", "noodle", "spaghetti", "macaroni"), "🍝"),
        (("chicken", "roast", "wings"), "🍗"),
        (("fish", "salmon", "prawn", "shrimp"), "🐟"),
        (("salad", "greens"), "🥗"),
        (("soup",), "🍲"),
        (("bread", "toast", "sandwich", "chapati", "roti", "naan"), "🥪"),
        (("cake", "brownie", "pastry"), "🍰"),
        (("ice cream", "gelato"), "🍨"),
        (("fries", "potato"), "🍟"),
        (("samosa", "spring roll"), "🥟"),
        (("fruit", "apple", "banana", "mango", "orange"), "🍓"),
        (("coffee",), "☕"),
        (("juice", "smoothie", "shake"), "🥤"),
    ]
    for keywords, icon in icon_rules:
        if any(word in name for word in keywords):
            return icon
    return "🍽️"


def category_label(value: Any) -> str:
    return str(value or "other").replace("_", " ").title()


# =========================================================
# 3. GEMINI: FOOD RECOGNITION + PORTION ESTIMATION
#    Preserves the existing Gemini-based project workflow.
# =========================================================
def estimate_food_portions(image: Image.Image) -> list[dict]:
    client = get_client()

    prompt = """
You are an expert food-image analysis assistant.

Inspect the supplied image carefully. Identify EVERY distinct visible food item.
The image may contain Indian or international cuisine, homemade food, restaurant
food, packaged food, fast food, desserts, snacks, or drinks.

Rules:
1. Identify foods as specifically as the image reasonably allows.
2. If multiple foods are visible, return each distinct food separately.
3. Estimate the edible portion weight in grams for each item.
4. Estimate the cooked/served weight, not the raw ingredient weight.
5. Do not count plates, bowls, cutlery, packaging, or decorations as food.
6. Do not count the same food twice.
7. If a food cannot be identified, use "Unidentified food".
8. Do not invent ingredients that cannot be seen.
9. Do not provide calories or nutrition in this step.
10. Return only valid JSON. No markdown and no explanation.

Required JSON format:
{
  "foods": [
    {
      "food_name": "Food name",
      "estimated_weight_g": 150
    }
  ]
}

If no food is visible, return:
{"foods": []}
"""

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=[prompt, image],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.2,
        ),
    )

    data = extract_json(response.text)
    foods = data.get("foods", [])

    if not isinstance(foods, list):
        raise ValueError("Gemini returned an unexpected food list.")

    cleaned = []
    for item in foods:
        if not isinstance(item, dict):
            continue
        cleaned.append({
            "food_name": clean_food_name(item.get("food_name")),
            "estimated_weight_g": max(
                1.0, safe_number(item.get("estimated_weight_g"), 100.0)
            ),
        })
    return cleaned


# =========================================================
# 4. GEMINI: NUTRITION ESTIMATION
# =========================================================
def estimate_nutrition(edited_food_df: pd.DataFrame) -> pd.DataFrame:
    client = get_client()

    food_records = []
    for _, row in edited_food_df.iterrows():
        food_records.append({
            "food_name": clean_food_name(row.get("food_name")),
            "weight_g": safe_number(row.get("weight_g"), 100.0),
        })

    if not food_records:
        raise ValueError("There are no valid food portions to calculate.")

    prompt = f"""
You are a food nutrition estimation assistant.

Estimate nutrition for the following foods using their names and user-confirmed
edible portion weights in grams.

Foods:
{json.dumps(food_records, ensure_ascii=False)}

For EACH food, estimate:
- food_name
- food_category: exactly one of regular, fast_food, fried_food, dessert, snack, other
- weight_g
- calories_kcal
- protein_g
- carbohydrates_g
- fat_g
- total_sugar_g
- added_sugar_g (number if reasonably estimable, otherwise null)

Important rules:
1. Return one result for every input food, in the same order.
2. Nutrition values must correspond to the supplied weight_g, not per 100 g.
3. Use typical prepared-food nutrition estimates. Account for common cooking
   methods and ingredients only when reasonably inferable from the food name.
4. Do not assume every item in a category is unhealthy.
5. Do not invent exact brands, recipes, or hidden ingredients.
6. Use non-negative numeric values for calories, protein, carbohydrates, fat,
   and total sugar. Use null for added_sugar_g if it cannot be reasonably estimated.
7. Return only valid JSON. No markdown or extra explanation.

Required JSON format:
{{
  "foods": [
    {{
      "food_name": "Food name",
      "food_category": "regular",
      "weight_g": 150,
      "calories_kcal": 250,
      "protein_g": 8,
      "carbohydrates_g": 35,
      "fat_g": 9,
      "total_sugar_g": 4,
      "added_sugar_g": null
    }}
  ]
}}
"""

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.2,
        ),
    )

    data = extract_json(response.text)
    foods = data.get("foods", [])

    if not isinstance(foods, list) or not foods:
        raise ValueError("Gemini did not return nutrition results.")

    allowed_categories = {
        "regular", "fast_food", "fried_food", "dessert", "snack", "other"
    }

    normalized = []
    for index, item in enumerate(foods):
        if not isinstance(item, dict):
            continue

        category = str(item.get("food_category", "other")).lower().strip()
        if category not in allowed_categories:
            category = "other"

        added_sugar = item.get("added_sugar_g")
        if added_sugar is not None:
            added_sugar = safe_number(added_sugar)

        # Use the user-edited input name and weight as the source of truth.
        source = food_records[index] if index < len(food_records) else {}
        normalized.append({
            "food_name": source.get("food_name", clean_food_name(item.get("food_name"))),
            "food_category": category,
            "weight_g": source.get("weight_g", safe_number(item.get("weight_g"))),
            "calories_kcal": safe_number(item.get("calories_kcal")),
            "protein_g": safe_number(item.get("protein_g")),
            "carbohydrates_g": safe_number(item.get("carbohydrates_g")),
            "fat_g": safe_number(item.get("fat_g")),
            "total_sugar_g": safe_number(item.get("total_sugar_g")),
            "added_sugar_g": added_sugar,
        })

    if len(normalized) != len(food_records):
        raise ValueError(
            "Gemini returned a different number of foods than supplied. "
            "Please try the nutrition calculation again."
        )

    return pd.DataFrame(normalized)


# =========================================================
# 5. SESSION STATE
# =========================================================
DEFAULTS = {
    "page": "Home",
    "image_hash": None,
    "uploaded_image": None,
    "recognized_foods": None,
    "nutrition_results": None,
}
for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


def go_to(page_name: str):
    st.session_state.page = page_name


# =========================================================
# 6. VISUAL DESIGN — HUMAN, WARM, EDITORIAL
# =========================================================
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@500;600;700&display=swap');

:root {
    --paper: #fff9f4;
    --paper-2: #fff3eb;
    --ink: #30232d;
    --muted: #796b72;
    --rose: #bd7077;
    --rose-dark: #9e5964;
    --peach: #efb69d;
    --lavender: #d9c9e5;
    --line: #efdfd7;
    --plum: #503747;
}
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp {
    background: #fffaf6;
    color: var(--ink);
}
[data-testid="stHeader"] { background: rgba(255,250,246,.92); }
.block-container { max-width: 1240px; padding-top: 1.3rem; padding-bottom: 3rem; }
footer { visibility: hidden; }
#MainMenu { visibility: hidden; }

.brand-row {
    display:flex; align-items:center; justify-content:space-between;
    padding: 5px 0 18px 0; border-bottom:1px solid #f0e3dc; margin-bottom:22px;
}
.brand-mark { font-family:'Playfair Display',serif; font-size:1.7rem; font-weight:700; color:var(--plum); }
.brand-sub { color:var(--muted); font-size:.77rem; letter-spacing:.3px; margin-top:-3px; }
.brand-pill {
    border-radius:30px; padding:8px 14px; background:#f9e7e1;
    color:#8e5961; font-size:.75rem; font-weight:700;
}
.hero-wrap {
    display:grid; grid-template-columns: .92fr 1.08fr; gap:30px;
    align-items:center; padding:24px 0 28px 0;
}
.kicker {
    color:#b16c70; text-transform:uppercase; letter-spacing:2.1px;
    font-size:.72rem; font-weight:700; margin-bottom:14px;
}
.hero-title {
    font-family:'Playfair Display',serif; font-size:clamp(2.5rem,5vw,4.35rem);
    line-height:1.04; letter-spacing:-1.3px; color:#332431; margin:0 0 18px 0;
}
.hero-title em { color:#bd7077; font-weight:500; }
.hero-copy { color:#776970; font-size:1.02rem; line-height:1.8; max-width:510px; }
.hero-note { color:#9a7b7e; font-family:'Playfair Display',serif; font-style:italic; margin-top:14px; }
.hero-photo-grid {
    display:grid; grid-template-columns:1fr 1fr; grid-template-rows:160px 160px;
    gap:12px; transform:rotate(.3deg);
}
.hero-photo {
    width:100%; height:100%; object-fit:cover; border-radius:20px;
    border:5px solid #fff; box-shadow:0 10px 26px rgba(81,52,55,.10);
}
.hero-photo.tall { grid-row:span 2; }
.feature-grid { display:grid; grid-template-columns:repeat(3,1fr); gap:15px; margin:18px 0 22px 0; }
.feature-card {
    background:#fff; border:1px solid var(--line); border-radius:18px;
    padding:21px 20px; min-height:140px; box-shadow:0 5px 16px rgba(73,48,48,.035);
}
.feature-icon { font-size:1.55rem; margin-bottom:12px; }
.feature-title { font-family:'Playfair Display',serif; font-size:1.18rem; color:#45313f; font-weight:600; }
.feature-copy { color:#84767c; font-size:.84rem; line-height:1.55; margin-top:5px; }
.section-kicker { color:#b4777a; font-size:.7rem; letter-spacing:2px; text-transform:uppercase; font-weight:700; }
.section-title {
    font-family:'Playfair Display',serif; font-size:2rem; color:#3c2c38;
    margin:3px 0 4px 0; font-weight:600;
}
.section-copy { color:#81737a; font-size:.9rem; margin-bottom:18px; }
.panel {
    background:#fff; border:1px solid var(--line); border-radius:20px;
    padding:20px 22px; box-shadow:0 6px 20px rgba(73,48,48,.035);
}
.soft-panel {
    background:linear-gradient(120deg,#fff1e9,#f8eff8);
    border:1px solid #f0e0df; border-radius:18px; padding:17px 19px;
    color:#796970; line-height:1.65; font-size:.87rem;
}
.food-result {
    background:#fff; border:1px solid #efdfd9; border-radius:18px;
    padding:18px 19px; margin:10px 0; box-shadow:0 5px 16px rgba(73,48,48,.035);
}
.food-heading { display:flex; align-items:center; gap:12px; }
.food-emoji {
    display:flex; align-items:center; justify-content:center; width:48px; height:48px;
    border-radius:15px; background:#fff0e9; font-size:1.55rem; flex-shrink:0;
}
.food-name { font-family:'Playfair Display',serif; color:#3c2d39; font-size:1.2rem; font-weight:600; }
.food-meta { color:#95858b; font-size:.77rem; margin-top:3px; }
.food-category {
    margin-left:auto; background:#f6edf4; color:#8e647d;
    padding:6px 10px; border-radius:20px; font-size:.68rem; font-weight:700;
}
.nutrient-line {
    display:flex; justify-content:space-between; gap:12px; align-items:center;
    border-bottom:1px solid #f3eae6; padding:9px 0; color:#76686e; font-size:.84rem;
}
.nutrient-line:last-child { border-bottom:0; }
.nutrient-line strong { color:#44333e; font-weight:700; }
.nutrient-dot { display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:8px; }
.donut {
    width:190px; height:190px; border-radius:50%; display:flex; align-items:center;
    justify-content:center; margin:10px auto 16px auto; position:relative;
}
.donut-hole {
    width:126px; height:126px; border-radius:50%; background:#fffaf6;
    display:flex; flex-direction:column; align-items:center; justify-content:center;
    box-shadow:inset 0 0 0 1px #f2e4de;
}
.donut-number { font-family:'Playfair Display',serif; font-size:1.85rem; color:#43313e; }
.donut-label { color:#9a888d; font-size:.68rem; text-transform:uppercase; letter-spacing:1px; }
.legend-row { display:flex; align-items:center; justify-content:space-between; padding:7px 0; color:#75676e; font-size:.82rem; }
.legend-left { display:flex; align-items:center; gap:8px; }
.legend-swatch { width:10px; height:10px; border-radius:3px; }
.portion-badge { display:inline-block; padding:6px 10px; background:#fff0e9; color:#a56668; border-radius:20px; font-size:.74rem; font-weight:700; }
.footer-line { text-align:center; color:#a18c91; padding:28px 0 5px; font-family:'Playfair Display',serif; font-style:italic; }
div[data-testid="stFileUploader"] {
    background:#fffdfb; border:1px dashed #d9b8b2; border-radius:16px; padding:12px;
}
div[data-testid="stDataEditor"] {
    background:#fff; border:1px solid #efdfd9; border-radius:15px; padding:5px;
}
.stButton > button, .stDownloadButton > button {
    border-radius:12px; border:1px solid #b66d75; background:#b66d75; color:#fff;
    font-weight:700; padding:.65rem 1rem; transition:all .18s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    background:#985660; border-color:#985660; color:#fff; transform:translateY(-1px);
}
.stButton > button:focus { box-shadow:0 0 0 .15rem #f3d6d1; }
div[role="radiogroup"] { gap:8px; }
div[role="radiogroup"] label {
    background:#fff; border:1px solid #f0e1dc; border-radius:12px; padding:8px 13px;
}
.stTabs [data-baseweb="tab-list"] { gap:8px; border-bottom:1px solid #efdfd9; }
.stTabs [data-baseweb="tab"] { color:#806e76; font-weight:600; }
@media (max-width: 800px) {
    .hero-wrap { grid-template-columns:1fr; }
    .hero-photo-grid { grid-template-rows:120px 120px; }
    .feature-grid { grid-template-columns:1fr; }
    .brand-pill { display:none; }
}
</style>
""",
    unsafe_allow_html=True,
)


# =========================================================
# 7. TOP BRAND + NAVIGATION
# =========================================================
st.markdown(
    """
<div class="brand-row">
  <div>
    <div class="brand-mark">Plate &amp; Palette</div>
    <div class="brand-sub">A thoughtful way to understand your food</div>
  </div>
  <div class="brand-pill">AI food &amp; nutrition studio</div>
</div>
""",
    unsafe_allow_html=True,
)

pages = ["Home", "Analyze Food", "Dashboard", "About"]
if st.session_state.page not in pages:
    st.session_state.page = "Home"

selected_page = st.radio(
    "Navigation",
    pages,
    horizontal=True,
    label_visibility="collapsed",
    key="page",
)
st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)


# =========================================================
# 8. REUSABLE RENDER HELPERS
# =========================================================
def render_section(kicker: str, title: str, subtitle: str = ""):
    st.markdown(
        f"""
        <div class="section-kicker">{html.escape(kicker)}</div>
        <div class="section-title">{html.escape(title)}</div>
        <div class="section-copy">{html.escape(subtitle)}</div>
        """,
        unsafe_allow_html=True,
    )


def render_food_nutrition_card(food: pd.Series):
    name = clean_food_name(food.get("food_name"))
    safe_name = html.escape(name)
    icon = food_icon(name)
    category = html.escape(category_label(food.get("food_category")))
    weight = safe_number(food.get("weight_g"))
    kcal = safe_number(food.get("calories_kcal"))
    protein = safe_number(food.get("protein_g"))
    carbs = safe_number(food.get("carbohydrates_g"))
    fat = safe_number(food.get("fat_g"))
    sugar = safe_number(food.get("total_sugar_g"))

    st.markdown(
        f"""
        <div class="food-result">
          <div class="food-heading">
            <div class="food-emoji">{icon}</div>
            <div>
              <div class="food-name">{safe_name}</div>
              <div class="food-meta">Estimated serving · {weight:.0f} g</div>
            </div>
            <div class="food-category">{category}</div>
          </div>
          <div style="display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:8px;margin-top:17px">
            <div><div class="food-meta">ENERGY</div><div style="font-weight:700;color:#45343e">{kcal:.0f} <small>kcal</small></div></div>
            <div><div class="food-meta">PROTEIN</div><div style="font-weight:700;color:#45343e">{protein:.1f} <small>g</small></div></div>
            <div><div class="food-meta">CARBS</div><div style="font-weight:700;color:#45343e">{carbs:.1f} <small>g</small></div></div>
            <div><div class="food-meta">FAT</div><div style="font-weight:700;color:#45343e">{fat:.1f} <small>g</small></div></div>
            <div><div class="food-meta">SUGARS</div><div style="font-weight:700;color:#45343e">{sugar:.1f} <small>g</small></div></div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def get_results() -> pd.DataFrame | None:
    data = st.session_state.nutrition_results
    if data is None or not isinstance(data, pd.DataFrame) or data.empty:
        return None
    results = data.copy()
    numeric_cols = [
        "weight_g", "calories_kcal", "protein_g", "carbohydrates_g",
        "fat_g", "total_sugar_g",
    ]
    for col in numeric_cols:
        if col not in results.columns:
            results[col] = 0.0
        results[col] = pd.to_numeric(results[col], errors="coerce").fillna(0.0)
    if "food_category" not in results.columns:
        results["food_category"] = "other"
    return results


# =========================================================
# 9. HOME PAGE
# =========================================================
if selected_page == "Home":
    st.markdown(
        """
<div class="hero-wrap">
  <div>
    <div class="kicker">A little more insight in every meal</div>
    <h1 class="hero-title">Discover what’s<br>on your <em>plate.</em></h1>
    <div class="hero-copy">
      A food photo is the beginning. Explore the foods in your meal,
      adjust serving sizes, and see a considered estimate of their nutrition.
    </div>
    <div class="hero-note">Made for curious eaters, not perfect eaters.</div>
  </div>
  <div class="hero-photo-grid">
    <img class="hero-photo tall" src="https://images.unsplash.com/photo-1512621776951-a57141f2eefd?w=900&q=85" alt="Fresh salad bowl">
    <img class="hero-photo" src="https://images.unsplash.com/photo-1546069901-ba9599a7e63c?w=700&q=85" alt="Colorful healthy meal">
    <img class="hero-photo" src="https://images.unsplash.com/photo-1565299624946-b28f40a0ae38?w=700&q=85" alt="Freshly prepared pizza">
  </div>
</div>
""",
        unsafe_allow_html=True,
    )

    start_col, learn_col, _ = st.columns([1.25, 1.1, 3.2])
    with start_col:
        st.button(
            "📷  Start Analyzing",
            use_container_width=True,
            type="primary",
            on_click=go_to,
            args=("Analyze Food",),
        )
    with learn_col:
        st.button(
            "How it works  →",
            use_container_width=True,
            on_click=go_to,
            args=("About",),
        )

    st.markdown(
        """
<div class="feature-grid">
  <div class="feature-card">
    <div class="feature-icon">🍽️</div>
    <div class="feature-title">Food recognition</div>
    <div class="feature-copy">Identify the visible dishes in a meal photo, including multiple foods.</div>
  </div>
  <div class="feature-card">
    <div class="feature-icon">⚖️</div>
    <div class="feature-title">Your portion, your say</div>
    <div class="feature-copy">Review the estimated serving and adjust the grams before nutrition is calculated.</div>
  </div>
  <div class="feature-card">
    <div class="feature-icon">✦</div>
    <div class="feature-title">Nutrition, made clear</div>
    <div class="feature-copy">Explore energy, protein, carbohydrates, fat and sugars in one place.</div>
  </div>
</div>
<div class="soft-panel">
  <b>A simple four-step flow:</b> Upload a photo → Review detected foods → Edit portion weights → Explore the nutrition estimate.
</div>
<div class="footer-line">Small steps. Better food awareness.</div>
""",
        unsafe_allow_html=True,
    )

    if st.session_state.nutrition_results is not None:
        st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
        st.info("You already have a nutrition report. Open the Dashboard page to view it.")


# =========================================================
# 10. ANALYZE FOOD PAGE
# =========================================================
elif selected_page == "Analyze Food":
    render_section(
        "Your meal, understood",
        "Analyze a food photo",
        "Upload one clear image. Review the identified foods and their estimated serving sizes before calculating nutrition.",
    )

    upload_col, preview_col = st.columns([1, 1], gap="large")

    with upload_col:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        uploaded_file = st.file_uploader(
            "Choose a food image",
            type=["jpg", "jpeg", "png", "webp"],
            help="Use a clear photo with the food visible. JPG, PNG and WEBP are supported.",
            key="food_photo_upload",
        )
        st.markdown(
            '<div class="food-meta">Tip: a top-down or slightly angled photo with good lighting can help recognition.</div>',
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)

    if uploaded_file is not None:
        image_bytes = uploaded_file.getvalue()
        current_hash = hashlib.sha256(image_bytes).hexdigest()

        if current_hash != st.session_state.image_hash:
            try:
                opened = Image.open(BytesIO(image_bytes))
                opened = ImageOps.exif_transpose(opened).convert("RGB")
                st.session_state.image_hash = current_hash
                st.session_state.uploaded_image = opened
                st.session_state.recognized_foods = None
                st.session_state.nutrition_results = None
                st.session_state.pop("portion_editor", None)
            except Exception:
                st.error("This image could not be opened. Please choose another image.")
                st.stop()

        with preview_col:
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            st.markdown("**Your uploaded meal**")
            st.image(st.session_state.uploaded_image, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
        if st.button("✦  Recognize foods & estimate portions", type="primary", use_container_width=True):
            with st.spinner("Looking at the food in your photo…"):
                try:
                    detected = estimate_food_portions(st.session_state.uploaded_image)
                    if not detected:
                        st.session_state.recognized_foods = None
                        st.session_state.nutrition_results = None
                        st.warning("No food items were identified. Try a clearer photo.")
                    else:
                        st.session_state.recognized_foods = pd.DataFrame(detected)
                        st.session_state.nutrition_results = None
                        for state_key in list(st.session_state.keys()):
                            if state_key.startswith(("portion_food_name_", "portion_food_weight_")):
                                del st.session_state[state_key]
                        st.success(f"{len(detected)} food item(s) identified. Review the portions below.")
                except Exception as error:
                    st.error(f"Food recognition could not be completed: {error}")
                    st.caption("Check your .env API key, model access, internet connection, and try again.")

    elif st.session_state.uploaded_image is not None:
        st.info("Your previous image analysis is saved for this session. Upload a new image or continue with the detected foods below.")

    if st.session_state.recognized_foods is not None:
        st.markdown("<div style='height:22px'></div>", unsafe_allow_html=True)
        render_section(
            "Review before calculating",
            "Check your food portions",
            "Change a food name or adjust its estimated weight. Nutrition will be calculated using the edited values.",
        )

        # Option A: individual editorial food cards with editable fields.
        # Stable widget keys keep user edits intact across Streamlit reruns.
        edited_rows = []

        for food_index, food_row in st.session_state.recognized_foods.reset_index(drop=True).iterrows():
            default_name = clean_food_name(food_row.get("food_name"))
            default_weight = max(
                1.0, safe_number(food_row.get("estimated_weight_g"), 100.0)
            )
            name_key = f"portion_food_name_{food_index}"
            weight_key = f"portion_food_weight_{food_index}"

            if name_key not in st.session_state:
                st.session_state[name_key] = default_name
            if weight_key not in st.session_state:
                st.session_state[weight_key] = int(round(default_weight))

            icon = food_icon(default_name)
            st.markdown(
                f"""
<div class="food-result">
  <div class="food-heading">
    <div class="food-emoji">{icon}</div>
    <div>
      <div class="food-name">{html.escape(default_name)}</div>
      <div class="food-meta">Food detected · Review the estimated serving below</div>
    </div>
    <div class="food-category">ITEM {food_index + 1:02d}</div>
  </div>
</div>
""",
                unsafe_allow_html=True,
            )

            edit_name_col, edit_weight_col = st.columns([2.2, 1], gap="medium")
            with edit_name_col:
                edited_name = st.text_input(
                    "Food name",
                    key=name_key,
                    label_visibility="collapsed",
                    placeholder="Food name",
                )
            with edit_weight_col:
                edited_weight = st.number_input(
                    "Serving size (g)",
                    min_value=1,
                    max_value=5000,
                    step=5,
                    key=weight_key,
                    help="Edit the estimated edible portion in grams.",
                    label_visibility="collapsed",
                )

            edited_rows.append({
                "food_name": str(edited_name).strip(),
                "weight_g": safe_number(edited_weight),
            })
            st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

        valid_df = pd.DataFrame(edited_rows)
        if not valid_df.empty:
            valid_df = valid_df[
                (valid_df["food_name"] != "")
                & (valid_df["weight_g"] > 0)
            ]

        if not valid_df.empty:
            total_portion = valid_df["weight_g"].sum()
            st.markdown(
                f"""
<div class="soft-panel" style="margin:8px 0 16px 0">
  <b>Portion summary</b> · {len(valid_df)} food item(s) ·
  <b>{total_portion:.0f} g</b> combined estimated serving
</div>
""",
                unsafe_allow_html=True,
            )

        button_col, reset_col = st.columns([2, 1])
        with button_col:
            calculate = st.button(
                "Calculate nutrition for these portions  →",
                type="primary",
                use_container_width=True,
                disabled=valid_df.empty,
            )
        with reset_col:
            if st.button("Clear analysis", use_container_width=True):
                st.session_state.image_hash = None
                st.session_state.uploaded_image = None
                st.session_state.recognized_foods = None
                st.session_state.nutrition_results = None
                st.rerun()

        if calculate:
            with st.spinner("Preparing your nutrition report…"):
                try:
                    nutrition_df = estimate_nutrition(valid_df)
                    st.session_state.nutrition_results = nutrition_df
                    st.success("Your nutrition report is ready.")
                    st.rerun()
                except Exception as error:
                    st.error(f"Nutrition calculation could not be completed: {error}")
                    st.caption("Check the food names and serving sizes, then try again.")


# =========================================================
# 11. DASHBOARD PAGE — CUSTOM REPORT, NOT DEFAULT CHARTS
# =========================================================
elif selected_page == "Dashboard":
    results = get_results()

    if results is None:
        render_section(
            "Your food story",
            "Your nutrition dashboard",
            "Your report will appear here after you analyze a food photo.",
        )
        st.markdown(
            """
<div class="soft-panel">
  <b>No report yet.</b><br>
  Head to Analyze Food, upload a meal photo, review the detected portions,
  and calculate nutrition. Your results will be collected here.
</div>
""",
            unsafe_allow_html=True,
        )
        st.button(
            "Go to Analyze Food  →",
            type="primary",
            on_click=go_to,
            args=("Analyze Food",),
        )
    else:
        total_kcal = results["calories_kcal"].sum()
        total_protein = results["protein_g"].sum()
        total_carbs = results["carbohydrates_g"].sum()
        total_fat = results["fat_g"].sum()
        total_sugar = results["total_sugar_g"].sum()
        total_weight = results["weight_g"].sum()
        food_count = len(results)

        render_section(
            "A closer look at your plate",
            "Your nutrition report",
            f"{food_count} food item(s) · {total_weight:.0f} g estimated total serving",
        )

        # Editorial summary strip — restrained numbers and compact labels.
        st.markdown(
            f"""
<div class="panel">
  <div style="display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap">
    <div>
      <div class="section-kicker">Estimated meal energy</div>
      <div style="font-family:'Playfair Display',serif;font-size:2.2rem;color:#493442;line-height:1.25">{total_kcal:,.0f} <span style="font-family:'DM Sans',sans-serif;font-size:.95rem;color:#9b858c">kcal</span></div>
      <div class="food-meta">Based on the food names and portion sizes reviewed by you.</div>
    </div>
    <div style="display:flex;gap:9px;flex-wrap:wrap">
      <span class="portion-badge">{food_count} foods</span>
      <span class="portion-badge">{total_weight:.0f} g serving</span>
    </div>
  </div>
</div>
""",
            unsafe_allow_html=True,
        )

        st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
        left, right = st.columns([1.05, 1], gap="large")

        # Custom calorie share donut.
        palette = ["#bd7077", "#efb69d", "#cbb4d9", "#d99b82", "#8e687e", "#e6c7a9"]
        calorie_values = results["calories_kcal"].clip(lower=0).tolist()
        total_for_ring = sum(calorie_values)
        if total_for_ring > 0:
            pieces = []
            start = 0.0
            for idx, value in enumerate(calorie_values):
                end = start + (value / total_for_ring * 100)
                pieces.append(f"{palette[idx % len(palette)]} {start:.2f}% {end:.2f}%")
                start = end
            donut_style = "conic-gradient(" + ", ".join(pieces) + ")"
        else:
            donut_style = "conic-gradient(#eadfda 0% 100%)"

        with left:
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            st.markdown("**Where the meal energy comes from**")
            st.markdown(
                f"""
<div class="donut" style="background:{donut_style}">
  <div class="donut-hole">
    <div class="donut-number">{total_kcal:,.0f}</div>
    <div class="donut-label">kcal total</div>
  </div>
</div>
""",
                unsafe_allow_html=True,
            )
            for idx, (_, food) in enumerate(results.iterrows()):
                name = html.escape(clean_food_name(food["food_name"]))
                value = safe_number(food["calories_kcal"])
                share = (value / total_for_ring * 100) if total_for_ring else 0
                st.markdown(
                    f"""
<div class="legend-row">
  <div class="legend-left"><span class="legend-swatch" style="background:{palette[idx % len(palette)]}"></span>{name}</div>
  <strong>{share:.0f}%</strong>
</div>
""",
                    unsafe_allow_html=True,
                )
            st.markdown("</div>", unsafe_allow_html=True)

        with right:
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            st.markdown("**The nutrition mix**")
            nutrient_items = [
                ("Protein", total_protein, "#bd8793"),
                ("Carbohydrates", total_carbs, "#d8a17f"),
                ("Fat", total_fat, "#b9a0cc"),
                ("Total sugars", total_sugar, "#d9b2a0"),
            ]
            max_value = max([item[1] for item in nutrient_items] + [1])
            for label, value, color in nutrient_items:
                width = max(0, min(100, value / max_value * 100))
                st.markdown(
                    f"""
<div style="margin:15px 0">
  <div style="display:flex;justify-content:space-between;color:#796b72;font-size:.82rem;margin-bottom:7px">
    <span>{label}</span><strong style="color:#44343e">{value:.1f} g</strong>
  </div>
  <div style="height:9px;background:#f4eae5;border-radius:20px;overflow:hidden">
    <div style="height:9px;width:{width:.1f}%;background:{color};border-radius:20px"></div>
  </div>
</div>
""",
                    unsafe_allow_html=True,
                )
            st.markdown(
                '<div class="food-meta">Bars compare the displayed gram amounts within this meal; they are not daily targets.</div>',
                unsafe_allow_html=True,
            )
            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)
        render_section(
            "Food by food",
            "Nutrition details",
            "Each item includes the estimated serving and its five main nutrition values.",
        )
        for _, food in results.iterrows():
            render_food_nutrition_card(food)

            cat = str(food.get("food_category", "other")).lower()
            if cat in {"fast_food", "fried_food", "dessert", "snack"}:
                fat_value = safe_number(food.get("fat_g"))
                sugar_value = safe_number(food.get("total_sugar_g"))
                st.markdown(
                    f"""
<div class="soft-panel" style="margin:0 0 12px 0">
  <b>Food note:</b> This {html.escape(category_label(cat).lower())} serving is estimated to contain
  {fat_value:.1f} g fat and {sugar_value:.1f} g total sugars. Category names describe the food style;
  they do not by themselves decide whether a food is healthy or unhealthy.
</div>
""",
                    unsafe_allow_html=True,
                )

        with st.expander("View the complete nutrition table"):
            display_cols = [
                "food_name", "food_category", "weight_g", "calories_kcal",
                "protein_g", "carbohydrates_g", "fat_g", "total_sugar_g",
                "added_sugar_g",
            ]
            existing_cols = [col for col in display_cols if col in results.columns]
            st.dataframe(results[existing_cols], use_container_width=True, hide_index=True)

        csv_data = results.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download nutrition report (CSV)",
            data=csv_data,
            file_name="food_nutrition_report.csv",
            mime="text/csv",
        )

        st.markdown(
            """
<div class="soft-panel" style="margin-top:16px">
  <b>About these estimates.</b> Values are AI-generated estimates, not laboratory
  measurements. Recipes, ingredients, brands, oil, sauces, cooking methods and
  portion sizes can change the actual nutrition. A photo cannot reveal every
  ingredient. Use this report for general food awareness, not medical advice.
</div>
""",
            unsafe_allow_html=True,
        )


# =========================================================
# 12. ABOUT PAGE
# =========================================================
elif selected_page == "About":
    render_section(
        "Behind the experience",
        "Food awareness, made approachable",
        "A simple project that turns a food photograph into an editable nutrition estimate.",
    )

    st.markdown(
        """
<div class="panel">
  <div class="section-kicker">Project objective</div>
  <div style="font-family:'Playfair Display',serif;font-size:1.45rem;color:#44323f;margin:5px 0 10px">
    Understand what is on your plate — one photo at a time.
  </div>
  <div style="color:#796c72;line-height:1.75">
    The application uses Gemini to identify visible foods and estimate their
    edible portion sizes. Users can correct food names and serving weights
    before requesting a nutrition estimate for the edited portions.
  </div>
</div>
""",
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
    step_cols = st.columns(4)
    steps = [
        ("01", "Upload", "Choose a clear photo of a meal."),
        ("02", "Recognize", "Gemini identifies visible foods and estimates grams."),
        ("03", "Review", "Edit the names and portions if needed."),
        ("04", "Explore", "Gemini estimates nutrition for the edited portions."),
    ]
    for col, (number, title, desc) in zip(step_cols, steps):
        with col:
            st.markdown(
                f"""
<div class="feature-card" style="min-height:165px">
  <div class="section-kicker">{number}</div>
  <div class="feature-title">{title}</div>
  <div class="feature-copy">{desc}</div>
</div>
""",
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height:15px'></div>", unsafe_allow_html=True)
    st.markdown(
        f"""
<div class="soft-panel">
  <b>Technology:</b> Python · Streamlit · Gemini API · Pandas · Pillow<br>
  <b>Configured Gemini model:</b> {html.escape(MODEL_NAME)}<br><br>
  <b>Important limitation:</b> Portion weights and nutrition are visual/model estimates.
  They are not measured values. Actual nutrition depends on recipe, preparation,
  brand and ingredients that may not be visible in the photo.
</div>
""",
        unsafe_allow_html=True,
    )


# =========================================================
# 13. FOOTER
# =========================================================
st.markdown(
    '<div class="footer-line">Thoughtful food choices begin with understanding.</div>',
    unsafe_allow_html=True,
)
