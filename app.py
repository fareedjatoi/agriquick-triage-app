"""AgriQuick Triage - instant AI crop disease screening for Pakistani farmers.

Inputs : leaf photo, voice note (English / Urdu / Roman Urdu), typed symptoms.
Output : a structured Triage & Treatment Card + shareable WhatsApp summary.
Engine : GroqCloud (vision + JSON mode, Whisper for speech-to-text).
"""
import base64
import html
import io
import json
import os
import re
import time
import urllib.parse

import streamlit as st
from groq import Groq
from PIL import Image, ImageOps

# --------------------------------------------------------------------------
# Config (change model IDs here only, or override with environment variables)
# --------------------------------------------------------------------------
VISION_MODEL = os.environ.get("VISION_MODEL", "qwen/qwen3.8-27b")
STT_MODEL = os.environ.get("STT_MODEL", "whisper-large-v3-turbo")
CONFIDENCE_FLOOR = 60  # below this -> "consult an extension officer"
MAX_IMAGE_SIDE = 1024

CROPS = ["Not sure / other", "Wheat", "Cotton", "Rice", "Chili", "Maize",
         "Sugarcane", "Tomato", "Potato", "Mango", "Citrus"]
CARD_LANGS = {"English": "English", "اردو (Urdu)": "Urdu",
              "Roman Urdu": "Roman Urdu"}
VOICE_LANGS = {"Auto-detect": None, "English": "en", "Urdu / Roman Urdu": "ur"}

DISCLAIMER = ("Preliminary screening only, not a final diagnosis. Always read the "
              "pesticide label and confirm with an agriculture extension officer "
              "before spraying.")

SYSTEM_PROMPT = """You are AgriQuick, a crop-disease screening assistant for smallholder
farmers in Pakistan (wheat, cotton, rice, chili, maize, sugarcane, vegetables, fruit).
You give PRELIMINARY screening only, never a final diagnosis.
Respond with ONE valid JSON object and nothing else, using exactly these keys:
{
 "crop": str,
 "diagnosis": str,
 "confidence": int (0-100),
 "severity": "Low" | "Medium" | "High",
 "visible_symptoms": [str],
 "immediate_actions": [str],
 "treatment_guidance": str (general and label-based; give any dose only as a typical
     range in mL/acre or g/acre and say to follow the product label; prefer cultural
     and low-risk steps first; never recommend banned or restricted pesticides),
 "estimated_yield_loss_prevented_pct": int (0-100, a rough estimate of loss avoided
     by acting now),
 "needs_expert": bool,
 "whatsapp_summary": str (max 5 short lines)
}
If the image is not a plant, is blurry, or you are unsure, give low confidence and set
needs_expert to true. Write every text value in the language requested by the user
(keep the JSON keys in English)."""


# --------------------------------------------------------------------------
# API key + client
# --------------------------------------------------------------------------
def get_api_key():
    key = os.environ.get("GROQ_API_KEY")  # Colab / local env first
    if key:
        return key
    try:
        return st.secrets.get("GROQ_API_KEY")  # Streamlit Community Cloud
    except Exception:
        return None


@st.cache_resource
def get_client(key):
    return Groq(api_key=key)


# --------------------------------------------------------------------------
# Engine
# --------------------------------------------------------------------------
def prep_image(file_obj):
    img = Image.open(file_obj)
    img = ImageOps.exif_transpose(img).convert("RGB")
    img.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()


def parse_json(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    match = re.search(r"\{.*\}", text, flags=re.S)
    if not match:
        raise ValueError("Model did not return JSON")
    return json.loads(match.group(0))


def transcribe(client, audio_bytes, filename, lang_code):
    kwargs = dict(file=(filename, audio_bytes), model=STT_MODEL,
                  response_format="text")
    if lang_code:
        kwargs["language"] = lang_code
    result = client.audio.transcriptions.create(**kwargs)
    return (getattr(result, "text", result) or "").strip()


def normalize(card):
    sev = str(card.get("severity", "Medium")).capitalize()
    if sev not in ("Low", "Medium", "High"):
        sev = "Medium"
    try:
        conf = max(0, min(100, int(card.get("confidence", 0))))
    except (TypeError, ValueError):
        conf = 0
    try:
        saved = max(0, min(100, int(card.get("estimated_yield_loss_prevented_pct", 0))))
    except (TypeError, ValueError):
        saved = 0
    as_list = lambda v: [str(x) for x in v] if isinstance(v, list) else ([str(v)] if v else [])
    needs_expert = bool(card.get("needs_expert", False)) or conf < CONFIDENCE_FLOOR
    return {
        "crop": str(card.get("crop", "Unknown")),
        "diagnosis": str(card.get("diagnosis", "Unclear")),
        "confidence": conf,
        "severity": sev,
        "visible_symptoms": as_list(card.get("visible_symptoms")),
        "immediate_actions": as_list(card.get("immediate_actions")),
        "treatment_guidance": str(card.get("treatment_guidance", "")),
        "yield_saved": saved,
        "needs_expert": needs_expert,
        "whatsapp_summary": str(card.get("whatsapp_summary", "")),
    }


def run_triage(client, image_file, notes, crop, card_lang):
    user_text = (f"Write the card in: {card_lang}.\n"
                 f"Crop (farmer's claim): {crop}\n"
                 f"Farmer notes: {notes or 'none'}")
    content = [{"type": "text", "text": user_text}]
    if image_file is not None:
        b64 = prep_image(image_file)
        content.append({"type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})

    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": content}]
    last_err = None
    for _ in range(2):  # one retry if the JSON is malformed
        resp = client.chat.completions.create(
            model=VISION_MODEL, messages=messages,
            response_format={"type": "json_object"},
            temperature=0.2, max_tokens=1500)
        try:
            card = normalize(parse_json(resp.choices[0].message.content))
            usage = getattr(resp, "usage", None)
            card["_tokens_in"] = getattr(usage, "prompt_tokens", None)
            card["_tokens_out"] = getattr(usage, "completion_tokens", None)
            return card
        except Exception as e:  # noqa: BLE001
            last_err = e
    raise RuntimeError(f"Could not read the model response: {last_err}")


# --------------------------------------------------------------------------
# UI helpers
# --------------------------------------------------------------------------
SEV_COLORS = {"Low": "#2E7D4F", "Medium": "#B7791F", "High": "#B3261E"}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600&family=Noto+Nastaliq+Urdu:wght@400;600&display=swap');
h1, h2, h3 { font-family: 'Fraunces', Georgia, serif !important; letter-spacing: -0.01em; }
.aq-sub { color:#4a5a50; margin-top:-0.6rem; margin-bottom:1rem; }
.aq-card { border:1px solid #cfd8cf; border-radius:6px; background:#fff; margin-top:1rem; }
.aq-head { padding:1rem 1.2rem; border-bottom:1px solid #e3e8e3; }
.aq-diag { font-family:'Fraunces',Georgia,serif; font-size:1.6rem; line-height:1.2; margin:0; }
.aq-crop { color:#4a5a50; margin:0.2rem 0 0 0; }
.aq-metrics { display:flex; flex-wrap:wrap; border-bottom:1px solid #e3e8e3; }
.aq-metric { flex:1 1 140px; padding:0.8rem 1.2rem; border-right:1px solid #e3e8e3; }
.aq-metric:last-child { border-right:none; }
.aq-label { font-size:0.8rem; color:#5d6b62; }
.aq-value { font-size:1.35rem; font-weight:600; }
.aq-body { padding:1rem 1.2rem; }
.aq-body h4 { margin:0.9rem 0 0.3rem 0; font-size:1rem; }
.aq-body h4:first-child { margin-top:0; }
.aq-body ul { margin:0 0 0 1.1rem; padding:0; }
.aq-warn { background:#fdf1ef; border-left:4px solid #B3261E; padding:0.7rem 1rem; margin:0.8rem 0 0 0; }
.aq-note { font-size:0.85rem; color:#5d6b62; padding:0.8rem 1.2rem; border-top:1px solid #e3e8e3; }
.aq-rtl { direction:rtl; text-align:right; font-family:'Noto Nastaliq Urdu',serif; line-height:2.1; }
.aq-rtl ul { margin:0 1.1rem 0 0; }
</style>
"""


def esc(x):
    return html.escape(str(x))


def render_card(card, card_lang, elapsed):
    color = SEV_COLORS[card["severity"]]
    rtl = " aq-rtl" if card_lang == "Urdu" else ""
    symptoms = "".join(f"<li>{esc(s)}</li>" for s in card["visible_symptoms"]) or "<li>-</li>"
    actions = "".join(f"<li>{esc(a)}</li>" for a in card["immediate_actions"]) or "<li>-</li>"
    warn = ""
    if card["needs_expert"]:
        warn = ('<div class="aq-warn"><b>Low confidence or high risk.</b> '
                'Please show this to an agriculture extension officer before '
                'spraying anything.</div>')
    st.markdown(f"""
<div class="aq-card{rtl}">
  <div class="aq-head">
    <p class="aq-diag">{esc(card['diagnosis'])}</p>
    <p class="aq-crop">{esc(card['crop'])}</p>
    {warn}
  </div>
  <div class="aq-metrics">
    <div class="aq-metric"><div class="aq-label">Confidence</div><div class="aq-value">{card['confidence']}%</div></div>
    <div class="aq-metric"><div class="aq-label">Severity</div><div class="aq-value" style="color:{color}">{esc(card['severity'])}</div></div>
    <div class="aq-metric"><div class="aq-label">Yield loss prevented (est.)</div><div class="aq-value">~{card['yield_saved']}%</div></div>
    <div class="aq-metric"><div class="aq-label">Screened in</div><div class="aq-value">{elapsed:.1f} s</div></div>
  </div>
  <div class="aq-body">
    <h4>What we can see</h4><ul>{symptoms}</ul>
    <h4>Do this now</h4><ul>{actions}</ul>
    <h4>General treatment guidance</h4><p>{esc(card['treatment_guidance'])}</p>
  </div>
  <div class="aq-note">{esc(DISCLAIMER)}</div>
</div>
""", unsafe_allow_html=True)


def whatsapp_link(card):
    text = card["whatsapp_summary"] or f"{card['crop']}: {card['diagnosis']} ({card['severity']})"
    text = f"AgriQuick Triage\n{text}\n\n{DISCLAIMER}"
    return "https://wa.me/?text=" + urllib.parse.quote(text)


# --------------------------------------------------------------------------
# App
# --------------------------------------------------------------------------
st.set_page_config(page_title="AgriQuick Triage", page_icon="🌾", layout="centered")
st.markdown(CSS, unsafe_allow_html=True)

st.title("AgriQuick Triage")
st.markdown('<p class="aq-sub">Photo, voice note or text in. A triage card out, in seconds.</p>',
            unsafe_allow_html=True)

api_key = get_api_key()
if not api_key:
    st.error("GROQ_API_KEY is missing. Add it in Colab Secrets, an environment "
             "variable, or Streamlit Cloud > App settings > Secrets.")
    st.stop()
client = get_client(api_key)

with st.sidebar:
    st.header("Settings")
    card_lang_label = st.radio("Card language", list(CARD_LANGS), index=0)
    card_lang = CARD_LANGS[card_lang_label]
    voice_lang_label = st.selectbox("Voice note language", list(VOICE_LANGS))
    st.caption(f"Vision: {VISION_MODEL}\n\nVoice: {STT_MODEL}")
    st.caption(DISCLAIMER)

crop = st.selectbox("Crop", CROPS)

tab_photo, tab_voice, tab_text = st.tabs(["Leaf photo", "Voice note", "Type symptoms"])

with tab_photo:
    photo = st.file_uploader("Upload a clear, close photo of the affected leaf",
                             type=["jpg", "jpeg", "png", "webp"])
    cam = st.camera_input("Or take a photo") if st.toggle("Use camera") else None
    image_file = photo or cam
    if image_file:
        st.image(image_file, width=320)

with tab_voice:
    audio = st.audio_input("Record what you see in the field") if hasattr(st, "audio_input") else None
    audio_up = st.file_uploader("Or upload a voice file", type=["wav", "mp3", "m4a", "ogg", "webm"])

with tab_text:
    typed = st.text_area("Describe the problem",
                         placeholder="e.g. patte pe peele dhabbe, 3 din se barh rahe hain")

if st.button("Run screening", type="primary", use_container_width=True):
    voice = audio or audio_up
    if not (image_file or voice or typed.strip()):
        st.warning("Add a photo, a voice note, or a few words about the problem.")
        st.stop()

    start = time.time()
    notes = typed.strip()
    try:
        if voice:
            with st.spinner("Listening..."):
                data = voice.getvalue()
                name = getattr(voice, "name", None) or "voice.wav"
                spoken = transcribe(client, data, name, VOICE_LANGS[voice_lang_label])
            if spoken:
                st.caption(f"Heard: {spoken}")
                notes = f"{notes}\n{spoken}".strip()
        with st.spinner("Screening..."):
            card = run_triage(client, image_file, notes, crop, card_lang)
        elapsed = time.time() - start
    except Exception as e:  # noqa: BLE001
        st.error(f"Screening failed: {e}\n\nCheck your connection and try again. "
                 "If it keeps failing, verify the model IDs in the sidebar.")
        st.stop()

    render_card(card, card_lang, elapsed)
    st.link_button("Share on WhatsApp", whatsapp_link(card), use_container_width=True)
    with st.expander("Run details (for the impact report)"):
        st.write({"total_seconds": round(elapsed, 2),
                  "tokens_in": card.get("_tokens_in"),
                  "tokens_out": card.get("_tokens_out"),
                  "vision_model": VISION_MODEL, "stt_model": STT_MODEL})
