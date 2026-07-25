import io
import json
import math
import os
import re
import time
import base64
import numpy as np
from PIL import Image
from scipy import signal
from scipy.io import wavfile
import matplotlib.pyplot as plt
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI
import folium
from streamlit_folium import st_folium

# Safe gTTS import with graceful fallback
try:
    from gTTS import gTTS
    HAS_GTTS = True
except ImportError:
    HAS_GTTS = False

# Safe OpenCV import with graceful fallback
try:
    import cv2
    HAS_OPENCV = True
except ImportError:
    HAS_OPENCV = False

# ==============================================================================
# 1. ENVIRONMENT & OPENROUTER API SETUP
# ==============================================================================
load_dotenv(override=True)
OPENROUTER_KEY = os.getenv("OPENROUTER_API_KEY")

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=OPENROUTER_KEY,
) if OPENROUTER_KEY else None

# OpenRouter model identifiers for Google Gemini via OpenRouter gateway
AVAILABLE_MODELS = [
    "google/gemini-2.5-flash",
    "google/gemini-2.5-flash-lite",
]

# ==============================================================================
# 2. STREAMLIT PAGE CONFIGURATION & DEEP SPACE STYLING
# ==============================================================================
st.set_page_config(
    page_title="Sentinel AI — Deep Space & Subsea Command",
    page_icon="🌌",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    /* Deep Space Canvas Background */
    .stApp {
        background-color: #020617 !important;
        background-image: 
            radial-gradient(1px 1px at 20px 30px, #ffffff, rgba(0,0,0,0)),
            radial-gradient(1px 1px at 40px 70px, #38bdf8, rgba(0,0,0,0)),
            radial-gradient(1px 1px at 50px 160px, #ffffff, rgba(0,0,0,0)),
            radial-gradient(1.5px 1.5px at 90px 40px, #c084fc, rgba(0,0,0,0)),
            radial-gradient(1px 1px at 130px 80px, #ffffff, rgba(0,0,0,0)),
            radial-gradient(1.5px 1.5px at 160px 120px, #38bdf8, rgba(0,0,0,0)),
            radial-gradient(1px 1px at 200px 30px, #ffffff, rgba(0,0,0,0)),
            radial-gradient(2px 2px at 250px 190px, #e0e7ff, rgba(0,0,0,0)),
            radial-gradient(1px 1px at 300px 60px, #ffffff, rgba(0,0,0,0)),
            radial-gradient(1.5px 1.5px at 350px 140px, #38bdf8, rgba(0,0,0,0)),
            radial-gradient(1px 1px at 420px 90px, #ffffff, rgba(0,0,0,0)),
            radial-gradient(1.5px 1.5px at 480px 220px, #818cf8, rgba(0,0,0,0));
        background-repeat: repeat;
        background-size: 1200px 350px;
        color: #F8FAFC !important;
    }

    .main .block-container {
        max-width: 1280px !important;
        padding-top: 2rem !important;
        padding-bottom: 4rem !important;
        padding-left: 2rem !important;
        padding-right: 2rem !important;
        margin: 0 auto !important;
    }

    .hero-title {
        font-size: 2.8rem;
        font-weight: 900;
        background: linear-gradient(135deg, #38BDF8 0%, #A855F7 50%, #6366F1 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
        letter-spacing: -1px;
    }
    .hero-subtitle {
        font-size: 1.15rem;
        color: #94A3B8;
        margin-bottom: 2rem;
        font-weight: 400;
    }

    .portal-card {
        background: rgba(11, 15, 25, 0.85);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(56, 189, 248, 0.2);
        border-top: 3px solid #38BDF8;
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 20px;
        box-shadow: 0 4px 25px rgba(0, 0, 0, 0.7);
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
    }
    .portal-card:hover {
        border-color: #A855F7;
        transform: translateY(-4px);
        box-shadow: 0 10px 30px rgba(168, 85, 247, 0.25);
    }
    .card-title {
        font-size: 1.25rem;
        font-weight: 800;
        color: #F8FAFC;
        margin-bottom: 10px;
    }
    .card-desc {
        color: #94A3B8;
        font-size: 0.92rem;
        line-height: 1.6;
        margin-bottom: 18px;
    }

    .status-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 9999px;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        background: rgba(168, 85, 247, 0.15);
        color: #C084FC;
        border: 1px solid rgba(168, 85, 247, 0.3);
        margin-bottom: 12px;
    }
    .info-box {
        background: rgba(15, 23, 42, 0.9);
        backdrop-filter: blur(10px);
        border: 1px solid #1E293B;
        border-left: 5px solid #38BDF8;
        padding: 22px;
        border-radius: 12px;
        margin-bottom: 25px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.5);
    }

    [data-testid="stSidebar"] {
        background-color: #030712 !important;
        border-right: 1px solid rgba(255, 255, 255, 0.08) !important;
    }

    .stButton>button {
        background: linear-gradient(135deg, #0F172A 0%, #1E293B 100%);
        color: #F8FAFC !important;
        border: 1px solid rgba(56, 189, 248, 0.3) !important;
        border-radius: 10px !important;
        font-weight: 700 !important;
        padding: 0.5rem 1rem !important;
        transition: all 0.3s ease !important;
    }
    .stButton>button:hover {
        background: linear-gradient(135deg, #0284C7 0%, #0369A1 100%) !important;
        border-color: #38BDF8 !important;
        box-shadow: 0 0 15px rgba(56, 189, 248, 0.4) !important;
        transform: translateY(-1px);
    }
    
    .stButton>button[kind="primary"] {
        background: linear-gradient(135deg, #7C3AED 0%, #4338CA 100%) !important;
        border: 1px solid rgba(192, 132, 252, 0.4) !important;
    }
    .stButton>button[kind="primary"]:hover {
        background: linear-gradient(135deg, #6D28D9 0%, #3730A3 100%) !important;
        box-shadow: 0 0 20px rgba(168, 85, 247, 0.5) !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# 3. SESSION STATE INITIALIZATION
# ==============================================================================
if "nav_radio" not in st.session_state:
    st.session_state["nav_radio"] = "🏠 Executive Command Portal"
if "disaster_result" not in st.session_state:
    st.session_state["disaster_result"] = None
if "audio_bytes" not in st.session_state:
    st.session_state["audio_bytes"] = None
if "study_result" not in st.session_state:
    st.session_state["study_result"] = None
if "mindmap_code" not in st.session_state:
    st.session_state["mindmap_code"] = None

def navigate_to(module_name):
    st.session_state["nav_radio"] = module_name

# ==============================================================================
# 4. SUBSEA ENGINEERING & OPENROUTER AI HELPERS
# ==============================================================================

def restore_underwater_image(pil_image):
    """
    Optical Spectrum Restoration (De-Watering).
    Uses OpenCV CLAHE when available, else pure NumPy percentile stretching.
    """
    if not HAS_OPENCV:
        img_np = np.array(pil_image.convert("RGB")).astype(np.float32)
        r, g, b = img_np[:, :, 0], img_np[:, :, 1], img_np[:, :, 2]
        r_avg, g_avg = np.mean(r), np.mean(g)
        if r_avg > 0:
            r = np.clip(r * ((g_avg / (r_avg + 1e-5)) * 1.3), 0, 255)
        restored_np = np.stack([r, g, b], axis=-1)
        p_min, p_max = np.percentile(restored_np, (2, 98))
        if p_max > p_min:
            restored_np = np.clip((restored_np - p_min) / (p_max - p_min) * 255.0, 0, 255)
        return Image.fromarray(restored_np.astype(np.uint8))

    image_np = np.array(pil_image.convert("RGB"))
    lab = cv2.cvtColor(image_np, cv2.COLOR_RGB2LAB)
    l, a, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    limg = cv2.merge((cl, a, b_chan))
    restored_base = cv2.cvtColor(limg, cv2.COLOR_LAB2RGB).astype(np.float32)
    
    r, g, b_c = cv2.split(restored_base)
    g_avg, r_avg = np.mean(g), np.mean(r)
    if r_avg > 0:
        red_gain = (g_avg / r_avg) * 1.3
        r = np.clip(r * red_gain, 0, 255)
        
    restored = cv2.merge((r, g, b_c)).astype(np.uint8)
    return Image.fromarray(restored)

def calculate_drift_vector(lat, lon, current_speed_knots, current_heading_deg, hours_elapsed):
    """SAR Ocean Current Vector Drift Calculator."""
    distance_km = current_speed_knots * 1.852 * hours_elapsed
    earth_radius_km = 6371.0
    
    bearing_rad = math.radians(current_heading_deg)
    lat_rad = math.radians(lat)
    lon_rad = math.radians(lon)
    
    target_lat_rad = math.asin(
        math.sin(lat_rad) * math.cos(distance_km / earth_radius_km) +
        math.cos(lat_rad) * math.sin(distance_km / earth_radius_km) * math.cos(bearing_rad)
    )
    
    target_lon_rad = lon_rad + math.atan2(
        math.sin(bearing_rad) * math.sin(distance_km / earth_radius_km) * math.cos(lat_rad),
        math.cos(distance_km / earth_radius_km) - math.sin(lat_rad) * math.sin(target_lat_rad)
    )
    
    return math.degrees(target_lat_rad), math.degrees(target_lon_rad), distance_km

def compute_subsea_telemetry(depth_meters, oxygen_percentage=21.0):
    """Hydrostatic pressure & diving gas partial pressure (PPO2)."""
    hydrostatic_pressure_bar = 1.013 + (depth_meters / 10.0)
    psi = hydrostatic_pressure_bar * 14.5038
    ppo2 = hydrostatic_pressure_bar * (oxygen_percentage / 100.0)
    
    status = "SAFE OPERATIONAL ZONE"
    if ppo2 > 1.4:
        status = "⚠️ CRITICAL: Oxygen Toxicity Risk (PPO2 > 1.4 bar)"
    elif depth_meters > 300:
        status = "🚨 WARNING: Extreme Pressure Zone (ROV Class III Required)"
    elif depth_meters > 40:
        status = "⚡ NOTICE: Deep Diving Limits (Mixed Trimix Gas Required)"
        
    return {
        "pressure_bar": round(hydrostatic_pressure_bar, 2),
        "pressure_psi": round(psi, 1),
        "ppo2": round(ppo2, 2),
        "status": status
    }

def generate_hydrophone_spectrogram(audio_bytes):
    """Generates hydrophone acoustic frequency heatmap."""
    try:
        sample_rate, samples = wavfile.read(audio_bytes)
        if len(samples.shape) > 1:
            samples = samples[:, 0]
            
        frequencies, times, spectrogram = signal.spectrogram(samples, sample_rate)
        
        fig, ax = plt.subplots(figsize=(10, 4))
        fig.patch.set_facecolor('#020617')
        ax.set_facecolor('#020617')
        
        mesh = ax.pcolormesh(times, frequencies, 10 * np.log10(spectrogram + 1e-10), cmap='inferno')
        ax.set_ylabel('Frequency [Hz]', color='#94A3B8')
        ax.set_xlabel('Time [sec]', color='#94A3B8')
        ax.tick_params(colors='#94A3B8')
        plt.title("Subsea Acoustic Spectrum Matrix", color="#38BDF8")
        
        buf = io.BytesIO()
        plt.savefig(buf, format='png', bbox_inches='tight', facecolor=fig.get_facecolor())
        buf.seek(0)
        plt.close(fig)
        return Image.open(buf), None
    except Exception as e:
        return None, f"Could not parse audio file: {e}"

def call_selected_gemini(selected_model, prompt, image=None):
    if not OPENROUTER_KEY or not client:
        return None, "🔑 **Missing OpenRouter API Key.** Please set `OPENROUTER_API_KEY` in your `.env` file."

    messages = []
    content_list = []

    if image is not None:
        buffered = io.BytesIO()
        image.save(buffered, format="JPEG")
        img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
        content_list.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{img_str}"}
        })

    content_list.append({"type": "text", "text": prompt})
    messages.append({"role": "user", "content": content_list})

    candidate_models = [selected_model, "google/gemini-2.5-flash", "google/gemini-2.5-flash-lite"]
    candidate_models = list(dict.fromkeys(candidate_models))

    for model_name in candidate_models:
        for attempt in range(2):
            try:
                response = client.chat.completions.create(
                    model=model_name,
                    messages=messages,
                    max_tokens=4000  # Explicit token ceiling to prevent 402 credit/token limit errors
                )
                if response and response.choices and response.choices[0].message.content:
                    return response.choices[0].message.content, None
            except Exception as err:
                err_msg = str(err)
                if "429" in err_msg or "rate_limit" in err_msg.lower():
                    time.sleep(3)
                    continue
                else:
                    return None, f"⚠️ **OpenRouter Error:** {err_msg}"
                    
    return None, "⏱️ **API Rate Limit Exceeded or OpenRouter Connection Error.**"

def build_graphviz_dot_from_json(data):
    root = data.get("root", "Topic").replace('"', "'")
    branches = data.get("branches", [])
    dot_lines = [
        'digraph G {',
        '    bgcolor="transparent";',
        '    rankdir=LR;',
        '    splines=spline;',
        '    nodesep=0.5;',
        '    ranksep=1.2;',
        '    node [fontname="Arial"];',
        '    edge [color="#334155", penwidth=1.5, arrowsize=0.8];',
        f'    "{root}" [shape=ellipse, style="filled,bold", fillcolor="#2E1065", fontcolor="#F8FAFC", color="#A855F7", penwidth=3, fontsize=13];'
    ]
    for b_idx, branch in enumerate(branches):
        b_name = str(branch.get("name", f"Subtopic {b_idx+1}")).replace('"', "'")
        dot_lines.append(f'    "{b_name}" [shape=box, style="filled,rounded,bold", fillcolor="#0F172A", fontcolor="#38BDF8", color="#06B6D4", penwidth=2, fontsize=11];')
        dot_lines.append(f'    "{root}" -> "{b_name}";')
        for leaf in branch.get("leaves", []):
            l_name = str(leaf).replace('"', "'")
            dot_lines.append(f'    "{l_name}" [shape=box, style="filled,rounded", fillcolor="#020617", fontcolor="#CBD5E1", color="#475569", penwidth=1, fontsize=9];')
            dot_lines.append(f'    "{b_name}" -> "{l_name}";')
    dot_lines.append('}')
    return "\n".join(dot_lines)

def build_local_fallback_dot(topic_text):
    safe_topic = topic_text.strip().split("\n")[0][:25].replace('"', '') or "Study Topic"
    return f"""
    digraph G {{
        bgcolor="transparent";
        rankdir=LR;
        splines=spline;
        node [fontname="Arial", shape=box, style="filled,rounded", fillcolor="#0F172A", fontcolor="#38BDF8", color="#06B6D4", penwidth=2];
        edge [color="#334155", penwidth=1.5];

        "{safe_topic}" [shape=ellipse, style="filled,bold", fillcolor="#2E1065", fontcolor="#F8FAFC", color="#A855F7", penwidth=3, fontsize=13];
        "Key Principles" [shape=box, style="filled,rounded,bold", fillcolor="#0F172A", fontcolor="#38BDF8", color="#06B6D4", penwidth=2, fontsize=11];
        "Core Mechanisms" [shape=box, style="filled,rounded,bold", fillcolor="#0F172A", fontcolor="#38BDF8", color="#06B6D4", penwidth=2, fontsize=11];

        "{safe_topic}" -> "Key Principles";
        "{safe_topic}" -> "Core Mechanisms";
        "Key Principles" -> "Foundational Concepts";
        "Core Mechanisms" -> "Primary Functions";
    }}
    """

# ==============================================================================
# 5. RETRACTABLE SIDEBAR NAVIGATION HUB
# ==============================================================================
nav_options = [
    "🏠 Executive Command Portal",
    "🚨 Tactical Disaster & Subsea Command",
    "🧭 Subsea Telemetry & SAR Drift Engine",
    "🛡️ Subsea & Emergency Survival Guide",
    "🧠 AI Study & MindMap Suite"
]

with st.sidebar:
    st.image("https://img.icons8.com/color/96/tsunami.png", width=64)
    st.title("Sentinel AI Hub")
    st.caption("Retractable Navigation Panel")
    
    st.radio("Select Platform Engine:", nav_options, key="nav_radio")
    st.markdown("---")
    st.markdown("#### ⚙️ System Status")
    st.caption("• **Gateway:** OpenRouter API")
    st.caption(f"• **Key Status:** {'🟢 Loaded' if OPENROUTER_KEY else '🔴 Missing'}")
    st.caption(f"• **OpenCV Engine:** {'🟢 Active' if HAS_OPENCV else '🟠 Fallback (NumPy)'}")
    st.caption(f"• **TTS Engine:** {'🟢 Active' if HAS_GTTS else '🟠 Disabled (Run `python -m pip install gTTS`)'}")


# ==============================================================================
# MODULE 0: EXECUTIVE COMMAND PORTAL
# ==============================================================================
if st.session_state["nav_radio"] == "🏠 Executive Command Portal":
    st.markdown('<div class="hero-title">🌌 Sentinel AI — Executive Command Portal</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-subtitle">Autonomous Subsea Hazard Analysis, Multi-Model Emergency Intelligence & Adaptive Study Suite</div>', unsafe_allow_html=True)

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("System Readiness", "ONLINE", "100% Operational")
    with m2:
        st.metric("AI Gateway", "OPENROUTER", "Active")
    with m3:
        st.metric("Inference Latency", "< 2.1s", "Realtime Feed")
    with m4:
        st.metric("Active Modules", "4 Engines", "Ready")

    st.markdown("---")
    st.subheader("⚡ Launch Operational Engines")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown(
            """
            <div class="portal-card">
                <span class="status-badge">Primary Module</span>
                <div class="card-title">🚨 Tactical Disaster Command</div>
                <div class="card-desc">
                    Multimodal analysis for flood inundation, tsunami impact, subsea pipeline leaks, with Optical De-Watering & synthetic voice dispatches.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.button("🚀 Open Tactical Command", key="launch_disaster", on_click=navigate_to, args=("🚨 Tactical Disaster & Subsea Command",), use_container_width=True)

    with c2:
        st.markdown(
            """
            <div class="portal-card">
                <span class="status-badge">Functional Engineering</span>
                <div class="card-title">🧭 Subsea Telemetry & SAR</div>
                <div class="card-desc">
                    Real-time hydrostatic pressure, gas toxicity limits ($P_{\\text{O}_2}$), and ocean current vector drift tracking for Search & Rescue.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.button("🧭 Open Hydrostatics & SAR", key="launch_telemetry", on_click=navigate_to, args=("🧭 Subsea Telemetry & SAR Drift Engine",), use_container_width=True)

    with c3:
        st.markdown(
            """
            <div class="portal-card">
                <span class="status-badge">Knowledge Engine</span>
                <div class="card-title">🧠 AI Study & MindMap Suite</div>
                <div class="card-desc">
                    Analyzes textbook notes or technical documentation to produce executive summaries, self-test quizzes, and interactive Graphviz mind maps.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.button("🧠 Open Study Suite", key="launch_study", on_click=navigate_to, args=("🧠 AI Study & MindMap Suite",), use_container_width=True)


# ==============================================================================
# MODULE 1: TACTICAL DISASTER & SUBSEA COMMAND CENTER
# ==============================================================================
elif st.session_state["nav_radio"] == "🚨 Tactical Disaster & Subsea Command":
    st.subheader("🚨 Tactical Disaster & Subsea Inundation Command Center")
    st.caption("Upload incident imagery directly below to trigger AI visual assessment, optical de-watering, and geospatial tracking.")

    st.markdown('<div class="info-box">', unsafe_allow_html=True)
    col_img, col_opts = st.columns([1.1, 1], gap="large")
    
    with col_img:
        st.markdown("##### 📸 Upload Incident / Subsea Imagery")
        main_uploaded_file = st.file_uploader("Drop image here", type=["jpg", "jpeg", "png"], key="main_file_uploader")
        
        apply_dewatering = st.checkbox("🌊 Apply Optical Spectrum De-Watering (Red-Gain Restoration)", value=True)
        
        if main_uploaded_file:
            raw_img = Image.open(main_uploaded_file)
            if apply_dewatering:
                processed_img = restore_underwater_image(raw_img)
                st.image(processed_img, caption="Restored Optical Spectrum Preview (De-Watered)", use_container_width=True)
            else:
                processed_img = raw_img
                st.image(raw_img, caption="Raw Image Preview", use_container_width=True)
        else:
            processed_img = None

    with col_opts:
        st.markdown("##### 📝 Observations & Execution Controls")
        main_user_description = st.text_area(
            "Field / ROV Observations",
            placeholder="e.g. Submerged coastal structures, rising floodwaters, oil spill, pipeline breach...",
            height=90,
            key="main_obs"
        )

        col_m, col_l, col_r = st.columns([1.2, 1, 1])
        with col_m:
            main_selected_model = st.selectbox("AI Model Engine", AVAILABLE_MODELS, key="main_model")
        with col_l:
            main_lat = st.number_input("Latitude", value=28.4595, format="%.4f", key="main_lat")
        with col_r:
            main_lon = st.number_input("Longitude", value=77.0266, format="%.4f", key="main_lon")

        main_submit = st.button("🚀 Run AI Assessment", key="main_run_btn", type="primary", use_container_width=True)
    
    st.markdown('</div>', unsafe_allow_html=True)

    if main_submit:
        if not processed_img:
            st.warning("⚠️ Please upload a disaster or aquatic image first.")
        else:
            with st.spinner(f"🤖 Processing visual hazards via {main_selected_model}..."):
                prompt = f"""
                You are Sentinel AI, an expert disaster response and subsea/aquatic hazard assessment agent.
                Analyze the provided scene image and field context notes.

                CRITICAL INSTRUCTION: WRITE EVERYTHING IN SHORT, EASY-TO-READ BULLET POINTS ONLY.

                ### ⚡ IMMEDIATE ACTIONS REQUIRED (WHAT TO DO FIRST)
                * **Action 1:** [Most critical immediate directive for first responders / diving teams]
                * **Action 2:** [Urgent life safety or containment measure]
                * **Action 3:** [Perimeter isolation or maritime clearance measure]

                ### 1. 🌊 Incident & Aquatic Classification
                * **Disaster Category:** [e.g., Submerged Infrastructure Breach, Coastal Flood, Tsunami Impact]
                * **Severity Rating:** [CRITICAL / HIGH / MEDIUM / LOW]

                ### 2. 📉 Structural & Environmental Hazards
                * **Impact Assessment:** [Concise bullet point]
                * **Primary Hazard:** [Concise bullet point]

                ### 3. 🚨 Tactical Rescue Priorities & Assets Needed
                * **Target Zone 1:** [Immediate target zone for responders/ROVs]
                * **Required Assets:** [List assets needed e.g., Water Rescue Boats, ROVs, Heavy Cranes]

                Field Context Notes: {main_user_description}
                """
                res_text, err = call_selected_gemini(main_selected_model, prompt, processed_img)
                
                if res_text:
                    st.session_state["disaster_result"] = res_text
                    if HAS_GTTS:
                        try:
                            clean_audio_text = res_text.replace("#", "").replace("*", "")[:450]
                            tts = gTTS(text=clean_audio_text, lang='en')
                            fp = io.BytesIO()
                            tts.write_to_fp(fp)
                            st.session_state["audio_bytes"] = fp.getvalue()
                        except Exception:
                            st.session_state["audio_bytes"] = None
                    else:
                        st.session_state["audio_bytes"] = None
                else:
                    st.warning(err)

    if st.session_state["disaster_result"]:
        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "📊 Tactical Briefing", 
            "📻 Radio Voice Dispatch",
            "🔊 Hydrophone Acoustic Analysis", 
            "🗺️ Live Map", 
            "✅ Responder Protocol"
        ])
        
        with tab1:
            st.markdown(st.session_state["disaster_result"])

        with tab2:
            st.subheader("📻 Automated Synthetic Voice Broadcast Dispatch")
            if st.session_state["audio_bytes"]:
                st.audio(st.session_state["audio_bytes"], format="audio/mp3")
            elif not HAS_GTTS:
                st.info("💡 To enable voice dispatches, install gTTS in your terminal: `python -m pip install gTTS`")
            else:
                st.write("No audio dispatch generated.")

        with tab3:
            st.subheader("🔊 Hydrophone Acoustic Analysis")
            audio_file = st.file_uploader("Upload Hydrophone Audio (.wav format)", type=["wav"], key="hydro_wav")
            if audio_file:
                spectrogram_img, spec_err = generate_hydrophone_spectrogram(audio_file)
                if spectrogram_img:
                    st.image(spectrogram_img, caption="Acoustic Frequency Heatmap", use_container_width=True)
                    if st.button("🔎 Analyze Acoustic Signature with AI"):
                        with st.spinner("🤖 Diagnosing acoustic spectrum..."):
                            spec_prompt = "Analyze this acoustic spectrogram from a hydrophone sensor. Identify potential gas leak frequencies, engine cavitation, or high-pressure structural leaks."
                            spec_res, spec_api_err = call_selected_gemini(main_selected_model, spec_prompt, spectrogram_img)
                            if spec_res:
                                st.markdown(spec_res)
                            else:
                                st.warning(spec_api_err)
                else:
                    st.error(spec_err)

        with tab4:
            st.subheader("📍 Geospatial Incident Location Map")
            m = folium.Map(location=[main_lat, main_lon], zoom_start=14)
            folium.Marker([main_lat, main_lon], popup="Disaster Zone Core", icon=folium.Icon(color="info", icon="exclamation-sign")).add_to(m)
            st_folium(m, width=1000, height=450)

        with tab5:
            st.checkbox("1. Establish Perimeter & Secure Maritime/Access Routes", value=False)
            st.checkbox("2. Deploy Search & Rescue / Water Extraction Teams / ROVs", value=False)
            st.checkbox("3. Isolate Utility Feeds & Submerged Feeds", value=False)


# ==============================================================================
# MODULE 2: SUBSEA TELEMETRY & SAR DRIFT ENGINE
# ==============================================================================
elif st.session_state["nav_radio"] == "🧭 Subsea Telemetry & SAR Drift Engine":
    st.subheader("🧭 Subsea Hydrostatics & Ocean Drift Vector Engine")

    col_phys, col_sar = st.columns(2, gap="large")

    with col_phys:
        st.markdown('<div class="info-box">', unsafe_allow_html=True)
        st.markdown("#### ⚡ Hydrostatic Pressure Calculator")
        depth_m = st.number_input("Operating Depth (Meters)", value=120.0, step=10.0)
        o2_mix = st.number_input("Oxygen Gas Ratio (% O₂)", value=21.0, step=1.0)
        
        telemetry = compute_subsea_telemetry(depth_m, o2_mix)
        
        st.metric("Hydrostatic Pressure (bar)", f"{telemetry['pressure_bar']} bar")
        st.metric("Pressure (PSI)", f"{telemetry['pressure_psi']} PSI")
        st.metric("Oxygen Partial Pressure (PPO₂)", f"{telemetry['ppo2']} bar")
        
        if "CRITICAL" in telemetry["status"]:
            st.error(telemetry["status"])
        elif "WARNING" in telemetry["status"]:
            st.warning(telemetry["status"])
        else:
            st.success(telemetry["status"])
            
        st.markdown('</div>', unsafe_allow_html=True)

    with col_sar:
        st.markdown('<div class="info-box">', unsafe_allow_html=True)
        st.markdown("#### 🧭 SAR Ocean Drift Trajectory Calculator")
        orig_lat = st.number_input("Initial Latitude", value=28.4595, format="%.4f")
        orig_lon = st.number_input("Initial Longitude", value=77.0266, format="%.4f")
        current_speed = st.number_input("Ocean Current Speed (Knots)", value=3.5, step=0.5)
        current_heading = st.number_input("Current Bearing Direction (0-360°)", value=135.0, step=5.0)
        elapsed_hours = st.number_input("Elapsed Drift Time (Hours)", value=4.0, step=0.5)

        target_lat, target_lon, drift_km = calculate_drift_vector(
            orig_lat, orig_lon, current_speed, current_heading, elapsed_hours
        )

        st.metric("Projected Drift Distance", f"{drift_km:.2f} km")
        st.write(f"**Predicted Coordinates:** `{target_lat:.4f}° N, {target_lon:.4f}° E`")

        sar_map = folium.Map(location=[orig_lat, orig_lon], zoom_start=11)
        folium.Marker([orig_lat, orig_lon], popup="Incident Location", icon=folium.Icon(color="red")).add_to(sar_map)
        folium.Marker([target_lat, target_lon], popup="Projected SAR Target", icon=folium.Icon(color="blue")).add_to(sar_map)
        folium.PolyLine([(orig_lat, orig_lon), (target_lat, target_lon)], color="#38BDF8", weight=3).add_to(sar_map)
        st_folium(sar_map, width=500, height=260)
        st.markdown('</div>', unsafe_allow_html=True)


# ==============================================================================
# MODULE 3: SUBSEA SURVIVAL GUIDE
# ==============================================================================
elif st.session_state["nav_radio"] == "🛡️ Subsea & Emergency Survival Guide":
    st.subheader("🛡️ Subsea, Inundation & Emergency Survival Protocols")

    disaster_type = st.selectbox(
        "Select Active Crisis Scenario:",
        ["🌊 Coastal Flood & Subsea Inundation", "⚓ Submerged Structure / Vehicle Trapping", "🔥 Wildfire & Industrial Fire"]
    )

    if disaster_type == "🌊 Coastal Flood & Subsea Inundation":
        st.markdown("""
        <div class="info-box">
        <h4>🌊 Coastal Flood Directives</h4>
        <ul>
            <li><b>Evacuate to High Ground Immediately:</b> Move away from low-lying shorelines.</li>
            <li><b>Avoid Submerged Roads:</b> Water depths are deceptive; 6 inches can knock a person down.</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="info-box">
        <h4>⚓ Submerged Trapping Protocols</h4>
        <ul>
            <li><b>Submerged Vehicle Escape:</b> Unbuckle immediately, roll down side windows, and exit before electric systems fail.</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)


# ==============================================================================
# MODULE 4: AI STUDY & MINDMAP SUITE
# ==============================================================================
elif st.session_state["nav_radio"] == "🧠 AI Study & MindMap Suite":
    st.subheader("🧠 Universal AI Study Tool & Graphviz MindMap Engine")

    with st.sidebar:
        st.markdown("---")
        selected_model_study = st.selectbox("Select Model for Study Suite:", AVAILABLE_MODELS, index=0)

    topic_input = st.text_area("📖 Enter Chapter, Topic, or Paste Study Notes:", placeholder="e.g. Chapter on Marine Biology, Quantum Mechanics...", height=140)

    c1, c2 = st.columns(2)
    with c1:
        submit_study = st.button("🧠 Generate Study Guide", use_container_width=True)
    with c2:
        submit_mindmap = st.button("🕸️ Generate Graphviz MindMap", type="primary", use_container_width=True)

    if submit_study:
        if not topic_input.strip():
            st.warning("⚠️ Please enter a topic or paste study notes above.")
        else:
            with st.spinner("🤖 Generating study guide..."):
                study_prompt = f"Analyze: '{topic_input}'. Provide Executive Summary, Key Concepts, Terminology, and Self-Test Questions in concise bullet points."
                res_text, err = call_selected_gemini(selected_model_study, study_prompt)
                if res_text:
                    st.session_state["study_result"] = res_text
                else:
                    st.warning(err)

    if submit_mindmap:
        if not topic_input.strip():
            st.warning("⚠️ Please enter a topic or paste study notes above.")
        else:
            with st.spinner("🤖 Extracting MindMap Concept Hierarchy..."):
                json_prompt = f"""
                Extract a multi-branch mind map for: "{topic_input}".
                Return ONLY valid JSON:
                {{
                  "root": "Main Topic Title",
                  "branches": [
                    {{"name": "Subtopic 1", "leaves": ["Detail 1", "Detail 2"]}}
                  ]
                }}
                """
                raw_res, err = call_selected_gemini(selected_model_study, json_prompt)
                if raw_res:
                    try:
                        clean_json = re.sub(r'```(?:json)?', '', raw_res, flags=re.IGNORECASE).replace('```', '').strip()
                        data = json.loads(clean_json)
                        st.session_state["mindmap_code"] = build_graphviz_dot_from_json(data)
                    except Exception:
                        st.session_state["mindmap_code"] = build_local_fallback_dot(topic_input)
                else:
                    st.session_state["mindmap_code"] = build_local_fallback_dot(topic_input)

    if st.session_state["study_result"]:
        st.markdown("---")
        st.markdown(st.session_state["study_result"])

    if st.session_state["mindmap_code"]:
        st.markdown("---")
        st.subheader("🕸️ Interactive Topic Mind Map")
        try:
            st.graphviz_chart(st.session_state["mindmap_code"], width="stretch")
        except Exception as e:
            st.error(f"Graphviz render error: {e}")