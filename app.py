import os
import subprocess
import tempfile
from typing import Literal
import cv2
import imageio_ffmpeg
import streamlit as st
from pydantic import BaseModel, Field
from google import genai
from google.genai import types
from dotenv import load_dotenv



load_dotenv(override=True)

class Observation(BaseModel):
    timestamp: str = Field(description="Timestamp in MM:SS format")
    category: Literal["Strength", "Improvement Needed", "Technical / Setup Issue"]
    detail: str = Field(description="Concrete observation grounded in video/audio evidence")

class ClassAssessment(BaseModel):
    overall_quality: Literal["Poor", "Average", "Good", "Excellent"]
    confidence_summary: str = Field(
        description="2-3 sentence summary explaining why this rating applies based on 8x8's evaluation criteria"
    )
    has_8x8_background: Literal["Yes", "No", "Partially / Visual Clipping"]
    camera_and_lighting_ok: Literal["Yes", "No (Camera Off / Face Obscured / Poor Lighting)"]
    rapport_and_new_joiner_intro: Literal["Strong", "Partial", "Missing (Jumped straight to lesson)"]
    individual_student_engagement: Literal["Strong (Calls students by name)", "Moderate", "Weak"]
    homework_assigned: Literal["Yes", "No / Not Observed"]
    engagement_and_energy_score: int = Field(ge=1, le=5, description="Warmth, happy energy, and 1-on-1 student questioning (1-5)")
    class_structure_score: int = Field(ge=1, le=5, description="Warm intro/rapport, pacing, clarity, and HW/wrap-up (1-5)")
    visual_and_audio_setup_score: int = Field(ge=1, le=5, description="8x8 background, face visibility, lighting, and audio clarity (1-5)")
    misleading_signal_check: str = Field(
        description="Analysis of subtle/misleading cues (e.g., productive thinking pauses vs. dead air, or good questioning undermined by camera/background issues)"
    )
    observations: list[Observation] = Field(
        description="5 to 7 specific, timestamped observations covering setup, rapport, questioning, energy, and wrap-up"
    )
    actionable_recommendations: list[str] = Field(
        description="2 to 3 specific, constructive coaching tips for the tutor"
    )


import time
from google.genai.errors import APIError

def evaluate_with_gemini(prompt_parts):
    # Start with the model Google recommended in your error.
    candidate_models = [
        "gemini-3.5-flash-lite",
    ]

    last_err = None

    for model_id in candidate_models:
        for attempt in range(3):
            try:
                result = evaluate_with_gemini(prompt_parts)

                if not response.text:
                    raise RuntimeError("Gemini returned an empty response.")

                return ClassAssessment.model_validate_json(response.text)

            except APIError as err:
                last_err = err

                if err.code == 404:
                    break

                if err.code in (429, 500, 503):
                    time.sleep(2 * (attempt + 1))
                    continue

                raise

    raise RuntimeError(
        f"No configured Gemini model succeeded. Last error: {last_err}"
    )

SYSTEM_RUBRIC = """
You are an expert QA evaluator assessing online children's class recordings for 8x8.
You are given timestamped video frames sampled across the entire class PLUS the full class audio track (and optional transcript).
Evaluate BOTH visual frames and audio signals against 8x8's official teaching quality rubric:

### Core Evaluation Signals (Audio + Visual + Pedagogical):
1. **Visual Setup & Camera Presence (Inspect the video frames carefully!):**
   - Official 8x8 virtual background usage (missing background or severe background blur/clipping lowers quality).
   - Tutor's camera must stay ON with their face clearly visible and well-lit (turning camera off while teaching, sitting in the dark, or obscuring the face is a major quality issue).
2. **Opening Rapport & Inclusivity (Listen to the audio & early frames):**
   - Warm greeting, rapport building, and giving time for new joiners to self-introduce before diving into revision or new topics.
3. **Individual 1-on-1 Engagement & Energy:**
   - Calling students individually by name to ask questions and ensuring everyone in the class participates.
   - Happy, pleasant, energetic communication style appropriate for children (monotone or flat delivery reduces rating).
4. **Lesson Structure & Homework (HW):**
   - Clear explanations, effective use of screen/visuals/topic videos, assigning homework (HW), and a proper conclusion.

### Classification Tiers (Map strictly to these 4 labels):
- **Excellent**: Official 8x8 background properly set; clear, well-lit face visibility; warm rapport building; calls every student individually by name; energetic, happy tone; assigns homework (HW) and wraps up well.
- **Good**: Good introduction and rapport; 8x8 background present; involves students individually; clear instruction, though minor gaps exist (e.g., forgot to assign HW, or needs slightly more pleasant/energetic interaction).
- **Average**: Basic lesson delivery and some 1-on-1 questioning, but noticeably held back by low vocal energy/flat tone, missing HW, poor lighting, or visual clarity issues with the virtual background.
- **Poor** (includes Weak & Quality-Issue classes): Major setup or pedagogical gaps—such as no 8x8 background, camera turned off during teaching, face not visible, jumping straight into teaching/revision with zero rapport or new-joiner introductions, or flat/unengaging communication.

### Nuance & Misleading Signals:
- Do NOT rely solely on transcript text. A tutor can ask good questions in text yet still be **Poor** or **Average** if their camera is off, their face isn't visible, lighting is dark, or they lack the 8x8 background.
- Conversely, a 10-20 second quiet pause after calling a child's name to answer is productive thinking time, not dead air.
- Always cite exact `MM:SS` timestamps from the frames and audio.
"""

def extract_multimodal_parts(video_path: str, num_frames: int = 16) -> list:
    parts = []
    # 1. Extract evenly spaced timestamped frames via OpenCV
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration_sec = total_frames / fps if total_frames > 0 else 0

    if total_frames > 0:
        indices = [int(i * (total_frames - 1) / max(1, num_frames - 1)) for i in range(num_frames)]
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret:
                continue
            h, w = frame.shape[:2]
            if w > 640:
                frame = cv2.resize(frame, (640, int(h * 640 / w)))
            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
            if ok:
                sec = int(idx / fps)
                ts = f"{sec // 60:02d}:{sec % 60:02d}"
                parts.append(f"[Video Frame at {ts}]")
                parts.append(types.Part.from_bytes(data=buf.tobytes(), mime_type="image/jpeg"))
    cap.release()

    # 2. Extract lightweight compressed mono MP3 audio via bundled ffmpeg
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    audio_path = video_path + "_audio.mp3"
    try:
        subprocess.run(
            [ffmpeg_exe, "-y", "-i", video_path, "-vn", "-ac", "1", "-ar", "16000", "-b:a", "24k", audio_path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        if os.path.exists(audio_path) and os.path.getsize(audio_path) < 14 * 1024 * 1024:
            with open(audio_path, "rb") as af:
                parts.append(f"[Full Class Audio Track — Duration {int(duration_sec // 60):02d}:{int(duration_sec % 60):02d}]")
                parts.append(types.Part.from_bytes(data=af.read(), mime_type="audio/mp3"))
    finally:
        if os.path.exists(audio_path):
            os.remove(audio_path)

    return parts

st.set_page_config(page_title="8x8 Class Quality Evaluator", page_icon="🎓", layout="wide")
st.title("🎓 8x8 Online Class Quality Evaluator")
st.caption("Multimodal QA assessment combining visual setup checks, vocal energy analysis, and pedagogical structure.")

api_key = (os.getenv("GEMINI_API_KEY") or st.secrets.get("GEMINI_API_KEY", "")).strip()
if not api_key:
    st.error("Missing GEMINI_API_KEY. Add it to your .env file or Streamlit Cloud Secrets.")
    st.stop()

client = genai.Client(
    api_key=api_key,
    vertexai=False
)

col_up1, col_up2 = st.columns(2)
with col_up1:
    uploaded_video = st.file_uploader(
        "1. Upload Class Recording (.mp4, .mov, .webm) *",
        type=["mp4", "mov", "webm"]
    )
with col_up2:
    uploaded_transcript = st.file_uploader(
        "2. Optional Transcript File (.txt, .srt, .vtt)",
        type=["txt", "srt", "vtt"]
    )

if uploaded_video is not None:
    col_vid, col_res = st.columns([1, 1.35], gap="large")

    with col_vid:
        st.video(uploaded_video)

    with col_res:
        if st.button("🔍 Evaluate Class Recording", type="primary", use_container_width=True):
            tmp_path = None
            try:
                transcript_text = ""
                if uploaded_transcript is not None:
                    transcript_text = uploaded_transcript.read().decode("utf-8", errors="ignore").strip()

                with st.spinner("Extracting timestamped video frames & audio track..."):
                    suffix = os.path.splitext(uploaded_video.name)[1] or ".mp4"
                    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                        tmp.write(uploaded_video.read())
                        tmp_path = tmp.name

                    multimodal_parts = extract_multimodal_parts(tmp_path, num_frames=16)

                with st.spinner("Evaluating classroom setup, vocal energy, and pedagogy..."):
                    prompt_parts = [SYSTEM_RUBRIC] + multimodal_parts
                    if transcript_text:
                        prompt_parts.append(f"Reference Transcript Provided:\n{transcript_text[:20000]}")

                    response = client.models.generate_content(
                          model="gemini-3.5-flash-lite",
                        contents=prompt_parts,
                        config=types.GenerateContentConfig(
                            response_mime_type="application/json",
                            response_schema=ClassAssessment,
                            temperature=0.15,
                        ),
                    )
                    result = ClassAssessment.model_validate_json(response.text)

                badge_colors = {
                    "Excellent": "green",
                    "Good": "blue",
                    "Average": "orange",
                    "Poor": "red",
                }
                color = badge_colors[result.overall_quality]
                st.markdown(f"### Overall Classification: :{color}[**{result.overall_quality}**]")
                st.write(result.confidence_summary)

                m1, m2, m3 = st.columns(3)
                m1.metric("Engagement & Energy", f"{result.engagement_and_energy_score} / 5")
                m2.metric("Class Structure & HW", f"{result.class_structure_score} / 5")
                m3.metric("Visual & Audio Setup", f"{result.visual_and_audio_setup_score} / 5")

                with st.expander("📋 8x8 Classroom QA Signal Breakdown", expanded=True):
                    c1, c2 = st.columns(2)
                    c1.markdown(f"- **8x8 Virtual Background:** `{result.has_8x8_background}`")
                    c1.markdown(f"- **Camera & Lighting:** `{result.camera_and_lighting_ok}`")
                    c1.markdown(f"- **Homework Assigned:** `{result.homework_assigned}`")
                    c2.markdown(f"- **Rapport & New Joiner Intro:** `{result.rapport_and_new_joiner_intro}`")
                    c2.markdown(f"- **1-on-1 Student Attention:** `{result.individual_student_engagement}`")

                st.info(f"**Signal & Nuance Check:** {result.misleading_signal_check}")

                st.subheader("Timestamped Observations")
                for obs in result.observations:
                    icon = "✅" if obs.category == "Strength" else ("⚠️" if obs.category == "Improvement Needed" else "🔧")
                    st.markdown(f"- **{obs.timestamp}** {icon} *{obs.category}*: {obs.detail}")

                st.subheader("Coaching Recommendations")
                for tip in result.actionable_recommendations:
                    st.markdown(f"- {tip}")

            except Exception as e:
                st.error(f"Evaluation failed: {e}")
            finally:
                if tmp_path and os.path.exists(tmp_path):
                    os.remove(tmp_path)