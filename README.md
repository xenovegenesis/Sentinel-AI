# Sentinel AI

### Intelligent Disaster Response | Subsea Intelligence | Adaptive Learning

Sentinel AI is a multi-domain intelligent web application designed for subsea hazard analysis, multimodal disaster intelligence, search and rescue (SAR) telemetry, and adaptive educational support.

Built using **Streamlit** and powered by **Google Gemini models through OpenRouter**, Sentinel AI combines AI-driven analysis with computer vision, geospatial intelligence, acoustic signal processing, and interactive learning tools.

---

## Core Features

### 1. Disaster Intelligence & Subsea Command

Tools for analysing emergency situations and interpreting underwater environments.

- **Multimodal Visual Assessment:** Analyses uploaded incident and aquatic imagery, including coastal floods, tsunamis, and subsea infrastructure breaches, generating structured briefings and priority action items.
- **Underwater Image Restoration:** Uses OpenCV CLAHE and NumPy percentile stretching to improve underwater image visibility and compensate for colour attenuation.
- **Geospatial Intelligence:** Integrates interactive Folium maps for incident coordinate plotting and location visualisation.
- **Acoustic Analysis:** Generates hydrophone spectrograms to assist in analysing acoustic patterns associated with structural leaks and engine cavitation.
- **Automated Voice Dispatches:** Generates audio broadcasts using gTTS for emergency communication.

### 2. Subsea Telemetry & Search and Rescue

A collection of computational tools for subsea analysis and rescue trajectory estimation.

- **Hydrostatic Pressure Calculator:** Calculates pressure in bars and PSI based on operating depth.
- **Gas Physiology Calculator:** Computes oxygen partial pressure (PO₂) for specified gas mixtures and identifies potentially hazardous values.
- **SAR Drift Engine:** Estimates target drift using ocean-current speed, heading, and elapsed time.
- **Rescue Trajectory Mapping:** Visualises projected coordinates and estimated drift paths on interactive maps.

### 3. Emergency Survival Guide

Provides accessible emergency information and safety protocols for various high-risk scenarios.

Topics include:
- Coastal flood evacuation.
- Submerged vehicle emergencies.
- Industrial hazard isolation.
- Subsea emergency preparedness.

### 4. AI Study & MindMap Suite

An AI-assisted learning environment designed to make technical information easier to understand and explore.

- **Adaptive Learning Engine:** Analyses uploaded textbook chapters, notes, and technical documentation.
- **Intelligent Summaries:** Generates concise summaries and explanations of key concepts.
- **Terminology Breakdown:** Identifies and explains important technical vocabulary.
- **Self-Assessment Quizzes:** Generates questions to test understanding.
- **Interactive Mind Maps:** Converts text into structured JSON hierarchies and renders visual mind maps using Graphviz.

---

## Technology Stack

| Category | Technologies |
|---|---|
| Frontend & Framework | Streamlit, Custom CSS |
| AI & Language Models | Google Gemini 2.5 Flash, Gemini 2.5 Flash Lite |
| AI Gateway | OpenRouter API |
| Computer Vision | OpenCV, NumPy |
| Scientific Computing | SciPy, Matplotlib |
| Geospatial Visualisation | Folium, streamlit-folium |
| Audio Generation | gTTS |
| Mind Map Rendering | Graphviz |

---

## Architecture Overview

Sentinel AI brings together several specialised technologies:

1. **User Interface:** Streamlit provides the interactive application interface and dashboard.
2. **AI Processing:** OpenRouter connects the application to Google Gemini models for multimodal analysis and educational assistance.
3. **Computational Processing:** OpenCV, NumPy, and SciPy
