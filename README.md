# Emma AI 🤖

**Emma AI** is a multimodal university assistant that combines computer vision, voice interaction, conversational AI, and robot control in one system.

**Lead Developer:** Hamad Khan (Jan 2025 – Dec 2026)

## What Emma Does
- **Sees** — YOLO-based object detection with OpenCV
- **Listens** — speech recognition with wake-word activation
- **Converses** — Gemini AI responses with persistent memory across interactions
- **Acts** — robot control integrated with the assistant
- **Interface** — Python + Streamlit front end

## Tech Stack
- Python, Streamlit
- YOLO, OpenCV (computer vision)
- Gemini AI (conversation + persistent memory)
- Speech recognition / wake-word
- Robot control

## About the Developer
Hamad Khan — BS Smart Computing AI student at Kyungdong University Global, South Korea (expected graduation 19 February 2027). Open to AI/ML and robotics internships in Korea and remote.

- GitHub: https://github.com/hamad819
- LinkedIn: https://www.linkedin.com/in/hammad-khan-56903224b
- Email: hamadkhandara@gmail.com
## 📁 Project Structure

Source modules are being organized into folders. The cleaned source code will be added module by module — secrets and API keys must stay in a `.env` file (see `.gitignore`), never in code.

```
Emma-Robot/
├── main.py            # Entry-point scaffold (imports wired once modules are added)
├── requirements.txt   # Evidenced dependencies — confirm versions against the dev environment
├── .gitignore
├── vision/            # YOLO object detection + OpenCV module
├── voice/             # Speech recognition + wake-word activation module
├── conversation/      # Gemini AI conversation + persistent memory module
├── robotics/          # Robot control module
└── interface/         # Streamlit dashboard/interface module
```

Each module folder contains a README describing what belongs there.
