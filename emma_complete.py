"""
╔══════════════════════════════════════════════════════════════════╗
║                                                                  ║
║          🤖  EMMA — COMPLETE AI ROBOT SYSTEM                     ║
║          Kyungdong University Global (KDU)                       ║
║                                                                  ║
║  Student  : Hamad Khan                                           ║
║  Course   : Smart Computing — Problem Solving Concepts           ║
║  Project  : AI Robot University Assistant                        ║
║                                                                  ║
╠══════════════════════════════════════════════════════════════════╣
║  FEATURES:                                                       ║
║  ✅ Wake Word Detection (always listening)                        ║
║  ✅ Speech to Text (Vosk)                                         ║
║  ✅ Gemini 2.5 Flash AI                                           ║
║  ✅ Text to Speech (gTTS)                                         ║
║  ✅ YOLO Vision (object detection)                                ║
║  ✅ Facial Landmarks (MediaPipe + CNN)                            ║
║  ✅ Emotion Detection (voice + face)                              ║
║  ✅ Memory System (remembers students)                            ║
║  ✅ Multi-Language (English, Urdu, Korean)                        ║
║  ✅ KDU University Database (timetable, assignments etc)          ║
║  ✅ WhatsApp Notifications (Twilio)                               ║
║  ✅ ESP32 WiFi Servo Control (Continuous Rotation)                ║
╠══════════════════════════════════════════════════════════════════╣
║  SETUP:                                                          ║
║  1. pip install vosk pyaudio pygame gtts                         ║
║  2. pip install google-genai ultralytics opencv-python           ║
║  3. pip install mediapipe tensorflow librosa                     ║
║  4. pip install requests twilio numpy                            ║
║  5. python emma_complete.py                                      ║
╚══════════════════════════════════════════════════════════════════╝
"""

# ==================== IMPORTS ====================
import os, cv2, json, time, requests, threading
import numpy as np
import librosa
from collections import deque
from datetime import datetime, timedelta
from pathlib import Path
from threading import Thread

# Voice
import vosk, pyaudio, pygame
from gtts import gTTS

# AI
from google import genai
from ultralytics import YOLO

# MediaPipe
try:
    import mediapipe as mp  # type: ignore
    MP_AVAILABLE = True
except ImportError:
    MP_AVAILABLE = False
    print("⚠️  MediaPipe not installed. Facial landmarks disabled.")
    print("   To enable: pip install mediapipe")

# Twilio
try:
    from twilio.rest import Client as TwilioClient
    TWILIO_AVAILABLE = True
except: TWILIO_AVAILABLE = False

# TensorFlow
try:
    import tensorflow as tf  # type: ignore
    from tensorflow import keras  # type: ignore
    from tensorflow.keras import layers  # type: ignore
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    print("⚠️  TensorFlow not installed. Advanced emotion detection disabled.")
    print("   To enable: pip install tensorflow")

# ==================== ⚙️  CONFIG ====================
# 🔑 API Keys
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
TWILIO_SID     = os.getenv("TWILIO_ACCOUNT_SID", "")
TWILIO_TOKEN   = os.getenv("TWILIO_AUTH_TOKEN", "")
TWILIO_FROM    = os.getenv("TWILIO_FROM_NUMBER", "")
WHATSAPP_TO    = os.getenv("WHATSAPP_TO_NUMBER", "")

# 📡 ESP32 WiFi Settings (Updated)
EMMA_ESP32_IP  = "192.168.0.180"
WEMOS_URL      = f"http://{EMMA_ESP32_IP}"
ESP32_TIMEOUT  = 3

# 🎙️  Voice models
VOSK_MODEL_PATH      = r"Build Your AI Robot - Basic\Resources\vosk-model-en-us-0.22"
VOSK_WAKE_MODEL_PATH = r"Build Your AI Robot - Basic\Resources\vosk-model-small-en-us-0.15"

# 🤖 Robot identity
ROBOT_NAME   = "Emma"
UNI_NAME     = "Kyungdong University Global"
UNI_SHORT    = "KDU Global"
UNI_WEBSITE  = "https://global.kduniv.ac.kr"
UNI_EMAIL    = "admissions@kduniv.ac.kr"
UNI_LOCATION = "Goseong-gun, Gangwon-do, South Korea"

# 🎯 Wake words (all languages)
WAKE_WORDS    = ["emma", "maham ", "kdu", "university", "assistant",
                 "ایما", "에마", "어시스턴트"]
WAKE_COOLDOWN = 2.0

# 📷 Camera
CAMERA_INDEX  = 1
FRAME_W, FRAME_H = 640, 480

# 🎯 YOLO
YOLO_MODEL        = "yolo11s.pt"
YOLO_CONF         = 0.5
ANNOUNCE_COOLDOWN = 15.0
yolo_last_announced = {}
INTERESTING_OBJECTS = {
    "person","dog","cat","bird","laptop",
    "cell phone","book","cup","bottle","backpack","chair"
}

# 🌐 Languages
SUPPORTED_LANGUAGES = {
    "en": {"name":"English",  "gtts":"en",
           "greeting": f"Hello! I am Emma, KDU's AI assistant. How can I help you?",
           "switch_msg": "Switching to English."},
    "ur": {"name":"Urdu",    "gtts":"ur",
           "greeting": "السلام علیکم! میں ایما ہوں۔ میں آپ کی کیا مدد کر سکتی ہوں؟",
           "switch_msg": "اردو میں تبدیل ہو رہی ہوں۔"},
    "ko": {"name":"Korean",  "gtts":"ko",
           "greeting": "안녕하세요! 저는 에마입니다. 무엇을 도와드릴까요?",
           "switch_msg": "한국어로 전환합니다."},
}
LANG_KEYWORDS = {
    "ur": ["کیا","ہے","میں","آپ","کا","کی","مجھے","ٹائم","کلاس","استاد"],
    "ko": ["안녕","이에요","어디","뭐","언제","시간표","과제","교수님"],
    "en": ["what","where","when","how","tell","timetable","assignment","teacher"],
}
EMOTION_LABELS = ["happy","sad","angry","surprised","neutral","fearful"]

# Database
DB_PATH = "kdu_university.db"

# Memory
MEMORY_FILE = Path("emma_complete_memory.json")

# ==================== LOGGING ====================
def log(state, message):
    icons = {
        "idle":"💤","wake":"👂","listen":"🎙️ ","think":"🤔","speak":"🗣️ ",
        "gesture":"🤖","memory":"🧠","vision":"🔍","emotion":"🎭",
        "face":"👁️ ","track":"🎯","lang":"🌐","esp":"📡",
        "whatsapp":"💬","uni":"🎓","error":"⚠️ ","system":"⚙️ ",
    }
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"  {icons.get(state,'•')} [{ts}] [{state.upper():8s}] {message}")


# ==================== DATABASE ====================
import sqlite3

def get_db():
    if not Path(DB_PATH).exists():
        log("system", f"Database not found: {DB_PATH} — run kdu_db.py first!")
        return None
    return sqlite3.connect(DB_PATH)

def db_query(sql, params=()):
    conn = get_db()
    if not conn: return []
    try:
        c = conn.cursor()
        c.execute(sql, params)
        rows = c.fetchall()
        conn.close()
        return rows
    except Exception as e:
        log("error", f"DB: {e}")
        return []

def get_todays_timetable(semester=1):
    day = datetime.now().strftime("%A")
    return db_query("""
        SELECT co.name,co.code,t.start_time,t.end_time,t.room,co.teacher
        FROM timetable t JOIN courses co ON t.course_id=co.id
        WHERE t.day=? AND t.semester=? ORDER BY t.start_time
    """, (day, semester))

def get_upcoming_assignments(days=7):
    today    = datetime.now().strftime("%Y-%m-%d")
    deadline = (datetime.now()+timedelta(days=days)).strftime("%Y-%m-%d")
    return db_query("""
        SELECT a.title,co.name,a.due_date,a.due_time,a.posted_by
        FROM assignments a JOIN courses co ON a.course_id=co.id
        WHERE a.due_date BETWEEN ? AND ? ORDER BY a.due_date
    """, (today, deadline))

def get_announcements(limit=3):
    return db_query("""
        SELECT title,body,category,posted_by,important
        FROM announcements ORDER BY important DESC,posted_at DESC LIMIT ?
    """, (limit,))

def get_teacher(keyword):
    rows = db_query("""
        SELECT name,title,department,email,office,office_hours
        FROM teachers WHERE name LIKE ? OR department LIKE ?
    """, (f"%{keyword}%",)*2)
    return rows[0] if rows else None

def get_location(keyword):
    rows = db_query("""
        SELECT name,building,floor,description,hours
        FROM locations WHERE name LIKE ? OR description LIKE ?
    """, (f"%{keyword}%",)*2)
    return rows[0] if rows else None

def get_programs():
    return db_query("SELECT name,level,medium,duration FROM programs")

def get_scholarships():
    return db_query("SELECT name,coverage,eligibility,deadline FROM scholarships")

def search_faq(text):
    rows = db_query("""
        SELECT question,answer FROM faqs
        WHERE question LIKE ? OR answer LIKE ?
    """, (f"%{text[:30]}%",)*2)
    return rows[0] if rows else None


# ==================== MEMORY ====================
def load_memory():
    if MEMORY_FILE.exists():
        with open(MEMORY_FILE) as f: return json.load(f)
    return {
        "student_name":"","program":"","preferred_lang":"en",
        "facts":[],"conversation_count":0,"last_seen":None
    }

def save_memory(m):
    with open(MEMORY_FILE,"w") as f: json.dump(m, f, indent=2)


# ==================== WHATSAPP ====================
class WhatsApp:
    def __init__(self):
        if TWILIO_AVAILABLE and TWILIO_TOKEN:
            try:
                self.client  = TwilioClient(TWILIO_SID, TWILIO_TOKEN)
                self.enabled = True
                log("whatsapp","Twilio ready ✓")
            except: self.enabled = False
        else: self.enabled = False

    def send(self, msg, to=WHATSAPP_TO):
        if not self.enabled:
            log("whatsapp", f"[DISABLED] {msg[:50]}")
            return
        try:
            self.client.messages.create(from_=TWILIO_FROM, body=msg, to=to)
            log("whatsapp","Sent ✓")
        except Exception as e:
            log("error", f"WhatsApp: {e}")

    def send_timetable(self, rows):
        if not rows:
            return self.send(f"📅 No classes today at {UNI_SHORT}!")
        day  = datetime.now().strftime("%A")
        text = f"📅 *{UNI_SHORT} — {day}*\n\n"
        for n,c,s,e,r,t in rows:
            text += f"🕐 {s}-{e} | {n}\n📍 {r} | 👨‍🏫 {t}\n\n"
        self.send(text)

    def send_assignments(self, rows):
        if not rows:
            return self.send("✅ No assignments due this week!")
        text = f"📝 *{UNI_SHORT} — Assignments*\n\n"
        for title,course,due,_,teacher in rows:
            text += f"• *{title}*\n  📚 {course}\n  ⏰ {due}\n  👨‍🏫 {teacher}\n\n"
        self.send(text)


# ==================== CONFIG ====================

EMMA_ESP32_IP = "192.168.0.131"

EMMA_ESP32_URL = f"http://{EMMA_ESP32_IP}"

ESP32_TIMEOUT = 3


# ==================== LOGGER ====================

def log(tag, msg):

    print(f"[{tag.upper()}] {msg}")


# ==================== ESP8266 SERVOS ====================

class ESP32Servos:

    def __init__(self):

        # 90 = STOP for continuous servos
        self.last = [90, 90, 90]

        try:

            requests.get(
                f"{EMMA_ESP32_URL}",
                timeout=ESP32_TIMEOUT
            )

            log("esp8266", f"Connected ✓ IP={EMMA_ESP32_IP}")

        except Exception as e:

            log("esp8266", f"Not connected: {e}")


    def move(self, s1=None, s2=None, s3=None):

        t1 = s1 if s1 is not None else self.last[0]
        t2 = s2 if s2 is not None else self.last[1]
        t3 = s3 if s3 is not None else self.last[2]

        # keep values safe
        t1 = max(0, min(180, t1))
        t2 = max(0, min(180, t2))
        t3 = max(0, min(180, t3))

        try:

            url = f"{EMMA_ESP32_URL}/?l={t1}&r={t2}&h={t3}"

            requests.get(url, timeout=ESP32_TIMEOUT)

            self.last = [t1, t2, t3]

            print(f"Move -> L:{t1} R:{t2} H:{t3}")

        except Exception as e:

            print("Servo error:", e)


    def stop(self):

        self.move(s1=90, s2=90, s3=90)


    def reset(self):

        self.move(s1=90, s2=90, s3=90)

    def hello(self):
        """Hello gesture - right hand wave"""
        log("gesture", "Hello wave")
        self.stop()
        for _ in range(3):
            self.move(s2=180)
            time.sleep(0.5)
            self.move(s2=90)
            time.sleep(0.3)
            self.move(s2=0)
            time.sleep(0.5)
            self.move(s2=90)
            time.sleep(0.3)
        self.stop()

    def thinking(self):
        """Thinking gesture"""
        log("gesture", "Thinking")
        self.move(s3=180)
        time.sleep(0.6)
        self.move(s3=90)
        time.sleep(0.3)
        self.move(s3=0)
        time.sleep(0.6)
        self.move(s3=90)

    def excited(self):
        """Excited gesture - both hands"""
        log("gesture", "Excited")
        for _ in range(4):
            self.move(s1=180, s2=0)
            time.sleep(0.3)
            self.move(s1=0, s2=180)
            time.sleep(0.3)
            self.move(s1=90, s2=90)
            time.sleep(0.2)
        self.stop()

    def sad(self):
        """Sad gesture - slow drooping"""
        log("gesture", "Sad")
        self.move(s3=45)
        time.sleep(0.5)
        self.move(s3=90)

    def nod(self):
        """Nod gesture"""
        log("gesture", "Nod")
        for _ in range(2):
            self.move(s3=180)
            time.sleep(0.4)
            self.move(s3=90)
            time.sleep(0.2)
            self.move(s3=0)
            time.sleep(0.4)
            self.move(s3=90)
        self.stop()


# ==================== GESTURES ====================

def hello_gesture(esp):

    log("gesture", "Hello Gesture")

    esp.stop()

    # right hand wave
    for _ in range(3):

        esp.move(s2=180)
        time.sleep(0.5)

        esp.move(s2=90)
        time.sleep(0.3)

        esp.move(s2=0)
        time.sleep(0.5)

        esp.move(s2=90)
        time.sleep(0.3)

    esp.stop()


def thinking_gesture(esp):

    log("gesture", "Thinking Gesture")

    esp.move(s3=180)
    time.sleep(0.6)

    esp.move(s3=90)
    time.sleep(0.3)

    esp.move(s3=0)
    time.sleep(0.6)

    esp.move(s3=90)


def excited_gesture(esp):

    log("gesture", "Excited Gesture")

    for _ in range(4):

        esp.move(s1=180, s2=0)
        time.sleep(0.3)

        esp.move(s1=0, s2=180)
        time.sleep(0.3)

        esp.move(s1=90, s2=90)
        time.sleep(0.2)

    esp.stop()


def nod_gesture(esp):

    log("gesture", "Nod Gesture")

    for _ in range(2):

        esp.move(s3=180)
        time.sleep(0.4)

        esp.move(s3=90)
        time.sleep(0.2)

        esp.move(s3=0)
        time.sleep(0.4)

        esp.move(s3=90)

    esp.stop()


# ==================== MAIN ====================

esp = ESP32Servos()

time.sleep(1)

hello_gesture(esp)

time.sleep(1)

thinking_gesture(esp)

time.sleep(1)

excited_gesture(esp)

time.sleep(1)

nod_gesture(esp)

time.sleep(1)

esp.stop()

print("Emma Ready 🤖")


# ==================== FACIAL LANDMARKS ====================
class LandmarkDetector:
    def __init__(self):
        if not MP_AVAILABLE:
            log("face","MediaPipe not available — landmarks disabled")
            self.enabled = False
            return
        
        self.enabled = True
        self.face_mesh = mp.solutions.face_mesh.FaceMesh(
            max_num_faces=5, refine_landmarks=True,
            min_detection_confidence=0.5, min_tracking_confidence=0.5
        )
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_styles  = mp.solutions.drawing_styles
        log("face","MediaPipe Face Mesh ready ✓")

    def process(self, frame):
        if not self.enabled:
            return frame, []
        
        rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb)
        emotions= []

        if results.multi_face_landmarks:
            for face_lm in results.multi_face_landmarks:
                self.mp_drawing.draw_landmarks(
                    frame, face_lm,
                    mp.solutions.face_mesh.FACEMESH_CONTOURS,
                    None,
                    mp.solutions.drawing_styles.get_default_face_mesh_contours_style()
                )
                lm  = face_lm.landmark
                try:
                    mouth_open = abs(lm[0].y - lm[17].y)
                    mouth_w    = abs(lm[61].x - lm[291].x)
                    smile      = mouth_w / (mouth_open + 1e-6)
                    if smile > 3.5:   emotions.append("happy")
                    elif mouth_open > 0.06: emotions.append("surprised")
                    else:             emotions.append("neutral")
                except: emotions.append("neutral")

            count = len(results.multi_face_landmarks)
            cv2.putText(frame, f"Faces: {count} | Landmarks: 468",
                        (10,FRAME_H-30), cv2.FONT_HERSHEY_SIMPLEX, 0.5,(0,255,255),1)

        return frame, emotions

    def close(self):
        if self.enabled and hasattr(self, 'face_mesh'):
            self.face_mesh.close()


# ==================== VISION (YOLO Objects) ====================
class Vision:
    def __init__(self):
        log("vision",f"Loading YOLO: {YOLO_MODEL}")
        self.model      = YOLO(YOLO_MODEL)
        self.labels     = self.model.names
        self.cap        = None
        self.fps_buf    = deque([],maxlen=30)
        self.fps_avg    = 0
        log("vision","YOLO ready ✓")

    def start_cam(self):
        if self.cap is None or not self.cap.isOpened():
            self.cap = cv2.VideoCapture(CAMERA_INDEX)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_W)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)

    def stop_cam(self):
        if self.cap and self.cap.isOpened():
            self.cap.release(); self.cap=None

    def scan_objects(self, max_frames=10):
        self.start_cam()
        counts = {}
        for _ in range(max_frames):
            ret,frame = self.cap.read()
            if not ret: continue
            results = self.model(frame,verbose=False)
            seen = set()
            for box in results[0].boxes:
                if box.conf.item() >= YOLO_CONF:
                    name = self.labels[int(box.cls.item())]
                    if name not in seen:
                        counts[name] = counts.get(name,0)+1
                        seen.add(name)
        return [o for o,c in counts.items() if c >= max_frames*0.3]

    def check_proactive(self, objects):
        now = time.time()
        for obj in objects:
            if obj in INTERESTING_OBJECTS:
                if now - yolo_last_announced.get(obj,0) > ANNOUNCE_COOLDOWN:
                    yolo_last_announced[obj] = now
                    return obj
        return None


# ==================== EMOTION DETECTOR ====================
class EmotionDetector:
    def __init__(self, sr=16000): self.sr=sr

    def analyse_voice(self, audio_bytes):
        try:
            audio = np.frombuffer(audio_bytes,dtype=np.int16).astype(np.float32)/32768.0
            if len(audio) < self.sr*0.3: return "calm"
            rms   = float(np.sqrt(np.mean(audio**2)))
            onset = librosa.onset.onset_strength(y=audio,sr=self.sr)
            tempo = float(librosa.beat.tempo(onset_envelope=onset,sr=self.sr)[0])
            if rms>0.15 and tempo>140: return "excited"
            elif rms<0.04:             return "sad"
            elif rms>0.12:             return "nervous"
            else:                       return "calm"
        except: return "calm"


# ==================== LANGUAGE MANAGER ====================
class LangManager:
    def __init__(self, default="en"):
        self.lang = default
        log("lang",f"Language: {SUPPORTED_LANGUAGES[default]['name']}")

    def detect(self, text):
        tl = text.lower()
        scores = {l:0 for l in SUPPORTED_LANGUAGES}
        for lang,keywords in LANG_KEYWORDS.items():
            for kw in keywords:
                if kw in text or kw in tl: scores[lang]+=1
        best = max(scores, key=scores.get)
        if scores[best] > 0 and best != self.lang:
            self.lang = best
            log("lang",f"Switched to: {SUPPORTED_LANGUAGES[best]['name']}")
        return self.lang

    def check_switch(self, text):
        tl = text.lower()
        if any(p in tl for p in ["speak english","english mein","switch to english"]): return "en"
        if any(p in tl for p in ["urdu mein","speak urdu","اردو میں"]): return "ur"
        if any(p in tl for p in ["speak korean","korean mein","한국어로"]): return "ko"
        return None

    def speak(self, text, client=None):
        gtts_code = SUPPORTED_LANGUAGES[self.lang]["gtts"]
        _tts_speak(text, gtts_code)


# ==================== TTS ====================
pygame.mixer.init()

def _tts_speak(text, lang_code="en"):
    try:
        log("speak",f'"{text[:70]}{"…" if len(text)>70 else ""}" [{lang_code}]')
        fname = f"reply_{int(time.time())}.mp3"
        gTTS(text=text, lang=lang_code).save(fname)
        pygame.mixer.music.load(fname)
        pygame.mixer.music.play()
        while pygame.mixer.music.get_busy():
            pygame.time.Clock().tick(5)
        pygame.mixer.music.unload()
        time.sleep(0.2)
        os.remove(fname)
    except Exception as e:
        log("error",f"TTS: {e}")

def play_sound(f):
    try:
        pygame.mixer.music.load(f); pygame.mixer.music.play()
        while pygame.mixer.music.get_busy(): pygame.time.Clock().tick(5)
    except: pass


# ==================== WAKE WORD ====================
last_wake_time = 0

def listen_wake_word(stream, recognizer):
    global last_wake_time
    data = stream.read(4096, exception_on_overflow=False)
    if recognizer.AcceptWaveform(data):
        text = json.loads(recognizer.Result()).get("text","").strip().lower()
        if text and any(w in text for w in WAKE_WORDS):
            now = time.time()
            if now - last_wake_time > WAKE_COOLDOWN:
                last_wake_time=now; log("wake",f'"{text}"'); return True
    else:
        partial = json.loads(recognizer.PartialResult()).get("partial","").strip().lower()
        if any(w in partial for w in WAKE_WORDS):
            now = time.time()
            if now - last_wake_time > WAKE_COOLDOWN:
                last_wake_time=now; recognizer.Result(); return True
    return False


# ==================== STT ====================
def listen_command(vosk_model_full, emotion_det):
    mic    = pyaudio.PyAudio()
    stream = mic.open(format=pyaudio.paInt16,channels=1,rate=16000,
                      input=True,frames_per_buffer=4096)
    recog  = vosk.KaldiRecognizer(vosk_model_full,16000)
    stream.start_stream()
    log("listen","Listening …")
    try:
        play_sound(r"Build Your AI Robot - Basic\Resources\listen.mp3")
    except: pass
    chunks=[]; last_speech=time.time(); result=""
    try:
        while True:
            data = stream.read(4096,exception_on_overflow=False)
            chunks.append(data)
            if recog.AcceptWaveform(data):
                t = json.loads(recog.Result()).get("text","").strip()
                if t:
                    try: play_sound(r"Build Your AI Robot - Basic\Resources\convert.mp3")
                    except: pass
                    log("listen",f'"{t}"'); result=t; break
                last_speech=time.time()
            else:
                if json.loads(recog.PartialResult()).get("partial",""): last_speech=time.time()
            if time.time()-last_speech > 5.0: break
    finally:
        stream.stop_stream(); stream.close(); mic.terminate()
    emotion = emotion_det.analyse_voice(b"".join(chunks))
    return result, emotion


# ==================== GEMINI AI ====================
def ask_gemini(text, memory, history, lm: LangManager,
               db_context="", visible_objects=None, emotion=None, client=None):
    if not client: return "Connection problem."

    name     = memory.get("student_name","")
    program  = memory.get("program","")
    facts    = "\n".join(f"- {f}" for f in memory.get("facts",[])) or "None."
    hist     = "\n".join(f"{t['role'].capitalize()}: {t['content']}"
                          for t in history[-10:]) or "None."
    lang_name = SUPPORTED_LANGUAGES[lm.lang]["name"]
    em_ctx   = f"\nStudent mood: {emotion} — respond accordingly.\n" if emotion else ""
    obj_ctx  = f"\nCamera sees: {', '.join(visible_objects)}.\n" if visible_objects else ""

    system = f"""You are {ROBOT_NAME}, the friendly AI assistant of {UNI_NAME}.
IMPORTANT: Always respond ONLY in {lang_name}.

University: {UNI_NAME} | {UNI_LOCATION} | {UNI_WEBSITE}
Programs: AI, Business, Hotel Management, Smart Computing, Media & Film (all English)
Scholarships: Up to 100% tuition waiver available

Student: {name or 'Unknown'} | Program: {program or 'Unknown'}
Known facts:
{facts}
{em_ctx}{obj_ctx}
DB context: {db_context}

Recent chat:
{hist}

Rules:
- Respond in {lang_name} always
- Be warm, encouraging, student-friendly
- Keep voice responses 2-3 sentences max
- For admissions always mention: {UNI_EMAIL}
"""
    try:
        lm_s.servos.thinking() if hasattr(lm_s,'servos') else None
    except: pass

    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=f"{system}\n\nStudent ({lang_name}): {text}\n{ROBOT_NAME}:"
        )
        return response.text.strip() if response.text else "I'm not sure. Please check our website."
    except Exception as e:
        log("error",str(e))
        return "Connection problem. Please try again."


# ==================== QUERY HANDLER ====================
class _LmS: pass
lm_s = _LmS()

def handle_query(text, memory, history, wa, servos, lm, vision, client):
    tl = text.lower()
    lm_s.servos = servos

    # Language switch
    sw = lm.check_switch(text)
    if sw:
        lm.lang = sw
        memory["preferred_lang"] = sw
        return SUPPORTED_LANGUAGES[sw]["switch_msg"]

    # Who are you
    if any(p in tl for p in ["your name","who are you","tumhara naam","introduce",
                               "당신은","이름","آپ کون","ایما کون"]):
        servos.nod()
        return ask_gemini(f"Introduce yourself as {ROBOT_NAME} from {UNI_SHORT}.",
                          memory,history,lm,client=client)

    # Timetable
    elif any(p in tl for p in ["timetable","schedule","class today","시간표","ٹائم ٹیبل","کلاس"]):
        rows = get_todays_timetable()
        ctx  = ""
        if rows:
            day = datetime.now().strftime("%A")
            ctx = f"Today ({day}) classes: " + " | ".join(
                f"{s}-{e} {n} in {r} by {t}" for n,c,s,e,r,t in rows)
        wa.send_timetable(rows)
        return ask_gemini(text,memory,history,lm,db_context=ctx,client=client)

    # Assignments
    elif any(p in tl for p in ["assignment","deadline","homework","과제","اسائنمنٹ"]):
        rows = get_upcoming_assignments()
        ctx  = "Upcoming: " + " | ".join(f"{t} ({c}) due {d}" for t,c,d,_,__ in rows) if rows else ""
        wa.send_assignments(rows)
        return ask_gemini(text,memory,history,lm,db_context=ctx,client=client)

    # Programs / scholarships
    elif any(p in tl for p in ["program","course","scholarship","admission","프로그램","اسکالرشپ","داخلہ"]):
        progs  = get_programs()
        schols = get_scholarships()
        ctx    = "Programs: " + " | ".join(f"{n}({m})" for n,l,m,d in progs)
        ctx   += " | Scholarships: " + " | ".join(f"{n}: {c}" for n,c,e,d in schols)
        return ask_gemini(text,memory,history,lm,db_context=ctx,client=client)

    # Teacher
    elif any(p in tl for p in ["teacher","professor","faculty","교수","استاد","سر"]):
        keywords = ["lee","sung","manish","alan","gerald","dana"]
        found = next((k for k in keywords if k in tl), None)
        ctx = ""
        if found:
            info = get_teacher(found)
            if info: ctx = f"Teacher: {info[0]}, {info[1]}, {info[2]}, Office:{info[4]}, Hours:{info[5]}"
        return ask_gemini(text,memory,history,lm,db_context=ctx,client=client)

    # Location
    elif any(p in tl for p in ["where","library","cafeteria","lab","도서관","식당","کہاں","لائبریری"]):
        loc_keys = ["library","cafeteria","lab","dormitory","admin","sports","auditorium"]
        found = next((k for k in loc_keys if k in tl), None)
        ctx = ""
        if found:
            info = get_location(found)
            if info: ctx = f"{info[0]}: {info[3]}, Hours:{info[4]}"
        return ask_gemini(text,memory,history,lm,db_context=ctx,client=client)

    # What do you see
    elif any(p in tl for p in ["what do you see","look around","describe","kya dekh","시야"]):
        vision.start_cam()
        objects = vision.scan_objects(max_frames=15)
        ctx = f"Camera sees: {', '.join(objects)}" if objects else "Nothing detected"
        return ask_gemini(text,memory,history,lm,db_context=ctx,
                          visible_objects=objects,client=client)

    # Announcements
    elif any(p in tl for p in ["announcement","notice","news","공지","اعلان"]):
        rows = get_announcements()
        ctx  = " | ".join(f"{t}: {b}" for t,b,_,__,___ in rows)
        return ask_gemini(text,memory,history,lm,db_context=ctx,client=client)

    # Greeting
    elif any(p in tl for p in ["hello","hi","salam","assalam","안녕","السلام"]):
        servos.hello()
        name = memory.get("student_name","")
        q = f"Greet {'student ' + name if name else 'the student'} warmly."
        return ask_gemini(q,memory,history,lm,client=client)

    # Motivation
    elif any(p in tl for p in ["stressed","tired","help me","pareshaan","긴장","پریشان"]):
        servos.excited()
        return ask_gemini(text,memory,history,lm,
                          db_context="Student needs motivation. Be very encouraging.",
                          client=client)

    # Memory commands
    elif any(p in tl for p in ["what do you remember","what do you know"]):
        if memory.get("facts"):
            ctx = "Known facts: " + " | ".join(memory["facts"][-5:])
        else: ctx = "No facts stored yet."
        return ask_gemini(text,memory,history,lm,db_context=ctx,client=client)

    elif any(p in tl for p in ["forget everything","clear memory"]):
        memory["facts"] = []
        save_memory(memory)
        return "Done — I've cleared my memory."

    # General fallback
    else:
        faq = search_faq(text)
        ctx = f"FAQ: {faq[1]}" if faq else ""
        return ask_gemini(text,memory,history,lm,db_context=ctx,client=client)


# ==================== MAIN ====================
def main():
    print("\n" + "═"*66)
    print(f"  🤖  {ROBOT_NAME} — COMPLETE AI ROBOT SYSTEM")
    print(f"  🎓  {UNI_NAME}")
    print(f"  📍  {UNI_LOCATION}")
    print(f"  🌐  {UNI_WEBSITE}")
    print(f"  🌐  Languages: English | اردو | 한국어")
    print(f"  👁️   Landmarks: MediaPipe 468 points")
    print(f"  💬  Wake words: {', '.join(WAKE_WORDS[:4])}")
    print("═"*66 + "\n")

    log("system","Initializing Emma...")

    memory  = load_memory()
    client  = genai.Client(api_key=GEMINI_API_KEY)
    servos  = ESP32Servos()
    wa      = WhatsApp()
    ed      = EmotionDetector()
    vision  = Vision()
    lm      = LangManager(default=memory.get("preferred_lang","en"))

    log("system","Loading Vosk models...")
    try:
        vosk_full = vosk.Model(VOSK_MODEL_PATH)
        vosk_wake = vosk.Model(VOSK_WAKE_MODEL_PATH)
    except Exception as e:
        log("error",f"Vosk: {e}")
        log("error","Check vosk model paths in CONFIG section!")
        return

    history = []

    # Stream configurations
    mic             = pyaudio.PyAudio()
    wake_stream     = mic.open(format=pyaudio.paInt16,channels=1,rate=16000,
                               input=True,frames_per_buffer=4096)
    wake_recognizer = vosk.KaldiRecognizer(vosk_wake,16000)
    wake_stream.start_stream()

    # Move to initial stop/home orientation
    servos.reset()

    # Initial greeting sequence
    greeting = SUPPORTED_LANGUAGES[lm.lang]["greeting"]
    lm.speak(greeting)
    log("idle",f"{ROBOT_NAME} ready — say her name!")

    if 7 <= datetime.now().hour <= 9:
        rows = get_todays_timetable()
        if rows: wa.send_timetable(rows); log("whatsapp","Morning timetable sent!")

    last_scan = 0

    try:
        while True:
            now = time.time()
            if now - last_scan > 5.0:
                last_scan = now
                vision.start_cam()
                objects = vision.scan_objects(max_frames=5)
                interesting = vision.check_proactive(objects)
                if interesting:
                    lm.speak(f"Oh, I can see a {interesting}!")

            if not listen_wake_word(wake_stream, wake_recognizer):
                continue

            wake_stream.stop_stream()

            current_objects = vision.scan_objects(max_frames=10)
            log("vision",f"Objects: {current_objects}")

            text, emotion = listen_command(vosk_full, ed)
            log("emotion",f"Voice emotion: {emotion}")

            if not text:
                wake_stream.start_stream()
                continue

            lm.detect(text)
            log("lang",f"Language: {SUPPORTED_LANGUAGES[lm.lang]['name']}")

            if emotion in ("happy","excited"): servos.excited()
            elif emotion in ("sad","nervous"):  servos.sad()

            if "my name is" in text.lower():
                name = text.lower().split("my name is")[-1].strip().title().split()[0]
                memory["student_name"] = name
                if f"Student's name is {name}" not in memory["facts"]:
                    memory["facts"].append(f"Student's name is {name}")
                log("memory",f"Saved name: {name}")

            log("uni",f'Query: "{text}"')
            reply = handle_query(text,memory,history,wa,servos,lm,vision,client)

            lm.speak(reply)

            history.append({"role":"user","content":text})
            history.append({"role":"assistant","content":reply})
            if len(history) > 30: history=history[-30:]

            memory["conversation_count"] += 1
            memory["last_seen"]           = datetime.now().isoformat()
            memory["preferred_lang"]      = lm.lang
            save_memory(memory)

            servos.reset()
            log("idle",f"Ready [{SUPPORTED_LANGUAGES[lm.lang]['name']}] — say '{ROBOT_NAME}'!")
            wake_stream.start_stream()

    except KeyboardInterrupt:
        print(f"\n  👋  {ROBOT_NAME} stopped. Goodbye from {UNI_SHORT}!\n")
        memory["last_seen"] = datetime.now().isoformat()
        save_memory(memory)

    finally:
        vision.stop_cam()
        wake_stream.stop_stream()
        wake_stream.close()
        mic.terminate()
        log("system","Emma shutdown complete.")


if __name__ == "__main__":
    main()
