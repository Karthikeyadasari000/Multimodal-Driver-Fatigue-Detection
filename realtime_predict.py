import cv2
import mediapipe as mp
import numpy as np
from scipy.spatial import distance
import pyttsx3

# -------------------------------
# Voice engine setup
# -------------------------------
engine = pyttsx3.init()
engine.setProperty("rate", 165)

def speak(text):
    engine.say(text)
    engine.runAndWait()

last_spoken_status = ""

# -------------------------------
# MediaPipe FaceMesh setup
# -------------------------------
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True)

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
MOUTH = [61, 291, 81, 178]

# -------------------------------
# Utility functions
# -------------------------------
def eye_aspect_ratio(eye):
    A = distance.euclidean(eye[1], eye[5])
    B = distance.euclidean(eye[2], eye[4])
    C = distance.euclidean(eye[0], eye[3])
    return (A + B) / (2.0 * C)

def mouth_aspect_ratio(mouth):
    A = distance.euclidean(mouth[1], mouth[3])
    B = distance.euclidean(mouth[0], mouth[2])
    return A / B

# -------------------------------
# Tracking variables
# -------------------------------
fatigue_frames = 0
risk_score = 0

ear_history = []
mar_history = []
HISTORY_SIZE = 15

# -------------------------------
# Personal calibration
# -------------------------------
calibration_frames = 0
BASELINE_FRAMES = 150  # ~5 seconds
baseline_ear = 0
baseline_mar = 0
calibrated = False

# -------------------------------
# Camera
# -------------------------------
cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    if results.multi_face_landmarks:
        landmarks = results.multi_face_landmarks[0].landmark
        h, w, _ = frame.shape

        left_eye = [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in LEFT_EYE]
        right_eye = [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in RIGHT_EYE]
        mouth = [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in MOUTH]

        ear = (eye_aspect_ratio(left_eye) + eye_aspect_ratio(right_eye)) / 2
        mar = mouth_aspect_ratio(mouth)

        ear_history.append(ear)
        mar_history.append(mar)
        if len(ear_history) > HISTORY_SIZE:
            ear_history.pop(0)
            mar_history.pop(0)

        avg_ear = sum(ear_history) / len(ear_history)
        avg_mar = sum(mar_history) / len(mar_history)

        # -------------------------------
        # CALIBRATION PHASE
        # -------------------------------
        if not calibrated:
            calibration_frames += 1
            baseline_ear += avg_ear
            baseline_mar += avg_mar

            cv2.putText(frame, "Calibrating... Please look forward",
                        (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (255, 255, 0), 2)

            if calibration_frames >= BASELINE_FRAMES:
                baseline_ear /= calibration_frames
                baseline_mar /= calibration_frames
                calibrated = True

            cv2.imshow("Driver Safety & Fatigue Monitoring System", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            continue

        # -------------------------------
        # RELATIVE FATIGUE DECISION
        # -------------------------------
        ear_drop = (baseline_ear - avg_ear) / baseline_ear
        mar_rise = (avg_mar - baseline_mar) / baseline_mar

        if ear_drop < 0.15 and mar_rise < 0.20:
            status = "ALERT"
            action = "Safe to Drive"
            precaution = "Maintain speed and stay focused"
            insight = "Normal eye behavior"
            color = (0, 255, 0)
            fatigue_frames = 0
            risk_score = max(risk_score - 1, 0)

        elif ear_drop > 0.40 or mar_rise > 0.60:
            fatigue_frames += 1
            risk_score += 3
            status = "MICROSLEEP"
            action = "STOP VEHICLE"
            precaution = "Immediate rest required"
            insight = "Severe eye closure detected"
            color = (0, 0, 255)

        elif ear_drop > 0.25:
            fatigue_frames += 1
            risk_score += 2
            status = "FATIGUE"
            action = "Take Short Break"
            precaution = "Stop for 5–10 minutes"
            insight = "Eye closure increased"
            color = (0, 165, 255)

        else:
            fatigue_frames += 1
            risk_score += 1
            status = "SLIGHT FATIGUE"
            action = "Reduce Speed"
            precaution = "Increase following distance"
            insight = "Mild fatigue pattern"
            color = (0, 255, 255)

        # Escalation
        if fatigue_frames > 150:
            status = "DANGER"
            action = "STOP DRIVING"
            precaution = "Do not continue driving"
            insight = "Prolonged unsafe fatigue"
            color = (0, 0, 255)

        # -------------------------------
        # VOICE ALERT (ON CHANGE)
        # -------------------------------
        if status != last_spoken_status:
            if status == "FATIGUE":
                speak("Fatigue detected. Please take a short break.")
            elif status == "MICROSLEEP":
                speak("Microsleep detected. Stop driving immediately.")
            elif status == "DANGER":
                speak("Danger. Stop the vehicle now.")
            last_spoken_status = status

        # -------------------------------
        # DISPLAY
        # -------------------------------
        fatigue_time = fatigue_frames // 30
        fatigue_bar = min(risk_score * 2, 200)

        cv2.putText(frame, "Status: " + status, (30, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

        cv2.putText(frame, "Action: " + action, (30, 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        cv2.putText(frame, "Precaution: " + precaution, (30, 110),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        cv2.putText(frame, "Insight: " + insight, (30, 145),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)

        cv2.putText(frame, "Risk Score: " + str(risk_score), (30, 175),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.putText(frame, "Fatigue Duration: " + str(fatigue_time) + "s",
                    (30, 205), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 2)

        cv2.rectangle(frame, (30, 230), (30 + fatigue_bar, 250), color, -1)
        cv2.rectangle(frame, (30, 230), (230, 250), (255, 255, 255), 2)
        cv2.putText(frame, "Fatigue Level", (30, 225),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        cv2.putText(frame, f"EAR drop: {ear_drop:.2f}", (350, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)
        cv2.putText(frame, f"MAR rise: {mar_rise:.2f}", (350, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)

    cv2.imshow("Driver Safety & Fatigue Monitoring System", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

