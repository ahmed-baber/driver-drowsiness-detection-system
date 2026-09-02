# Driver Drowsiness Detection System (DDDS)

A real-time computer vision application that monitors a driver's face through a webcam and detects dangerous signs of fatigue before they cause an accident. When drowsiness is detected, the system fires a loud audio alarm and displays a full-screen red warning overlay, giving the driver critical seconds to react safely.

## Features
- Real-time webcam-based face and eye landmark tracking
- Detects prolonged eye closure as a sign of drowsiness
- Triggers an instant audio alert (`alert.wav`) when fatigue is detected
- Logs drowsiness events for later review
- Built on Google's MediaPipe Tasks API for accurate, lightweight facial landmark detection

## Tech Stack
- Python
- OpenCV
- MediaPipe (Tasks API — FaceLandmarker)

## How It Works
1. The webcam feed is captured frame by frame.
2. MediaPipe's FaceLandmarker model (`face_landmarker.task`) detects facial landmarks in real time.
3. Eye Aspect Ratio (EAR) is calculated to determine whether the eyes are closed.
4. If eyes remain closed beyond a set threshold (indicating drowsiness), the system plays an audio alarm and shows a red warning overlay.
5. Each detection event is logged with a timestamp.

## Setup & Installation

```bash
git clone https://github.com/ahmed-baber/driver-drowsiness-detection-system.git
cd driver-drowsiness-detection-system
pip install -r requirements.txt
python detector.py
```

## Project Structure
```
driver-drowsiness-detection-system/
├── detector.py            # Main detection logic
├── alert.wav               # Alarm sound played on drowsiness detection
├── face_landmarker.task    # MediaPipe facial landmark model
├── requirements.txt
└── README.md
```

## Future Improvements
- Yawn detection as an additional fatigue signal
- Mobile/embedded deployment for in-vehicle use
- Configurable sensitivity thresholds

## Author
Built by Ahmed Baber — https://www.linkedin.com/in/ahmed-baber-4a2118361/
