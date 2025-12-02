#!/usr/bin/env python3
"""
Integrated Line Follower with Object Detection and Obstacle Avoidance
Combines line following, ultrasonic sensor, and YOLO object detection
"""

import os
os.environ["QT_QPA_PLATFORM"] = "offscreen"

import cv2
import numpy as np
import time
import threading
import RPi.GPIO as GPIO
from enum import Enum
from auppbot import AUPPBot
from flask import Flask, Response, render_template_string
from ultralytics import YOLO
from pyzbar import pyzbar

# ============================================================
# CONFIGURATION
# ============================================================

# ---------------- Camera / ROI ----------------
CAM_INDEX = 0
W, H = 640, 480
ROTATE_90_CW = True
BAND_HEIGHT_FRAC = 0.10

# ROI width percentages
LEFT_PCT = 0.25
MID_PCT = 0.50
RIGHT_PCT = 0.25

# ---------------- Mask params ----------------
lower_black = np.array([0, 0, 0], dtype=np.uint8)
upper_black = np.array([180, 255, 70], dtype=np.uint8)
GAUSS_KSIZE = (3, 3)
OPEN_KSIZE = (3, 3)
MIN_BLOB_AREA = 800

# Area thresholds
AREA_MIN_L = 1200
AREA_MIN_M = 1500
AREA_MIN_R = 1200

# Steering margin
SIDE_MARGIN = 0.35

# ---------------- Drive params ----------------
PORT = "/dev/ttyUSB0"
BAUD = 115200
BASE = 13           # forward cruise speed
DELTA = 9          # steering differential

# Motor polarity
LEFT_SIGN = +1
RIGHT_SIGN = +1

# ---------------- Ultrasonic Sensor ----------------
TRIG_PIN = 24
ECHO_PIN = 23
OBSTACLE_DISTANCE_CM = 15.0  # Stop distance
SENSOR_CHECK_INTERVAL = 0.1  # Check every 100ms

# ---------------- Object Detection (YOLO) ----------------
MODEL_PATH = "best.onnx"  # Your YOLO model
YOLO_IMG_SIZE = 320
YOLO_CONF = 0.5
RED_CLASS = "redbox"    # Class name for red objects
GREEN_CLASS = "greenbox"  # Class name for green objects

# ---------------- Obstacle Avoidance (Fixed Distance) ----------------
# Phase 1: Arc parameters (Steps 1-4) - tune these based on testing
ARC_SPEED = 20           # Speed during arc maneuver
ARC_TURN_TIME = 1.0      # Time to turn 90 degrees
ARC_FORWARD_TIME = 0.8   # Time to move forward during arc (seconds)

# Phase 2: Return to line parameters (Steps 5-6) - softer movements
RETURN_SPEED = 20        # Softer speed for returning to line (75% of ARC_SPEED)
RETURN_TURN_TIME = 0.8   # Time to turn 90 degrees when returning
RETURN_FORWARD_TIME = 0.7 # Time to move forward when searching for line

LINE_SEARCH_TIME = 2.0   # Max time to search for line after arc (seconds)

# ---------------- QR Code Detection ----------------
QR_SCAN_TIME = 7.0  # Maximum time to scan QR code (seconds)
QR_CONFIDENCE_THRESHOLD = 2  # Minimum detections for valid QR code

# ---------------- Recovery params ----------------
SEARCH_SPIN_SLOW = 10
SEARCH_SPIN_FAST = 18
REVERSE_SPEED = 12
FORWARD_CRAWL = 6

MEMORY_DURATION = 0.5
SCAN_DURATION = 2.0
BACKTRACK_DURATION = 1.0
AGGRESSIVE_SCAN = 3.0

# ---------------- Display ----------------
MOTOR_SELF_TEST = False
SELF_TEST_PWM = 12
SELF_TEST_SEC = 0.8
ENABLE_WEB_STREAM = True
WEB_PORT = 5000
SHOW_DEBUG = True

# ============================================================
# STATE MACHINE
# ============================================================

class RobotState(Enum):
    """Robot operational states"""
    LINE_FOLLOWING = 1      # Normal line following
    OBSTACLE_DETECTED = 2   # Stopped, analyzing object
    AVOIDING_OBSTACLE = 3   # Executing arc maneuver
    RETURNING_TO_LINE = 4   # Searching for line after arc
    RECOVERY = 5            # Line lost recovery mode
    QR_SCANNING = 6

# ============================================================
# GLOBAL VARIABLES
# ============================================================

current_state = RobotState.LINE_FOLLOWING
state_lock = threading.Lock()
latest_distance = 999.0
distance_lock = threading.Lock()
obstacle_detected = False
detected_color = None

# Web streaming globals
latest_frame = None
latest_mask = None
frame_lock = threading.Lock()

# YOLO model (loaded once)
yolo_model = None

# ============================================================
# ULTRASONIC SENSOR
# ============================================================

def setup_ultrasonic():
    """Initialize ultrasonic sensor GPIO"""
    GPIO.setmode(GPIO.BCM)
    GPIO.setup(TRIG_PIN, GPIO.OUT)
    GPIO.setup(ECHO_PIN, GPIO.IN)
    GPIO.output(TRIG_PIN, False)
    time.sleep(0.1)  # Let sensor settle
    print("✅ Ultrasonic sensor initialized")

def get_distance():
    """Measure distance using ultrasonic sensor (in cm)"""
    try:
        # Send trigger pulse
        GPIO.output(TRIG_PIN, True)
        time.sleep(0.00001)  # 10 microseconds
        GPIO.output(TRIG_PIN, False)
        
        # Wait for echo
        timeout_start = time.time()
        while GPIO.input(ECHO_PIN) == 0:
            pulse_start = time.time()
            if pulse_start - timeout_start > 0.1:  # 100ms timeout
                return 999.0
        
        timeout_start = time.time()
        while GPIO.input(ECHO_PIN) == 1:
            pulse_end = time.time()
            if pulse_end - timeout_start > 0.1:
                return 999.0
        
        # Calculate distance
        pulse_duration = pulse_end - pulse_start
        distance = pulse_duration * 17150  # Speed of sound / 2
        distance = round(distance, 2)
        
        # Sanity check
        if distance < 2 or distance > 400:
            return 999.0
            
        return distance
    except Exception as e:
        print(f"⚠️ Ultrasonic error: {e}")
        return 999.0

def ultrasonic_monitor_thread():
    """Background thread to continuously monitor distance"""
    global latest_distance, obstacle_detected
    
    print("🔊 Ultrasonic monitor thread started")
    
    while True:
        try:
            dist = get_distance()
            
            with distance_lock:
                latest_distance = dist
                
                # Only trigger obstacle detection if in LINE_FOLLOWING state
                with state_lock:
                    if current_state == RobotState.LINE_FOLLOWING:
                        if dist < OBSTACLE_DISTANCE_CM and not obstacle_detected:
                            obstacle_detected = True
                            print(f"🚧 OBSTACLE DETECTED at {dist:.1f} cm!")
            
            time.sleep(SENSOR_CHECK_INTERVAL)
            
        except Exception as e:
            print(f"⚠️ Ultrasonic thread error: {e}")
            time.sleep(0.5)

# ============================================================
# OBJECT DETECTION (YOLO)
# ============================================================

def load_yolo_model():
    """Load YOLO model once at startup"""
    global yolo_model
    try:
        print(f"📦 Loading YOLO model from {MODEL_PATH}...")
        yolo_model = YOLO(MODEL_PATH)
        print("✅ YOLO model loaded successfully")
    except Exception as e:
        print(f"❌ Failed to load YOLO model: {e}")
        yolo_model = None

def detect_qr_code(frame):
    """
    Detect and decode QR codes in the frame
    Returns: (data, bbox) or (None, None) if no QR code found
    """
    try:
        # Convert to grayscale for better QR detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect QR codes
        qr_codes = pyzbar.decode(gray)
        
        if qr_codes:
            # Get the first QR code
            qr = qr_codes[0]
            data = qr.data.decode('utf-8')
            bbox = qr.rect  # (x, y, w, h)
            
            print(f"📱 QR Code detected: {data}")
            return data, bbox
        
        return None, None
        
    except Exception as e:
        print(f"❌ QR detection error: {e}")
        return None, None

def detect_object_color(frame):
    """
    Detect object color using YOLO
    Returns: 'red', 'green', or None
    """
    if yolo_model is None:
        print("⚠️ YOLO model not loaded!")
        return None
    
    try:
        # Run detection
        results = yolo_model.predict(
            frame, 
            imgsz=YOLO_IMG_SIZE, 
            conf=YOLO_CONF, 
            verbose=False
        )
        
        # Check detections
        if len(results) > 0 and len(results[0].boxes) > 0:
            # Get the detection with highest confidence
            boxes = results[0].boxes
            confidences = boxes.conf.cpu().numpy()
            class_ids = boxes.cls.cpu().numpy()
            names = results[0].names
            
            # Find highest confidence detection
            max_conf_idx = np.argmax(confidences)
            detected_class = names[int(class_ids[max_conf_idx])]
            confidence = confidences[max_conf_idx]
            
            print(f"🎯 Detected: {detected_class} ({confidence:.2f})")
            
            # Return color based on class name
            if RED_CLASS.lower() in detected_class.lower():
                return 'red'
            elif GREEN_CLASS.lower() in detected_class.lower():
                return 'green'
        
        print("⚠️ No valid object detected")
        return None
        
    except Exception as e:
        print(f"❌ Object detection error: {e}")
        return None

# ============================================================
# MOTOR CONTROL
# ============================================================

def clamp99(x):
    """Clamp value to -99 to 99 range"""
    return int(max(-99, min(99, x)))

def set_tank(bot, left_speed, right_speed):
    """Set left and right motor speeds with polarity correction"""
    l = clamp99(left_speed * LEFT_SIGN)
    r = clamp99(right_speed * RIGHT_SIGN)
    bot.motor1.speed(l)  # Left front
    bot.motor2.speed(l)  # Left rear
    bot.motor3.speed(r)  # Right front
    bot.motor4.speed(r)  # Right rear

def stop_robot(bot):
    """Stop all motors"""
    set_tank(bot, 0, 0)
    time.sleep(0.05)

def ramp_speed(bot, target_left, target_right, steps=8, delay=0.02):
    """
    Gradually ramp up to target speed for smooth acceleration
    steps: number of increments (more = smoother but slower)
    delay: time between steps in seconds
    """
    for i in range(1, steps + 1):
        current_left = int(target_left * i / steps)
        current_right = int(target_right * i / steps)
        set_tank(bot, current_left, current_right)
        time.sleep(delay)

def ramp_down(bot, current_left, current_right, steps=6, delay=0.02):
    """
    Gradually slow down to stop for smooth deceleration
    """
    for i in range(steps, 0, -1):
        left = int(current_left * i / steps)
        right = int(current_right * i / steps)
        set_tank(bot, left, right)
        time.sleep(delay)
    set_tank(bot, 0, 0)

def execute_arc_maneuver(bot, direction):
    """
    Execute full rectangular arc maneuver around obstacle in two phases
    direction: 'left' or 'right'
    Phase 1 (Steps 1-4): Navigate around obstacle
    Phase 2 (Steps 5-6): Return to line with softer movements
    """
    print(f"🔄 Starting {direction} rectangular arc maneuver...")
    
    if direction == 'right':
        # RED object: Go around RIGHT side
        
        # ========== PHASE 1: OBSTACLE AVOIDANCE (Steps 1-4) ==========
        print("\n📍 PHASE 1: Obstacle Avoidance")
        
        # Step 1: Turn 90° RIGHT (away from line)
        RIGHT_TURN_SPEED = 20           # ← ADD THIS for right turns only
        RIGHT_TURN_TIME = 0.8           # ← ADD THIS for right turns only
        print("  → Step 1: Turning right 90°...")
        set_tank(bot, RIGHT_TURN_SPEED, -RIGHT_TURN_SPEED)
        time.sleep(RIGHT_TURN_TIME)
        stop_robot(bot)
        time.sleep(0.2)
        
        # Step 2: Move forward (going past obstacle)
        print("  → Step 2: Moving forward (past obstacle)...")
        set_tank(bot, ARC_SPEED, ARC_SPEED)
        time.sleep(ARC_FORWARD_TIME)
        stop_robot(bot)
        time.sleep(0.2)
        
        # Step 3: Turn 90° LEFT (toward line direction)
        LEFT_TURN_SPEED = 20
        LEFT_TURN_TIME = 1

        print("  → Step 3: Turning left 90° (toward line)...")
        set_tank(bot, -LEFT_TURN_SPEED, LEFT_TURN_SPEED)
        time.sleep(LEFT_TURN_TIME)
        stop_robot(bot)
        time.sleep(0.2)
        
        # Step 4: Move forward (parallel to original path)
        print("  → Step 4: Moving forward (parallel to path)...")
        set_tank(bot, ARC_SPEED, ARC_SPEED)
        time.sleep(ARC_FORWARD_TIME)
        stop_robot(bot)
        time.sleep(0.2)
        
        # ========== PHASE 2: RETURN TO LINE (Steps 5-6) ==========
        print("\n📍 PHASE 2: Return to Line (Softer)")
        
        # Step 5: Turn 90° LEFT (back to original orientation)
        RETURN_TURN_LEFT_SPEED = 20
        RETURN_TURN_LEFT_TIME = 0.8
        
        print("  → Step 5: Turning left 90° (original direction)...")
        set_tank(bot, -RETURN_TURN_LEFT_SPEED, RETURN_TURN_LEFT_SPEED)
        time.sleep(RETURN_TURN_LEFT_TIME)
        stop_robot(bot)
        time.sleep(0.2)
        
        # Step 6: Move forward while searching for line
        print("  → Step 6: Moving forward (searching for line)...")
        set_tank(bot, RETURN_SPEED, RETURN_SPEED)
        time.sleep(RETURN_FORWARD_TIME)  # Move forward for half the normal time
        stop_robot(bot)
        
    else:  # left
        # GREEN object: Go around LEFT side
        
        # ========== PHASE 1: OBSTACLE AVOIDANCE (Steps 1-4) ==========
        print("\n📍 PHASE 1: Obstacle Avoidance")
        
        # Step 1: Turn 90° LEFT (away from line)
        print("  → Step 1: Turning left 90°...")
        left_turn_speed = 22
        left_turn_time = 0.8
        set_tank(bot, -left_turn_speed, left_turn_speed)
        time.sleep(left_turn_time)
        stop_robot(bot)
        time.sleep(0.2)
        
        # Step 2: Move forward (going past obstacle)
        print("  → Step 2: Moving forward (past obstacle)...")
        set_tank(bot, ARC_SPEED, ARC_SPEED)
        time.sleep(ARC_FORWARD_TIME)
        stop_robot(bot)
        time.sleep(0.2)
        
        # Step 3: Turn 90° RIGHT (toward line direction)
        print("  → Step 3: Turning right 90° (toward line)...")
        RIGHT_TURN_SPEED = 20
        RIGHT_TURN_TIME = 1
        set_tank(bot, RIGHT_TURN_SPEED, -RIGHT_TURN_SPEED)
        time.sleep(RIGHT_TURN_TIME)
        stop_robot(bot)
        time.sleep(0.2)
        
        # Step 4: Move forward (parallel to original path)
        print("  → Step 4: Moving forward (parallel to path)...")
        set_tank(bot, ARC_SPEED, ARC_SPEED)
        time.sleep(ARC_FORWARD_TIME)
        stop_robot(bot)
        time.sleep(0.2)
        
        # ========== PHASE 2: RETURN TO LINE (Steps 5-6) ==========
        print("\n📍 PHASE 2: Return to Line (Softer)")
        
        # Step 5: Turn 90° RIGHT (back to original orientation)
        print("  → Step 5: Turning right 90° (original direction)...")
        RETURN_TURN_RIGHT_SPEED = 20
        RETURN_TURN_RIGHT_TIME = 0.8
        set_tank(bot, RETURN_TURN_RIGHT_SPEED, -RETURN_TURN_RIGHT_SPEED)
        time.sleep(RETURN_TURN_RIGHT_TIME)
        stop_robot(bot)
        time.sleep(0.2)
        
        # Step 6: Move forward while searching for line
        print("  → Step 6: Moving forward (searching for line)...")
        set_tank(bot, RETURN_SPEED, RETURN_SPEED)
        time.sleep(RETURN_FORWARD_TIME)  # Move forward for half the normal time
        stop_robot(bot)
    
    print("✅ Rectangular arc complete - searching for line...")

def execute_u_turn(bot, direction):
    """
    Execute U-turn maneuver
    direction: 'left' or 'right'
    """
    print(f"🔄 Executing U-turn {direction}")
    
    REVERSE_RIGHT_LEFT_SPEED = 22
    if direction == 'left':
        # Turn 180 degrees left
        set_tank(bot, -REVERSE_RIGHT_LEFT_SPEED, REVERSE_RIGHT_LEFT_SPEED)
        time.sleep(ARC_TURN_TIME * 2)  # Double the time for 180 turn
    else:  # right
        # Turn 180 degrees right
        set_tank(bot, REVERSE_RIGHT_LEFT_SPEED, -REVERSE_RIGHT_LEFT_SPEED)
        time.sleep(ARC_TURN_TIME * 2)
    
    stop_robot(bot)
    print("✅ U-turn complete")

def execute_qr_scanning_sequence(bot, cap):
    """
    Handle QR code scanning and command execution
    Returns: True if QR command was executed, False otherwise
    """
    global current_state
    
    print("\n" + "="*50)
    print("📱 QR CODE SCANNING MODE")
    print("="*50)
    
    stop_robot(bot)
    time.sleep(0.5)
    
    scan_start_time = time.time()
    qr_detections = []
    
    while time.time() - scan_start_time < QR_SCAN_TIME:
        # Capture frame for QR detection
        ok, qr_frame = cap.read()
        if not ok:
            continue
            
        if ROTATE_90_CW:
            qr_frame = cv2.rotate(qr_frame, cv2.ROTATE_180)
        
        # Detect QR code
        qr_data, qr_bbox = detect_qr_code(qr_frame)
        
        if qr_data:
            qr_detections.append(qr_data)
            print(f"📱 QR detected: {qr_data}")
            
            # Draw bounding box on frame for visualization
            if qr_bbox:
                x, y, w, h = qr_bbox
                cv2.rectangle(qr_frame, (x, y), (x+w, y+h), (0, 255, 0), 3)
                cv2.putText(qr_frame, f"QR: {qr_data}", (x, y-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Update web stream
            with frame_lock:
                latest_frame = qr_frame
        
        # Check if we have enough consistent detections
        if len(qr_detections) >= QR_CONFIDENCE_THRESHOLD:
            # Take the most common detection
            from collections import Counter
            most_common = Counter(qr_detections).most_common(1)[0][0]
            print(f"✅ QR Command confirmed: {most_common}")
            
            # Execute command
            if most_common == "https://q.me-qr.com/Ot2R1yXg":
                execute_u_turn(bot, 'left')
                return True
            elif most_common == "https://q.me-qr.com/V1uzCDL3":
                execute_u_turn(bot, 'right')
                return True
            else:
                print(f"⚠️ Unknown QR command: {most_common}")
                return False
        
        time.sleep(0.1)  # Small delay between scans
    
    print("⏰ QR scan timeout - no valid command detected")
    return False

# ============================================================
# LINE FOLLOWING (FROM ORIGINAL CODE)
# ============================================================

def centered_band_y(h, frac):
    """Calculate centered horizontal band"""
    band_h = int(h * frac)
    y0 = (h - band_h) // 2
    y1 = y0 + band_h
    return y0, y1

def biggest_blob(mask):
    """Find largest contour in mask"""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0.0, None, None
    
    areas = [cv2.contourArea(c) for c in contours]
    idx = np.argmax(areas)
    area = areas[idx]
    
    if area < MIN_BLOB_AREA:
        return 0.0, None, None
    
    M = cv2.moments(contours[idx])
    if M["m00"] == 0:
        return area, None, None
    
    cx = int(M["m10"] / M["m00"])
    cy = int(M["m01"] / M["m00"])
    return area, cx, cy

class LineRecovery:
    """Handles line recovery with multiple strategies"""
    
    def __init__(self):
        self.last_seen_direction = 'M'
        self.last_seen_time = time.time()
        self.recovery_start_time = None
        self.recovery_stage = 0
        self.scan_direction = 1
        self.last_areas = {'L': 0, 'M': 0, 'R': 0}
    
    def update_detection(self, has_l, has_m, has_r, area_l, area_m, area_r):
        """Update last known line position"""
        current_time = time.time()
        self.last_areas = {'L': area_l, 'M': area_m, 'R': area_r}
        
        if has_m or has_l or has_r:
            self.last_seen_time = current_time
            self.recovery_stage = 0
            self.recovery_start_time = None
            
            if has_m:
                self.last_seen_direction = 'M'
            elif has_l and has_r:
                self.last_seen_direction = 'L' if area_l > area_r else 'R'
            elif has_l:
                self.last_seen_direction = 'L'
            elif has_r:
                self.last_seen_direction = 'R'
    
    def get_recovery_action(self, bot):
        """Returns recovery motor commands"""
        current_time = time.time()
        
        if self.recovery_start_time is None:
            self.recovery_start_time = current_time
            self.recovery_stage = 1
            print(f"🔍 Recovery: Last seen {self.last_seen_direction}")
        
        time_in_recovery = current_time - self.recovery_start_time
        
        # Stage 1: Continue last direction
        if self.recovery_stage == 1 and time_in_recovery < MEMORY_DURATION:
            if self.last_seen_direction == 'L':
                return ('memory_left', BASE - DELTA, BASE + DELTA)
            elif self.last_seen_direction == 'R':
                return ('memory_right', BASE + DELTA, BASE - DELTA)
            else:
                return ('memory_forward', BASE, BASE)
        
        # Stage 2: Scanning
        elif self.recovery_stage <= 2 and time_in_recovery < MEMORY_DURATION + SCAN_DURATION:
            if self.recovery_stage == 1:
                self.recovery_stage = 2
                self.scan_direction = 1 if self.last_seen_direction != 'R' else -1
                print(f"🔄 Scanning {'left' if self.scan_direction < 0 else 'right'}")
            
            if self.scan_direction > 0:
                return ('scan_right', SEARCH_SPIN_SLOW, -SEARCH_SPIN_SLOW)
            else:
                return ('scan_left', -SEARCH_SPIN_SLOW, SEARCH_SPIN_SLOW)
        
        # Stage 3: Reverse
        elif self.recovery_stage <= 3 and time_in_recovery < MEMORY_DURATION + SCAN_DURATION + BACKTRACK_DURATION:
            if self.recovery_stage == 2:
                self.recovery_stage = 3
                print("⏪ Backing up")
            return ('reverse', -REVERSE_SPEED, -REVERSE_SPEED)
        
        # Stage 4: Aggressive scan
        else:
            if self.recovery_stage == 3:
                self.recovery_stage = 4
                self.scan_direction *= -1
                print(f"⚡ Aggressive scan {'left' if self.scan_direction < 0 else 'right'}")
            
            if self.scan_direction > 0:
                return ('aggressive_right', SEARCH_SPIN_FAST, -SEARCH_SPIN_FAST)
            else:
                return ('aggressive_left', -SEARCH_SPIN_FAST, SEARCH_SPIN_FAST)
    
    def get_status_string(self):
        """Get recovery status for display"""
        if self.recovery_start_time is None:
            return f"Following line (last: {self.last_seen_direction})"
        
        stage_names = {
            1: "Memory",
            2: "Scanning",
            3: "Reversing",
            4: "Aggressive"
        }
        return f"Recovery: {stage_names.get(self.recovery_stage, 'Unknown')}"

def motor_self_test(bot):
    """Test each motor individually"""
    print("\n" + "="*50)
    print("🔧 MOTOR SELF-TEST")
    print("="*50)
    
    tests = [
        ("Motor 1 (Front-Left)", bot.motor1),
        ("Motor 2 (Front-Right)", bot.motor2),
        ("Motor 3 (Rear-Left)", bot.motor3),
        ("Motor 4 (Rear-Right)", bot.motor4),
    ]
    
    for name, motor in tests:
        print(f"\n{name} FORWARD...")
        motor.forward(SELF_TEST_PWM)
        time.sleep(SELF_TEST_SEC)
        motor.stop()
        time.sleep(0.3)
        
        print(f"{name} BACKWARD...")
        motor.backward(SELF_TEST_PWM)
        time.sleep(SELF_TEST_SEC)
        motor.stop()
        time.sleep(0.5)
    
    print("\n✅ Self-test complete")
    print("="*50 + "\n")

# ============================================================
# WEB STREAMING
# ============================================================

app = Flask(__name__)

HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>Line Follower + Object Detection</title>
    <style>
        body {
            margin: 0;
            padding: 20px;
            background: #1a1a1a;
            color: #fff;
            font-family: Arial, sans-serif;
        }
        .container {
            max-width: 1400px;
            margin: 0 auto;
        }
        h1 {
            text-align: center;
            color: #00ff00;
        }
        .status {
            background: #2a2a2a;
            padding: 15px;
            border-radius: 10px;
            margin-bottom: 20px;
            text-align: center;
            font-size: 18px;
        }
        .streams {
            display: flex;
            gap: 20px;
            justify-content: center;
            flex-wrap: wrap;
        }
        .stream-box {
            background: #2a2a2a;
            padding: 15px;
            border-radius: 10px;
            box-shadow: 0 4px 6px rgba(0,0,0,0.3);
        }
        .stream-box h2 {
            margin-top: 0;
            color: #00ccff;
            font-size: 18px;
        }
        img {
            display: block;
            border: 2px solid #444;
            border-radius: 5px;
        }
        .info {
            text-align: center;
            margin-top: 20px;
            color: #888;
        }
    </style>
    <script>
        function updateStatus() {
            fetch('/status')
                .then(r => r.json())
                .then(data => {
                    document.getElementById('state').textContent = data.state;
                    document.getElementById('distance').textContent = data.distance + ' cm';
                })
                .catch(e => console.error(e));
        }
        setInterval(updateStatus, 500);
        updateStatus();
    </script>
</head>
<body>
    <div class="container">
        <h1>🤖 Line Follower + Object Detection</h1>
        <div class="status">
            State: <span id="state" style="color: #00ff00;">-</span> | 
            Distance: <span id="distance" style="color: #ffaa00;">-</span>
        </div>
        <div class="streams">
            <div class="stream-box">
                <h2>📹 Main Camera View</h2>
                <img src="{{ url_for('video_feed') }}" width="640" height="480">
            </div>
            <div class="stream-box">
                <h2>🎭 Binary Mask View</h2>
                <img src="{{ url_for('mask_feed') }}" width="640" height="480">
            </div>
        </div>
        <div class="info">
            <p>Access from any device: http://YOUR_PI_IP:5000</p>
            <p>Press Ctrl+C in terminal to stop</p>
        </div>
    </div>
</body>
</html>
"""

@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route("/status")
def status():
    """Return current robot status as JSON"""
    with state_lock:
        state = current_state.name
    with distance_lock:
        dist = latest_distance
    return {
        "state": state,
        "distance": f"{dist:.1f}" if dist < 999 else "---"
    }

def gen_mjpeg(get_frame_func):
    """Generate MJPEG stream"""
    while True:
        frame = get_frame_func()
        if frame is None:
            time.sleep(0.02)
            continue
        
        ret, jpeg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ret:
            continue
        
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + jpeg.tobytes() + b'\r\n')

@app.route("/video_feed")
def video_feed():
    def get_frame():
        with frame_lock:
            return latest_frame.copy() if latest_frame is not None else None
    return Response(gen_mjpeg(get_frame),
                   mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route("/mask_feed")
def mask_feed():
    def get_frame():
        with frame_lock:
            return latest_mask.copy() if latest_mask is not None else None
    return Response(gen_mjpeg(get_frame),
                   mimetype='multipart/x-mixed-replace; boundary=frame')

def run_flask():
    """Run Flask server"""
    app.run(host='0.0.0.0', port=WEB_PORT, threaded=True, debug=False)

def get_ip_address():
    """Get local IP address"""
    import socket
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except:
        return "localhost"

# ============================================================
# MAIN CONTROL LOOP
# ============================================================

def main():
    global latest_frame, latest_mask, current_state, obstacle_detected, detected_color
    
    print("\n" + "="*60)
    print("🤖 INTEGRATED LINE FOLLOWER WITH OBJECT DETECTION")
    print("="*60 + "\n")
    
    # Initialize components
    setup_ultrasonic()
    load_yolo_model()
    
    # Start ultrasonic monitoring thread
    ultrasonic_thread = threading.Thread(target=ultrasonic_monitor_thread, daemon=True)
    ultrasonic_thread.start()
    
    # Start web server
    if ENABLE_WEB_STREAM:
        flask_thread = threading.Thread(target=run_flask, daemon=True)
        flask_thread.start()
        ip = get_ip_address()
        print(f"🌐 Web Stream: http://{ip}:{WEB_PORT}\n")
        time.sleep(2)
    
    # Initialize robot
    bot = AUPPBot(PORT, BAUD, auto_safe=True)
    if MOTOR_SELF_TEST:
        motor_self_test(bot)
    
    # Initialize camera
    cap = cv2.VideoCapture(CAM_INDEX)
    if not cap.isOpened():
        print("❌ Cannot open camera")
        return
    
    # Set servo angle (camera tilt)
    try:
        bot.servo1.angle(40)
    except:
        pass
    
    # Prepare image processing
    kernel_open = np.ones(OPEN_KSIZE, np.uint8)
    recovery = LineRecovery()
    
    # Performance tracking
    last_print = 0.0
    fps_time = time.time()
    fps_counter = 0
    current_fps = 0
    
    print("✅ Line follower started! Press Ctrl+C to stop.\n")
    
    try:
        while True:
            # Read frame
            ok, frame = cap.read()
            if not ok:
                print("❌ Failed to grab frame")
                break
            
            if ROTATE_90_CW:
                frame = cv2.rotate(frame, cv2.ROTATE_180)
            frame = cv2.resize(frame, (W, H))
            h, w = frame.shape[:2]
            
            # ==================================================
            # STATE MACHINE
            # ==================================================
            
            with state_lock:
                state = current_state
            
            # --------------------------------------------------
            # STATE: OBSTACLE_DETECTED
            # --------------------------------------------------
            if obstacle_detected and state == RobotState.LINE_FOLLOWING:
                print("\n" + "="*60)
                print("🛑 OBSTACLE DETECTED - STOPPING ROBOT")
                print("="*60)
                
                stop_robot(bot)
                
                with state_lock:
                    current_state = RobotState.OBSTACLE_DETECTED
                
                time.sleep(0.5)  # Let robot stabilize
                
                # Capture frame for object detection
                ok, detection_frame = cap.read()
                if ok and detection_frame is not None:
                    if ROTATE_90_CW:
                        detection_frame = cv2.rotate(detection_frame, cv2.ROTATE_180)
                    
                    # Detect object color
                    detected_color = detect_object_color(detection_frame)
                    
                    if detected_color:
                        print(f"✅ Identified: {detected_color.upper()} object")
                        
                        # Determine turn direction
                        if detected_color == 'red':
                            turn_direction = 'right'
                            print("📍 Action: Turn RIGHT")
                        else:  # green
                            turn_direction = 'left'
                            print("📍 Action: Turn LEFT")
                        
                        # Execute arc maneuver
                        with state_lock:
                            current_state = RobotState.AVOIDING_OBSTACLE
                        
                        execute_arc_maneuver(bot, turn_direction)
                        
                        # Transition to line search
                        with state_lock:
                            current_state = RobotState.RETURNING_TO_LINE
                        
                        print("🔍 Searching for line...")
                        
                    else:
                        print("🔄 Object not red/green - initiating QR code scan")
                        
                        # Transition to QR scanning state
                        with state_lock:
                            current_state = RobotState.QR_SCANNING
                        
                        # Execute QR scanning sequence
                        qr_executed = execute_qr_scanning_sequence(bot, cap)
                        
                        if qr_executed:
                            print("✅ QR command executed - returning to line following")
                        else:
                            print("⚠️ QR scan failed - resuming line following")
                        
                        # Always return to line following after QR attempt
                        with state_lock:
                            current_state = RobotState.LINE_FOLLOWING                
                # Reset obstacle flag
                obstacle_detected = False
                print("="*60 + "\n")
                continue
            
            # --------------------------------------------------
            # STATE: RETURNING_TO_LINE  
            # --------------------------------------------------
            if state == RobotState.RETURNING_TO_LINE:
                # Process frame to find line
                y0, y1 = centered_band_y(h, BAND_HEIGHT_FRAC)
                band = frame[y0:y1, 0:w]
                
                lx0, lx1 = 0, int(LEFT_PCT * w)
                mx0, mx1 = lx1, lx1 + int(MID_PCT * w)
                rx0, rx1 = mx1, w
                
                hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
                mask = cv2.inRange(hsv, lower_black, upper_black)
                mask = cv2.GaussianBlur(mask, GAUSS_KSIZE, 0)
                mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open)
                
                mL = mask[:, lx0:lx1]
                aL, cxL, cyL = biggest_blob(mL)
                mM = mask[:, mx0:mx1]
                aM, cxM, cyM = biggest_blob(mM)
                mR = mask[:, rx0:rx1]
                aR, cxR, cyR = biggest_blob(mR)
                
                hasL = aL >= AREA_MIN_L
                hasM = aM >= AREA_MIN_M
                hasR = aR >= AREA_MIN_R
                
                if hasM or hasL or hasR:
                    print("✅ Line found! Resuming normal following")
                    with state_lock:
                        current_state = RobotState.LINE_FOLLOWING
                    recovery.update_detection(hasL, hasM, hasR, aL, aM, aR)
                else:
                    action_name, left_speed, right_speed = recovery.get_recovery_action(bot)
                    set_tank(bot, left_speed, right_speed)
                    motor_action = action_name
                    print(f"🔍 Searching for line: {action_name}")
                    
                    # Add timeout to prevent infinite searching
                    current_time = time.time()
                    if hasattr(recovery, 'return_start_time'):
                        if current_time - recovery.return_start_time > LINE_SEARCH_TIME:
                            print("⏰ Line search timeout - resuming normal following")
                            with state_lock:
                                current_state = RobotState.LINE_FOLLOWING
                    else:
                        # Initialize the timeout timer
                        recovery.return_start_time = current_time
                
                continue
            
            # --------------------------------------------------
            # STATE: LINE_FOLLOWING (Normal Operation)
            # --------------------------------------------------
            if state == RobotState.LINE_FOLLOWING:
                # Extract ROI band
                y0, y1 = centered_band_y(h, BAND_HEIGHT_FRAC)
                band = frame[y0:y1, 0:w]
                
                # Define ROI boundaries
                lx0, lx1 = 0, int(LEFT_PCT * w)
                mx0, mx1 = lx1, lx1 + int(MID_PCT * w)
                rx0, rx1 = mx1, w
                
                # Create mask
                hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
                mask = cv2.inRange(hsv, lower_black, upper_black)
                mask = cv2.GaussianBlur(mask, GAUSS_KSIZE, 0)
                mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open)
                
                # Detect blobs in each ROI
                mL = mask[:, lx0:lx1]
                aL, cxL, cyL = biggest_blob(mL)
                mM = mask[:, mx0:mx1]
                aM, cxM, cyM = biggest_blob(mM)
                mR = mask[:, rx0:rx1]
                aR, cxR, cyR = biggest_blob(mR)
                
                # Check presence
                hasL = aL >= AREA_MIN_L
                hasM = aM >= AREA_MIN_M
                hasR = aR >= AREA_MIN_R
                
                # Update recovery
                recovery.update_detection(hasL, hasM, hasR, aL, aM, aR)
                
                # Motor control
                motor_action = "stop"
                
                if hasM or hasL or hasR:
                    # Line detected - normal following
                    if hasM:
                        turn_right = hasR and (aR > aL * (1.0 + SIDE_MARGIN))
                        turn_left = hasL and (aL > aR * (1.0 + SIDE_MARGIN))
                        
                        if turn_right:
                            set_tank(bot, BASE + DELTA, BASE - DELTA)
                            motor_action = "turn_right"
                        elif turn_left:
                            set_tank(bot, BASE - DELTA, BASE + DELTA)
                            motor_action = "turn_left"
                        else:
                            set_tank(bot, BASE, BASE)
                            motor_action = "forward"
                    else:
                        # No middle: use sides
                        if hasL and not hasR:
                            set_tank(bot, BASE - DELTA, BASE + DELTA)
                            motor_action = "turn_left"
                        elif hasR and not hasL:
                            set_tank(bot, BASE + DELTA, BASE - DELTA)
                            motor_action = "turn_right"
                        elif hasL and hasR:
                            if aL > aR * (1.0 + SIDE_MARGIN):
                                set_tank(bot, BASE - DELTA, BASE + DELTA)
                                motor_action = "turn_left"
                            elif aR > aL * (1.0 + SIDE_MARGIN):
                                set_tank(bot, BASE + DELTA, BASE - DELTA)
                                motor_action = "turn_right"
                            else:
                                set_tank(bot, BASE, BASE)
                                motor_action = "forward"
                else:
                    # No line - recovery mode
                    action_name, left_speed, right_speed = recovery.get_recovery_action(bot)
                    set_tank(bot, left_speed, right_speed)
                    motor_action = action_name
                
                # ==================================================
                # VISUALIZATION (Web Streaming)
                # ==================================================
                if ENABLE_WEB_STREAM:
                    vis = frame.copy()
                    
                    # Draw ROI boundaries
                    cv2.line(vis, (0, y0), (w, y0), (255, 255, 0), 2)
                    cv2.line(vis, (0, y1), (w, y1), (255, 255, 0), 2)
                    for x in (lx1, mx1):
                        cv2.line(vis, (x, y0), (x, y1), (0, 255, 255), 1)
                    
                    # Draw blobs
                    if cxL is not None:
                        cv2.circle(vis, (lx0 + cxL, y0 + cyL), 5, (0, 0, 255), -1)
                    if cxM is not None:
                        cv2.circle(vis, (mx0 + cxM, y0 + cyM), 5, (0, 255, 0), -1)
                    if cxR is not None:
                        cv2.circle(vis, (rx0 + cxR, y0 + cyR), 5, (255, 0, 0), -1)
                    
                    # Area values
                    cv2.putText(vis, f"L:{aL:.0f}", (lx0 + 5, y0 - 5),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                    cv2.putText(vis, f"M:{aM:.0f}", (mx0 + 5, y0 - 5),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                    cv2.putText(vis, f"R:{aR:.0f}", (rx0 + 5, y0 - 5),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
                    
                    # State and status
                    with state_lock:
                        state_str = current_state.name
                    state_color = (0, 255, 255)  # Default yellow
                    if state_str == "QR_SCANNING":
                        state_color = (255, 0, 255)  # Magenta for QR scanning

                    cv2.putText(vis, f"State: {state_str}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, state_color, 2) 
                                               
                    # Distance
                    with distance_lock:
                        dist_str = f"{latest_distance:.1f}cm" if latest_distance < 999 else "---"
                    dist_color = (0, 0, 255) if latest_distance < OBSTACLE_DISTANCE_CM else (0, 255, 0)
                    cv2.putText(vis, f"Dist: {dist_str}", (10, 60),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, dist_color, 2)
                    
                    # Motor action
                    action_color = (0, 255, 0) if "forward" in motor_action else (0, 165, 255)
                    cv2.putText(vis, f"Action: {motor_action}", (10, 90),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, action_color, 2)
                    
                    # Detection indicators
                    detect_str = f"Detect: {'L' if hasL else '-'}{'M' if hasM else '-'}{'R' if hasR else '-'}"
                    cv2.putText(vis, detect_str, (10, 120),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                    
                    # FPS
                    fps_counter += 1
                    if time.time() - fps_time > 1.0:
                        current_fps = fps_counter
                        fps_counter = 0
                        fps_time = time.time()
                    cv2.putText(vis, f"FPS: {current_fps}", (w - 100, 30),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                    
                    # Create mask visualization
                    mask_full = np.zeros((h, w), dtype=np.uint8)
                    mask_full[y0:y1, 0:w] = mask
                    mask_colored = cv2.cvtColor(mask_full, cv2.COLOR_GRAY2BGR)
                    
                    cv2.line(mask_colored, (lx1, y0), (lx1, y1), (0, 255, 255), 1)
                    cv2.line(mask_colored, (mx1, y0), (mx1, y1), (0, 255, 255), 1)
                    
                    # Update global frames
                    with frame_lock:
                        latest_frame = vis
                        latest_mask = mask_colored
                
                # Debug print
                if SHOW_DEBUG and time.time() - last_print > 0.25:
                    with distance_lock:
                        dist = latest_distance
                    status = recovery.get_status_string()
                    print(f"Areas: L={aL:4.0f} M={aM:4.0f} R={aR:4.0f} | "
                          f"Detect: {'L' if hasL else '-'}{'M' if hasM else '-'}{'R' if hasR else '-'} | "
                          f"Action: {motor_action:15s} | Dist: {dist:.1f}cm | {status}")
                    last_print = time.time()
    
    except KeyboardInterrupt:
        print("\n⚠️ Interrupted by user")
    finally:
        try:
            stop_robot(bot)
            bot.stop_all()
        except:
            pass
        try:
            bot.close()
        except:
            pass
        try:
            GPIO.cleanup()
        except:
            pass
        cap.release()
        print("✅ Cleanup complete")

if __name__ == "__main__":
    main()
