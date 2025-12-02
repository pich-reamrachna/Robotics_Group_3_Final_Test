# Robotics Final Test - Line Follower with Object Detection

An integrated robotics system that combines line following, obstacle detection, QR code scanning, and YOLO-based object detection on a Raspberry Pi.

## Project Overview

This project implements a sophisticated autonomous robot that:
- **Follows black lines** on the ground using camera-based vision
- **Detects obstacles** using ultrasonic sensors
- **Identifies objects** (red/green boxes) using YOLO object detection
- **Avoids obstacles** with intelligent arc maneuvers
- **Scans QR codes** for command execution
- **Recovers from line loss** using multi-stage recovery strategies
- **Streams video** to a web interface for monitoring

## Files

### 1. `follower.py`
**Main control program** - Orchestrates all robot operations.

**Key Features:**
- State machine with 6 operational states (Line Following, Obstacle Detection, Avoiding Obstacle, Returning to Line, Recovery, QR Scanning)
- Real-time camera processing for line detection
- YOLO-based object color identification
- Ultrasonic sensor monitoring for obstacles
- QR code detection and command execution
- Flask-based web streaming interface
- Motor control with ramping for smooth acceleration
- Recovery mechanisms for lost lines

**Main States:**
- `LINE_FOLLOWING`: Normal line tracking
- `OBSTACLE_DETECTED`: Robot detected an obstacle
- `AVOIDING_OBSTACLE`: Executing arc maneuver around obstacle
- `RETURNING_TO_LINE`: Searching for line after arc
- `RECOVERY`: Multi-stage line recovery strategies
- `QR_SCANNING`: QR code detection mode

### 2. `auppbot.py`
**Robot hardware interface** - Controls motors, servos, and communication with the robot controller.

**Provides:**
- Motor control (Motor1-4)
- Servo control
- Serial communication with robot microcontroller
- Motor ramping and speed management

### 3. `best.onnx`
**Pre-trained YOLO model** - Detects red and green box objects.

**Specifications:**
- Format: ONNX (Open Neural Network Exchange)
- Classes: `redbox`, `greenbox`
- Input size: 320x320
- Confidence threshold: 0.5

## Hardware Requirements

### Robot Components:
- **Raspberry Pi** (4GB+ RAM recommended)
- **4 DC Motors** with motor driver
- **USB Webcam** (640x480 minimum resolution)
- **Ultrasonic Sensor** (HC-SR04)
  - Trigger Pin: GPIO 24
  - Echo Pin: GPIO 23
- **Servo Motor** (optional, for camera tilt)
- **Serial USB Connection** (`/dev/ttyUSB0`)

### Wiring:
- Motor 1 & 2: Left side (front and rear)
- Motor 3 & 4: Right side (front and rear)
- Ultrasonic trigger: GPIO 24
- Ultrasonic echo: GPIO 23

## Software Requirements

### Python Version:
- Python 3.7+

### System Packages:
```bash
sudo apt-get update
sudo apt-get install python3-pip python3-dev
sudo apt-get install libatlas-base-dev
sudo apt-get install libjasper-dev
sudo apt-get install libhdf5-dev
sudo apt-get install libharfbuzz0b libwebp6
sudo apt-get install libopenjp2-7
sudo apt-get install libtiff6
sudo apt-get install libzbar0  # For QR code detection
```

### Python Dependencies:

#### Standard Setup:
```bash
pip install --upgrade pip
pip install opencv-python
pip install numpy
pip install flask
pip install pyzbar
pip install RPi.GPIO
```

#### YOLO Setup (PyTorch with CUDA 12.1):
Create a dedicated virtual environment for YOLO dependencies:

```bash
# Create virtual environment
python3 -m venv yolo_env
source yolo_env/bin/activate

# Upgrade pip
pip install --upgrade pip

# Install PyTorch with CUDA 12.1 support
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Install Ultralytics (YOLOv8)
pip install ultralytics
```

**Note:** PyTorch installation may take 10-15 minutes. The CUDA 12.1 index provides GPU-optimized builds.

## Installation Steps

1. **Clone or download the project:**
   ```bash
   cd ~/robotics_project
   ```

2. **Set up the YOLO virtual environment:**
   ```bash
   python3 -m venv yolo_env
   source yolo_env/bin/activate
   pip install --upgrade pip
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
   pip install ultralytics
   pip install opencv-python numpy flask pyzbar
   ```

3. **Install system-level dependencies:**
   ```bash
   sudo apt-get install libzbar0
   ```

4. **For non-YOLO features (optional lightweight setup):**
   ```bash
   pip install opencv-python numpy flask pyzbar RPi.GPIO
   ```

5. **Verify YOLO installation:**
   ```bash
   python3 -c "from ultralytics import YOLO; print('YOLO loaded successfully')"
   ```

## Configuration

Edit the configuration section in `follower.py` to customize:

### Camera Settings:
```python
CAM_INDEX = 0              # Camera device index
W, H = 640, 480           # Resolution
ROTATE_90_CW = True       # Rotate 180 degrees
BAND_HEIGHT_FRAC = 0.10   # Processing band height
```

### Line Detection:
```python
lower_black = np.array([0, 0, 0], dtype=np.uint8)
upper_black = np.array([180, 255, 70], dtype=np.uint8)
AREA_MIN_L = 1200         # Left region min area
AREA_MIN_M = 1500         # Middle region min area
AREA_MIN_R = 1200         # Right region min area
SIDE_MARGIN = 0.35        # Turn threshold
```

### Motor Control:
```python
BASE = 13                 # Forward cruise speed
DELTA = 9                 # Steering differential
LEFT_SIGN = +1            # Motor polarity
RIGHT_SIGN = +1
```

### Obstacle Detection:
```python
OBSTACLE_DISTANCE_CM = 15.0       # Stop distance
SENSOR_CHECK_INTERVAL = 0.1       # Check frequency
```

### Arc Maneuver:
```python
ARC_SPEED = 20            # Obstacle avoidance speed
ARC_TURN_TIME = 1.0       # Turn duration
ARC_FORWARD_TIME = 0.8    # Movement duration
```

### YOLO Detection:
```python
MODEL_PATH = "best.onnx"  # Model file path
YOLO_IMG_SIZE = 320       # Input size
YOLO_CONF = 0.5           # Confidence threshold
RED_CLASS = "redbox"      # Red object class name
GREEN_CLASS = "greenbox"  # Green object class name
```

### Web Streaming:
```python
ENABLE_WEB_STREAM = True
WEB_PORT = 5000
SHOW_DEBUG = True
```

### QR Code:
```python
QR_SCAN_TIME = 7.0                    # Scan duration
QR_CONFIDENCE_THRESHOLD = 2           # Required detections
```

## Running the Program

### Activate Virtual Environment:
```bash
source yolo_env/bin/activate
```

### Run the Main Program:
```bash
python3 follower.py
```

### Web Interface:
Once running, access the web stream at:
```
http://<RASPBERRY_PI_IP>:5000
```

This displays:
- Live camera feed with line tracking visualization
- Binary mask overlay
- Real-time status (state, distance, action, FPS)
- Detection indicators

### Stop the Program:
Press `Ctrl+C` in the terminal.

## State Machine Logic

```
┌─────────────────┐
│  LINE_FOLLOWING │ ◄─────────────────────┐
└────────┬────────┘                        │
         │ (obstacle detected)             │
         ▼                                  │
┌──────────────────────┐                   │
│ OBSTACLE_DETECTED    │                   │
└────────┬─────────────┘                   │
         │                                  │
         ├─► RED object ──► AVOIDING_OBSTACLE (right)
         │                      │
         ├─► GREEN object ──► AVOIDING_OBSTACLE (left)
         │                      │
         └─► UNKNOWN ──► QR_SCANNING
                              │
                    ┌─────────┴──────────┐
                    ▼                    ▼
            RETURNING_TO_LINE    (line found/lost)
                    │                    │
                    └────────┬───────────┘
                             ▼
                     LINE_FOLLOWING
```

## Recovery Strategies

When the line is lost, the robot executes multi-stage recovery:

1. **Memory Phase** (0.5s): Continue in last known direction
2. **Scanning Phase** (2.0s): Slow rotation in initial direction
3. **Reverse Phase** (1.0s): Back up to find line
4. **Aggressive Scan** (ongoing): Fast rotation in opposite direction

## Obstacle Avoidance Algorithm

When a red or green object is detected:

**Phase 1 - Arc Maneuver (4 steps):**
1. Turn 90° away from line
2. Move forward (past obstacle)
3. Turn 90° toward line direction
4. Move forward (parallel to path)

**Phase 2 - Return to Line (2 steps):**
5. Turn 90° back to original orientation
6. Move forward while searching for line

## QR Code Commands

The robot can execute commands encoded in QR codes:
- `https://q.me-qr.com/Ot2R1yXg` - Execute left U-turn
- `https://q.me-qr.com/V1uzCDL3` - Execute right U-turn

QR codes must be detected consistently (≥2 detections) for command execution.

## Troubleshooting

### YOLO Model Not Loading:
```
❌ Failed to load YOLO model
```
**Solution:** Ensure `best.onnx` is in the project directory and PyTorch is installed correctly.

### Ultrasonic Sensor Errors:
```
⚠️ Ultrasonic error
```
**Solution:** Check GPIO pin connections (24, 23) and ensure RPi.GPIO is installed.

### Camera Issues:
```
❌ Cannot open camera
```
**Solution:** Check USB camera connection and permissions:
```bash
ls /dev/video*
sudo usermod -a -G video $USER
```

### Web Stream Not Accessible:
**Solution:** Check firewall and ensure Flask is running:
```bash
sudo ufw allow 5000/tcp
```

### Line Detection Failing:
**Solution:** Adjust color range in configuration:
- Increase `upper_black` values for lighter lines
- Adjust `BAND_HEIGHT_FRAC` for larger/smaller processing area
- Modify area thresholds (`AREA_MIN_L`, `AREA_MIN_M`, `AREA_MIN_R`)

### Motor Not Responding:
**Solution:** Verify serial connection and motor polarity:
```bash
ls /dev/ttyUSB*
```

## Performance Tuning

### Faster Line Following:
- Increase `BASE` speed
- Reduce `DELTA` for smoother turns
- Decrease `BAND_HEIGHT_FRAC` for faster response

### More Stable Line Following:
- Increase `AREA_MIN_L`, `AREA_MIN_M`, `AREA_MIN_R`
- Increase `SIDE_MARGIN` threshold
- Decrease `BASE` speed

### Better Obstacle Avoidance:
- Adjust `ARC_SPEED`, `ARC_TURN_TIME`, `ARC_FORWARD_TIME`
- Modify recovery speeds and durations

## Debug Output

Enable debug mode to see detailed output:
```python
SHOW_DEBUG = True
```

Output shows:
- Blob areas (Left, Middle, Right)
- Detection status
- Current action
- Distance reading
- FPS counter
- Recovery status

## Technical Details

### Vision Processing:
- Converts frame to HSV colorspace
- Creates binary mask using color thresholds
- Applies Gaussian blur for noise reduction
- Uses morphological opening to clean mask
- Finds contours and calculates centroids

### Motor Control:
- PWM speed range: -99 to +99
- Supports ramping for smooth acceleration
- Tank steering for differential control
- Configurable polarity for motor direction

### Threading:
- Ultrasonic monitoring runs in background thread
- Web server runs in separate thread
- State machine protected with locks for thread safety

## Safety Considerations

- Robot stops immediately when obstacle detected
- Ultrasonic check interval: 100ms (10 Hz)
- Motor commands clamped to safe range (-99 to +99)
- Timeout protection on line recovery (2.0s max)
- QR command requires multiple confirmations

## License

Project for Robotics Finals

## Support

For issues or questions:
1. Check debug output (`SHOW_DEBUG = True`)
2. Review configuration values
3. Test individual components (camera, motors, sensors)
4. Access web interface for visual diagnostics
