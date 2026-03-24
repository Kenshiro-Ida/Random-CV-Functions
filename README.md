# Eye & Hand Gesture Scroller

A computer vision-based system that allows you to scroll through web pages and documents using either hand gestures or eye movements captured by your webcam.

## Features

### Basic Version (`hand_gesture_scroll.py`)

- **Simple Gesture**: Touch your thumb and index finger together to scroll down
- **Real-time Detection**: Uses OpenCV and MediaPipe for accurate hand tracking
- **Visual Feedback**: Shows hand landmarks and highlights touching fingers
- **Cooldown System**: Prevents accidental multiple scrolls

### Advanced Version (`advanced_hand_scroll.py`)

- **Multiple Gestures**:
  - Thumb + Index finger: Scroll down
  - Thumb + Middle finger: Scroll up
  - Thumb + Ring finger: Page down (larger scroll)
  - Thumb + Pinky finger: Page up (larger scroll)
- **Enhanced Visual Feedback**: Different colors and animations for each gesture
- **Better Performance**: Optimized detection algorithms
- **Status Display**: Shows current gesture being detected

### Eye Tracking Version (`eye_tracking_scroll.py`)

- **Eye Movement Detection**: Tracks your eye movements using MediaPipe Face Mesh
- **Vertical Scrolling**: Look from bottom to top of the screen to scroll down
- **Real-time Tracking**: Monitors eye position and movement patterns
- **Visual Feedback**: Shows eye landmarks and movement path

### Advanced Eye Tracking (`advanced_eye_scroll.py`)

- **Multi-directional Control**:
  - Look from bottom to top: Scroll down
  - Look from top to bottom: Scroll up
  - Look from left to right: Page down
  - Look from right to left: Page up
- **Calibration System**: Automatic calibration for better accuracy
- **Enhanced Visualization**: Color-coded movement detection and path tracking
- **Sensitivity Controls**: Adjustable movement thresholds

## Requirements

- Python 3.7 or higher
- Webcam
- Good lighting conditions for hand and face detection

## Installation

1. **Clone or download this repository**

2. **Install the required dependencies**:

   ```bash
   pip install -r requirements.txt
   ```

   Or install manually:

   ```bash
   pip install opencv-python mediapipe numpy pyautogui
   ```

## Usage

### Basic Version

```bash
python hand_gesture_scroll.py
```

### Advanced Version

```bash
python advanced_hand_scroll.py
```

### Eye Tracking Version

```bash
python eye_tracking_scroll.py
```

### Advanced Eye Tracking

```bash
python advanced_eye_scroll.py
```

## How to Use

### Hand Gesture Mode

1. **Run the script** of your choice
2. **Position your hand** in front of the webcam
3. **Make the gesture**:
   - For basic version: Touch your thumb and index finger together
   - For advanced version: Use different finger combinations as shown on screen
4. **Press 'q'** to quit the application

### Eye Tracking Mode

1. **Run the eye tracking script**
2. **Position your face** in front of the webcam
3. **Look in the desired direction**:
   - Look from bottom to top: Scroll down
   - Look from top to bottom: Scroll up (advanced version)
   - Look from left to right: Page down (advanced version)
   - Look from right to left: Page up (advanced version)
4. **Press 'c'** to recalibrate (advanced version)
5. **Press 'q'** to quit the application

## Gesture Guide

### Hand Gestures

#### Basic Version

- **Scroll Down**: Touch thumb and index finger together

#### Advanced Version

- **Scroll Down**: Thumb + Index finger
- **Scroll Up**: Thumb + Middle finger
- **Page Down**: Thumb + Ring finger
- **Page Up**: Thumb + Pinky finger

### Eye Movements

#### Basic Eye Tracking

- **Scroll Down**: Look from bottom to top of the screen

#### Advanced Eye Tracking

- **Scroll Down**: Look from bottom to top
- **Scroll Up**: Look from top to bottom
- **Page Down**: Look from left to right
- **Page Up**: Look from right to left

## Tips for Best Performance

### Hand Gesture Mode

1. **Good Lighting**: Ensure your hand is well-lit and clearly visible
2. **Clean Background**: Use a plain background for better detection
3. **Hand Position**: Keep your hand in the center of the camera view
4. **Distance**: Maintain a reasonable distance from the camera (20-50 cm)
5. **Gesture Clarity**: Make clear, deliberate finger touches

### Eye Tracking Mode

1. **Good Lighting**: Ensure your face is well-lit and clearly visible
2. **Clean Background**: Use a plain background for better detection
3. **Face Position**: Keep your face in the center of the camera view
4. **Distance**: Maintain a reasonable distance from the camera (30-60 cm)
5. **Eye Movement**: Make deliberate, smooth eye movements
6. **Calibration**: Use the calibration feature for better accuracy

## Troubleshooting

### Camera Not Working

- Ensure your webcam is connected and not being used by another application
- Try changing the camera index in the code (e.g., `cv2.VideoCapture(1)`)

### Poor Detection

- Improve lighting conditions
- Clean your webcam lens
- Ensure your hand/face is clearly visible
- Try adjusting the `scroll_threshold` or `eye_movement_threshold` value in the code
- For eye tracking: Ensure your eyes are clearly visible and not obstructed by glasses reflections

### Scroll Not Working

- Make sure you have focus on a scrollable application (browser, document, etc.)
- Check if pyautogui is working correctly on your system

## Customization

You can modify the following parameters in the code:

### Hand Gesture Mode

- `scroll_threshold`: Distance threshold for finger touch detection (default: 0.04-0.05)
- `scroll_cooldown`: Time between scroll actions (default: 0.3-0.5 seconds)
- `scroll_amount`: Number of pixels to scroll (default: 3-5 pixels)

### Eye Tracking Mode

- `eye_movement_threshold`: Threshold for detecting eye movement (default: 0.015-0.02)
- `scroll_cooldown`: Time between scroll actions (default: 0.3-0.5 seconds)
- `scroll_amount`: Number of pixels to scroll (default: 3-5 pixels)
- `movement_detection_frames`: Number of frames to detect movement (default: 5-8)

## Technical Details

### Hand Gesture Mode

- **Hand Tracking**: Uses MediaPipe Hands for accurate 21-point hand landmark detection
- **Gesture Recognition**: Calculates Euclidean distance between finger tips
- **Scroll Control**: Uses pyautogui for system-wide scrolling
- **Real-time Processing**: Processes video frames at 30+ FPS

### Eye Tracking Mode

- **Face Mesh**: Uses MediaPipe Face Mesh for accurate 468-point facial landmark detection
- **Eye Tracking**: Tracks eye center positions using 32 eye landmarks
- **Movement Detection**: Uses polynomial fitting to detect movement trends
- **Calibration**: Automatic calibration system for improved accuracy

## Dependencies

- **OpenCV**: Computer vision library for video capture and image processing
- **MediaPipe**: Google's ML framework for hand tracking
- **NumPy**: Numerical computing library
- **PyAutoGUI**: Cross-platform GUI automation library

## License

This project is open source and available under the MIT License.

## Contributing

Feel free to submit issues, feature requests, or pull requests to improve this project!
