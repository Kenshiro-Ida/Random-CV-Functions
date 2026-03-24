#!/usr/bin/env python3
"""
Test script to verify installation and camera functionality
"""

def test_imports():
    """Test if all required packages can be imported"""
    print("Testing imports...")
    
    try:
        import cv2
        print(f"✓ OpenCV version: {cv2.__version__}")
    except ImportError as e:
        print(f"✗ OpenCV import failed: {e}")
        return False
    
    try:
        import mediapipe as mp
        print(f"✓ MediaPipe version: {mp.__version__}")
    except ImportError as e:
        print(f"✗ MediaPipe import failed: {e}")
        return False
    
    try:
        import numpy as np
        print(f"✓ NumPy version: {np.__version__}")
    except ImportError as e:
        print(f"✗ NumPy import failed: {e}")
        return False
    
    try:
        import pyautogui
        print(f"✓ PyAutoGUI version: {pyautogui.__version__}")
    except ImportError as e:
        print(f"✗ PyAutoGUI import failed: {e}")
        return False
    
    return True

def test_camera():
    """Test if camera can be accessed"""
    print("\nTesting camera access...")
    
    try:
        import cv2
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("✗ Camera not accessible")
            return False
        
        ret, frame = cap.read()
        if not ret:
            print("✗ Cannot read from camera")
            cap.release()
            return False
        
        print(f"✓ Camera working - Frame size: {frame.shape}")
        cap.release()
        return True
        
    except Exception as e:
        print(f"✗ Camera test failed: {e}")
        return False

def test_mediapipe():
    """Test MediaPipe hand detection"""
    print("\nTesting MediaPipe hand detection...")
    
    try:
        import cv2
        import mediapipe as mp
        
        # Initialize MediaPipe
        mp_hands = mp.solutions.hands
        hands = mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        
        # Test with camera
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("✗ Camera not available for MediaPipe test")
            return False
        
        # Capture a few frames to test
        for i in range(10):
            ret, frame = cap.read()
            if ret:
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = hands.process(rgb_frame)
                if results.multi_hand_landmarks:
                    print("✓ MediaPipe hand detection working")
                    cap.release()
                    hands.close()
                    return True
        
        print("⚠ MediaPipe working but no hands detected (this is normal)")
        cap.release()
        hands.close()
        return True
        
    except Exception as e:
        print(f"✗ MediaPipe test failed: {e}")
        return False

def main():
    """Run all tests"""
    print("Hand Gesture Scroller - Installation Test")
    print("=" * 40)
    
    # Test imports
    if not test_imports():
        print("\n❌ Import test failed. Please install missing dependencies:")
        print("pip install -r requirements.txt")
        return
    
    # Test camera
    if not test_camera():
        print("\n❌ Camera test failed. Please check your webcam connection.")
        return
    
    # Test MediaPipe
    if not test_mediapipe():
        print("\n❌ MediaPipe test failed.")
        return
    
    print("\n✅ All tests passed! You're ready to use the hand gesture scroller.")
    print("\nTo start using:")
    print("  python hand_gesture_scroll.py     # Basic version")
    print("  python advanced_hand_scroll.py    # Advanced version")

if __name__ == "__main__":
    main() 