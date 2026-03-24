import cv2
import mediapipe as mp
import numpy as np
import pyautogui
import time
from math import sqrt

class AdvancedHandGestureScroller:
    def __init__(self):
        # Initialize MediaPipe
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        self.mp_draw = mp.solutions.drawing_utils
        
        # Initialize camera
        self.cap = cv2.VideoCapture(0)
        
        # Gesture detection parameters
        self.scroll_threshold = 0.04  # Distance threshold for finger touch
        self.scroll_cooldown = 0.3    # Cooldown between scrolls (seconds)
        self.last_scroll_time = 0
        
        # Scroll parameters
        self.scroll_amount = 5  # Pixels to scroll
        
        # Hand landmarks indices
        self.THUMB_TIP = 4
        self.INDEX_TIP = 8
        self.MIDDLE_TIP = 12
        self.RING_TIP = 16
        self.PINKY_TIP = 20
        self.WRIST = 0
        
        # Gesture states
        self.last_gesture = None
        self.gesture_hold_time = 0
        
        print("Advanced Hand Gesture Scroller initialized!")
        print("Controls:")
        print("- Touch thumb and index finger: Scroll down")
        print("- Touch thumb and middle finger: Scroll up")
        print("- Touch thumb and ring finger: Page down")
        print("- Touch thumb and pinky finger: Page up")
        print("- Press 'q' to quit")
    
    def calculate_distance(self, point1, point2):
        """Calculate Euclidean distance between two points"""
        return sqrt((point1[0] - point2[0])**2 + (point1[1] - point2[1])**2)
    
    def get_finger_tip_coordinates(self, hand_landmarks, frame_shape):
        """Get coordinates of all finger tips"""
        h, w, _ = frame_shape
        tips = {}
        
        for tip_id in [self.THUMB_TIP, self.INDEX_TIP, self.MIDDLE_TIP, self.RING_TIP, self.PINKY_TIP]:
            tip = hand_landmarks.landmark[tip_id]
            tips[tip_id] = (int(tip.x * w), int(tip.y * h))
        
        return tips
    
    def detect_finger_touch(self, hand_landmarks, frame_shape, finger1, finger2):
        """Detect if two specific fingers are touching"""
        if not hand_landmarks:
            return False
        
        tips = self.get_finger_tip_coordinates(hand_landmarks, frame_shape)
        
        if finger1 not in tips or finger2 not in tips:
            return False
        
        distance = self.calculate_distance(tips[finger1], tips[finger2])
        normalized_distance = distance / sqrt(frame_shape[0]**2 + frame_shape[1]**2)
        
        return normalized_distance < self.scroll_threshold
    
    def detect_gesture(self, hand_landmarks, frame_shape):
        """Detect which gesture is being performed"""
        if not hand_landmarks:
            return None
        
        # Check different finger combinations
        if self.detect_finger_touch(hand_landmarks, frame_shape, self.THUMB_TIP, self.INDEX_TIP):
            return "scroll_down"
        elif self.detect_finger_touch(hand_landmarks, frame_shape, self.THUMB_TIP, self.MIDDLE_TIP):
            return "scroll_up"
        elif self.detect_finger_touch(hand_landmarks, frame_shape, self.THUMB_TIP, self.RING_TIP):
            return "page_down"
        elif self.detect_finger_touch(hand_landmarks, frame_shape, self.THUMB_TIP, self.PINKY_TIP):
            return "page_up"
        
        return None
    
    def execute_gesture(self, gesture):
        """Execute the detected gesture"""
        current_time = time.time()
        if current_time - self.last_scroll_time > self.scroll_cooldown:
            if gesture == "scroll_down":
                pyautogui.scroll(-self.scroll_amount)
                print("Scrolled down")
            elif gesture == "scroll_up":
                pyautogui.scroll(self.scroll_amount)
                print("Scrolled up")
            elif gesture == "page_down":
                pyautogui.scroll(-self.scroll_amount * 10)
                print("Page down")
            elif gesture == "page_up":
                pyautogui.scroll(self.scroll_amount * 10)
                print("Page up")
            
            self.last_scroll_time = current_time
    
    def draw_gesture_visualization(self, frame, hand_landmarks, gesture):
        """Draw visual feedback for detected gestures"""
        if not hand_landmarks or not gesture:
            return
        
        tips = self.get_finger_tip_coordinates(hand_landmarks, frame.shape)
        
        # Determine which fingers to highlight based on gesture
        highlight_fingers = []
        if gesture == "scroll_down":
            highlight_fingers = [self.THUMB_TIP, self.INDEX_TIP]
        elif gesture == "scroll_up":
            highlight_fingers = [self.THUMB_TIP, self.MIDDLE_TIP]
        elif gesture == "page_down":
            highlight_fingers = [self.THUMB_TIP, self.RING_TIP]
        elif gesture == "page_up":
            highlight_fingers = [self.THUMB_TIP, self.PINKY_TIP]
        
        # Draw circles around highlighted fingers
        for finger_id in highlight_fingers:
            if finger_id in tips:
                cv2.circle(frame, tips[finger_id], 15, (0, 255, 0), -1)
                cv2.circle(frame, tips[finger_id], 20, (0, 255, 0), 2)
        
        # Draw line between touching fingers
        if len(highlight_fingers) == 2:
            cv2.line(frame, tips[highlight_fingers[0]], tips[highlight_fingers[1]], (0, 255, 0), 4)
    
    def run(self):
        """Main loop for hand gesture detection and scrolling"""
        try:
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    print("Failed to grab frame")
                    break
                
                # Flip frame horizontally for mirror effect
                frame = cv2.flip(frame, 1)
                
                # Convert to RGB for MediaPipe
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = self.hands.process(rgb_frame)
                
                current_gesture = None
                
                # Process hand landmarks
                if results.multi_hand_landmarks:
                    for hand_landmarks in results.multi_hand_landmarks:
                        # Draw landmarks
                        self.mp_draw.draw_landmarks(
                            frame, 
                            hand_landmarks, 
                            self.mp_hands.HAND_CONNECTIONS,
                            self.mp_draw.DrawingSpec(color=(255, 0, 0), thickness=2, circle_radius=2),
                            self.mp_draw.DrawingSpec(color=(0, 255, 0), thickness=2)
                        )
                        
                        # Detect gesture
                        current_gesture = self.detect_gesture(hand_landmarks, frame.shape)
                        
                        # Execute gesture
                        if current_gesture:
                            self.execute_gesture(current_gesture)
                            self.draw_gesture_visualization(frame, hand_landmarks, current_gesture)
                
                # Add instructions and status to frame
                cv2.putText(frame, "Thumb + Index: Scroll Down", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                cv2.putText(frame, "Thumb + Middle: Scroll Up", 
                           (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                cv2.putText(frame, "Thumb + Ring: Page Down", 
                           (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                cv2.putText(frame, "Thumb + Pinky: Page Up", 
                           (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                cv2.putText(frame, "Press 'q' to quit", 
                           (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                
                # Show current gesture status
                if current_gesture:
                    cv2.putText(frame, f"Gesture: {current_gesture.replace('_', ' ').title()}", 
                               (10, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                else:
                    cv2.putText(frame, "No gesture detected", 
                               (10, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                # Display frame
                cv2.imshow('Advanced Hand Gesture Scroller', frame)
                
                # Check for quit
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                    
        except KeyboardInterrupt:
            print("\nStopping hand gesture detection...")
        finally:
            self.cleanup()
    
    def cleanup(self):
        """Clean up resources"""
        self.cap.release()
        cv2.destroyAllWindows()
        self.hands.close()

if __name__ == "__main__":
    # Disable pyautogui failsafe for better performance
    pyautogui.FAILSAFE = False
    
    scroller = AdvancedHandGestureScroller()
    scroller.run() 