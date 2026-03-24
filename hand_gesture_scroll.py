import cv2
import mediapipe as mp
import numpy as np
import pyautogui
import time
from math import sqrt

class HandGestureScroller:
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
        self.scroll_threshold = 0.05  # Distance threshold for finger touch
        self.scroll_cooldown = 0.2    # Cooldown between scrolls (seconds) - reduced from 0.5
        self.last_scroll_time = 0
        
        # Scroll parameters
        self.scroll_amount = 10  # Pixels to scroll (increased from 3)
        
        # Hand landmarks indices
        self.THUMB_TIP = 4
        self.INDEX_TIP = 8
        
        print("Hand Gesture Scroller initialized!")
        print("Press 'q' to quit")
        print("Touch your thumb and index finger to scroll")
    
    def calculate_distance(self, point1, point2):
        """Calculate Euclidean distance between two points"""
        return sqrt((point1[0] - point2[0])**2 + (point1[1] - point2[1])**2)
    
    def detect_thumb_index_touch(self, hand_landmarks, frame_shape):
        """Detect if thumb and index finger are touching"""
        if not hand_landmarks:
            return False
        
        # Get thumb tip and index tip coordinates
        thumb_tip = hand_landmarks.landmark[self.THUMB_TIP]
        index_tip = hand_landmarks.landmark[self.INDEX_TIP]
        
        # Convert to pixel coordinates
        h, w, _ = frame_shape
        thumb_pixel = (int(thumb_tip.x * w), int(thumb_tip.y * h))
        index_pixel = (int(index_tip.x * w), int(index_tip.y * h))
        
        # Calculate distance
        distance = self.calculate_distance(thumb_pixel, index_pixel)
        
        # Normalize distance by frame size
        normalized_distance = distance / sqrt(w**2 + h**2)
        
        return normalized_distance < self.scroll_threshold
    
    def scroll(self, direction='down'):
        """Perform scrolling action"""
        current_time = time.time()
        if current_time - self.last_scroll_time > self.scroll_cooldown:
            if direction == 'down':
                pyautogui.scroll(-self.scroll_amount)
            else:
                pyautogui.scroll(self.scroll_amount)
            self.last_scroll_time = current_time
            print(f"Scrolled {direction}")
    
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
                
                # Draw hand landmarks
                if results.multi_hand_landmarks:
                    for hand_landmarks in results.multi_hand_landmarks:
                        # Draw landmarks
                        self.mp_draw.draw_landmarks(
                            frame, 
                            hand_landmarks, 
                            self.mp_hands.HAND_CONNECTIONS
                        )
                        
                        # Check for thumb-index touch
                        if self.detect_thumb_index_touch(hand_landmarks, frame.shape):
                            # Draw circle around touching fingers
                            thumb_tip = hand_landmarks.landmark[self.THUMB_TIP]
                            index_tip = hand_landmarks.landmark[self.INDEX_TIP]
                            
                            h, w, _ = frame.shape
                            thumb_pixel = (int(thumb_tip.x * w), int(thumb_tip.y * h))
                            index_pixel = (int(index_tip.x * w), int(index_tip.y * h))
                            
                            # Draw circles around finger tips
                            cv2.circle(frame, thumb_pixel, 10, (0, 255, 0), -1)
                            cv2.circle(frame, index_pixel, 10, (0, 255, 0), -1)
                            
                            # Draw line between fingers
                            cv2.line(frame, thumb_pixel, index_pixel, (0, 255, 0), 3)
                            
                            # Trigger scroll
                            self.scroll('down')
                
                # Add instructions to frame
                cv2.putText(frame, "Touch thumb and index finger to scroll", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(frame, "Press 'q' to quit", 
                           (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                # Display frame
                cv2.imshow('Hand Gesture Scroller', frame)
                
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
    
    scroller = HandGestureScroller()
    scroller.run() 