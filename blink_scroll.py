import cv2
import mediapipe as mp
import numpy as np
import pyautogui
import time
from collections import deque

class BlinkScroller:
    def __init__(self):
        # Initialize MediaPipe
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.mp_draw = mp.solutions.drawing_utils
        
        # Initialize camera
        self.cap = cv2.VideoCapture(0)
        
        # Blink detection parameters
        self.blink_threshold = 0.21  # EAR threshold for blink detection
        self.blink_cooldown = 0.5    # Cooldown between blinks (seconds)
        self.last_blink_time = 0
        
        # Scroll parameters
        self.scroll_amount = 5  # Pixels to scroll
        
        # Eye landmarks indices (MediaPipe Face Mesh)
        self.LEFT_EYE = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
        self.RIGHT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
        
        # Blink tracking
        self.blink_counter = 0
        self.ear_history = deque(maxlen=10)  # Store last 10 EAR values
        
        print("Blink Scroller initialized!")
        print("Blink to scroll down")
        print("Press 'q' to quit")
    
    def calculate_ear(self, eye_points):
        """Calculate Eye Aspect Ratio (EAR)"""
        # Vertical distances
        A = np.linalg.norm(eye_points[1] - eye_points[5])
        B = np.linalg.norm(eye_points[2] - eye_points[4])
        
        # Horizontal distance
        C = np.linalg.norm(eye_points[0] - eye_points[3])
        
        # EAR formula
        ear = (A + B) / (2.0 * C)
        return ear
    
    def get_eye_points(self, landmarks, eye_indices):
        """Get eye landmark points"""
        eye_points = []
        for idx in eye_indices:
            point = landmarks.landmark[idx]
            eye_points.append([point.x, point.y])
        return np.array(eye_points)
    
    def detect_blink(self, left_ear, right_ear):
        """Detect if a blink occurred"""
        # Use average EAR of both eyes
        avg_ear = (left_ear + right_ear) / 2.0
        
        # Add to history
        self.ear_history.append(avg_ear)
        
        # Need at least 3 frames to detect blink
        if len(self.ear_history) < 3:
            return False
        
        # Check if current EAR is below threshold (eye closed)
        if avg_ear < self.blink_threshold:
            # Check if previous frame was above threshold (eye was open)
            if len(self.ear_history) >= 2 and self.ear_history[-2] > self.blink_threshold:
                return True
        
        return False
    
    def scroll_down(self):
        """Perform scroll down action"""
        current_time = time.time()
        if current_time - self.last_blink_time > self.blink_cooldown:
            pyautogui.scroll(-self.scroll_amount)
            self.last_blink_time = current_time
            self.blink_counter += 1
            print(f"Blink detected! Scrolled down (Total blinks: {self.blink_counter})")
            return True
        return False
    
    def draw_eye_tracking(self, frame, landmarks, left_ear, right_ear, is_blinking=False):
        """Draw eye tracking visualization"""
        h, w, _ = frame.shape
        
        # Draw eye landmarks
        for eye_indices in [self.LEFT_EYE, self.RIGHT_EYE]:
            eye_points = []
            for idx in eye_indices:
                point = landmarks.landmark[idx]
                pixel_point = (int(point.x * w), int(point.y * h))
                eye_points.append(pixel_point)
            
            # Draw eye outline with different colors
            eye_points = np.array(eye_points, np.int32)
            if is_blinking:
                cv2.polylines(frame, [eye_points], True, (0, 0, 255), 2)  # Red when blinking
            else:
                cv2.polylines(frame, [eye_points], True, (0, 255, 255), 1)  # Yellow when open
        
        # Draw EAR values
        cv2.putText(frame, f"Left EAR: {left_ear:.3f}", 
                   (10, frame.shape[0] - 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(frame, f"Right EAR: {right_ear:.3f}", 
                   (10, frame.shape[0] - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Draw blink counter
        cv2.putText(frame, f"Blinks: {self.blink_counter}", 
                   (10, frame.shape[0] - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Draw blink status
        if is_blinking:
            cv2.putText(frame, "BLINKING!", 
                       (10, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    
    def run(self):
        """Main loop for blink detection and scrolling"""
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
                results = self.face_mesh.process(rgb_frame)
                
                is_blinking = False
                
                if results.multi_face_landmarks:
                    for face_landmarks in results.multi_face_landmarks:
                        # Get eye points
                        left_eye_points = self.get_eye_points(face_landmarks, self.LEFT_EYE)
                        right_eye_points = self.get_eye_points(face_landmarks, self.RIGHT_EYE)
                        
                        # Calculate EAR for both eyes
                        left_ear = self.calculate_ear(left_eye_points)
                        right_ear = self.calculate_ear(right_eye_points)
                        
                        # Detect blink
                        if self.detect_blink(left_ear, right_ear):
                            is_blinking = True
                            self.scroll_down()
                        
                        # Draw eye tracking
                        self.draw_eye_tracking(frame, face_landmarks, left_ear, right_ear, is_blinking)
                
                # Add instructions to frame
                cv2.putText(frame, "Blink to scroll down", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(frame, "Press 'q' to quit", 
                           (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                # Show threshold line
                cv2.putText(frame, f"Threshold: {self.blink_threshold}", 
                           (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                
                # Display frame
                cv2.imshow('Blink Scroller', frame)
                
                # Check for quit
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                    
        except KeyboardInterrupt:
            print("\nStopping blink detection...")
        finally:
            self.cleanup()
    
    def cleanup(self):
        """Clean up resources"""
        self.cap.release()
        cv2.destroyAllWindows()
        self.face_mesh.close()

if __name__ == "__main__":
    # Disable pyautogui failsafe for better performance
    pyautogui.FAILSAFE = False
    
    scroller = BlinkScroller()
    scroller.run() 