import cv2
import mediapipe as mp
import numpy as np
import pyautogui
import time
from collections import deque

class AdvancedBlinkScroller:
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
        self.blink_threshold = 0.21      # EAR threshold for blink detection
        self.blink_cooldown = 0.3        # Cooldown between blinks (seconds)
        self.last_blink_time = 0
        
        # Scroll parameters
        self.scroll_amount = 3  # Pixels to scroll
        
        # Eye landmarks indices (MediaPipe Face Mesh)
        self.LEFT_EYE = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
        self.RIGHT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
        
        # Blink tracking
        self.blink_counter = 0
        self.ear_history = deque(maxlen=15)  # Store last 15 EAR values
        self.consecutive_blinks = 0
        self.last_blink_type = None
        
        # Blink types
        self.single_blink_frames = 3     # Frames for single blink
        self.double_blink_frames = 8     # Frames for double blink
        self.long_blink_frames = 15      # Frames for long blink
        
        print("Advanced Blink Scroller initialized!")
        print("Controls:")
        print("- Single blink: Scroll down")
        print("- Double blink: Scroll up")
        print("- Long blink: Page down")
        print("- Press 't' to adjust threshold")
        print("- Press 'q' to quit")
    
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
    
    def detect_blink_sequence(self, left_ear, right_ear):
        """Detect different types of blinks"""
        # Use average EAR of both eyes
        avg_ear = (left_ear + right_ear) / 2.0
        
        # Add to history
        self.ear_history.append(avg_ear)
        
        # Need at least 5 frames to detect blink patterns
        if len(self.ear_history) < 5:
            return None
        
        # Check if current EAR is below threshold (eye closed)
        if avg_ear < self.blink_threshold:
            # Count consecutive frames below threshold
            closed_frames = 0
            for i in range(len(self.ear_history) - 1, -1, -1):
                if self.ear_history[i] < self.blink_threshold:
                    closed_frames += 1
                else:
                    break
            
            # Check if this is the start of a new blink sequence
            if closed_frames == 1 and len(self.ear_history) >= 2:
                if self.ear_history[-2] > self.blink_threshold:
                    # New blink started
                    self.consecutive_blinks += 1
                    return "blink_start"
        
        # Check if eyes are open again
        elif avg_ear > self.blink_threshold:
            if len(self.ear_history) >= 2 and self.ear_history[-2] < self.blink_threshold:
                # Blink ended, determine type
                return self.determine_blink_type()
        
        return None
    
    def determine_blink_type(self):
        """Determine the type of blink based on duration and pattern"""
        # Count consecutive closed frames
        closed_frames = 0
        for i in range(len(self.ear_history) - 1, -1, -1):
            if self.ear_history[i] < self.blink_threshold:
                closed_frames += 1
            else:
                break
        
        # Determine blink type
        if closed_frames <= self.single_blink_frames:
            if self.consecutive_blinks == 1:
                return "single_blink"
            elif self.consecutive_blinks == 2:
                return "double_blink"
        elif closed_frames >= self.long_blink_frames:
            return "long_blink"
        
        # Reset if no valid pattern
        self.consecutive_blinks = 0
        return None
    
    def execute_blink_action(self, blink_type):
        """Execute the appropriate action based on blink type"""
        current_time = time.time()
        if current_time - self.last_blink_time > self.blink_cooldown:
            if blink_type == "single_blink":
                pyautogui.scroll(-self.scroll_amount)
                print("Single blink - Scrolled down")
            elif blink_type == "double_blink":
                pyautogui.scroll(self.scroll_amount)
                print("Double blink - Scrolled up")
            elif blink_type == "long_blink":
                pyautogui.scroll(-self.scroll_amount * 10)
                print("Long blink - Page down")
            
            self.last_blink_time = current_time
            self.blink_counter += 1
            self.consecutive_blinks = 0
            return True
        
        return False
    
    def adjust_threshold(self):
        """Adjust blink threshold based on current EAR values"""
        if len(self.ear_history) > 5:
            recent_ears = list(self.ear_history)[-5:]
            avg_ear = np.mean(recent_ears)
            self.blink_threshold = avg_ear * 0.8  # 80% of average
            print(f"Threshold adjusted to: {self.blink_threshold:.3f}")
    
    def draw_eye_tracking(self, frame, landmarks, left_ear, right_ear, blink_status=None):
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
            if blink_status:
                cv2.polylines(frame, [eye_points], True, (0, 0, 255), 2)  # Red when blinking
            else:
                cv2.polylines(frame, [eye_points], True, (0, 255, 255), 1)  # Yellow when open
        
        # Draw EAR values
        cv2.putText(frame, f"Left EAR: {left_ear:.3f}", 
                   (10, frame.shape[0] - 120), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(frame, f"Right EAR: {right_ear:.3f}", 
                   (10, frame.shape[0] - 100), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Draw threshold line
        cv2.putText(frame, f"Threshold: {self.blink_threshold:.3f}", 
                   (10, frame.shape[0] - 80), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Draw blink counter
        cv2.putText(frame, f"Blinks: {self.blink_counter}", 
                   (10, frame.shape[0] - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        # Draw consecutive blinks
        cv2.putText(frame, f"Consecutive: {self.consecutive_blinks}", 
                   (10, frame.shape[0] - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Draw blink status
        if blink_status:
            cv2.putText(frame, f"BLINKING: {blink_status}", 
                       (10, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    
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
                
                blink_status = None
                
                if results.multi_face_landmarks:
                    for face_landmarks in results.multi_face_landmarks:
                        # Get eye points
                        left_eye_points = self.get_eye_points(face_landmarks, self.LEFT_EYE)
                        right_eye_points = self.get_eye_points(face_landmarks, self.RIGHT_EYE)
                        
                        # Calculate EAR for both eyes
                        left_ear = self.calculate_ear(left_eye_points)
                        right_ear = self.calculate_ear(right_eye_points)
                        
                        # Detect blink sequence
                        blink_result = self.detect_blink_sequence(left_ear, right_ear)
                        
                        if blink_result:
                            if blink_result in ["single_blink", "double_blink", "long_blink"]:
                                self.execute_blink_action(blink_result)
                                blink_status = blink_result
                            elif blink_result == "blink_start":
                                blink_status = "blinking"
                        
                        # Draw eye tracking
                        self.draw_eye_tracking(frame, face_landmarks, left_ear, right_ear, blink_status)
                
                # Add instructions to frame
                cv2.putText(frame, "Single blink: Scroll down", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                cv2.putText(frame, "Double blink: Scroll up", 
                           (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                cv2.putText(frame, "Long blink: Page down", 
                           (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                cv2.putText(frame, "Press 't' to adjust threshold, 'q' to quit", 
                           (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                
                # Display frame
                cv2.imshow('Advanced Blink Scroller', frame)
                
                # Check for key presses
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('t'):
                    self.adjust_threshold()
                    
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
    
    scroller = AdvancedBlinkScroller()
    scroller.run() 