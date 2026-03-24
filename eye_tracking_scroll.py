import cv2
import mediapipe as mp
import numpy as np
import pyautogui
import time
from collections import deque

class EyeTrackingScroller:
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
        
        # Eye tracking parameters
        self.eye_movement_threshold = 0.02  # Threshold for detecting eye movement
        self.scroll_cooldown = 0.5          # Cooldown between scrolls (seconds)
        self.last_scroll_time = 0
        
        # Scroll parameters
        self.scroll_amount = 5  # Pixels to scroll
        
        # Eye landmarks indices (MediaPipe Face Mesh)
        self.LEFT_EYE = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
        self.RIGHT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
        
        # Eye movement tracking
        self.eye_position_history = deque(maxlen=10)  # Store last 10 eye positions
        self.movement_detection_frames = 5  # Number of frames to detect movement
        
        # Screen dimensions
        self.screen_width, self.screen_height = pyautogui.size()
        
        print("Eye Tracking Scroller initialized!")
        print("Look from bottom to top of the screen to scroll down")
        print("Press 'q' to quit")
    
    def get_eye_center(self, landmarks, eye_indices):
        """Calculate the center point of an eye"""
        eye_points = []
        for idx in eye_indices:
            point = landmarks.landmark[idx]
            eye_points.append([point.x, point.y])
        
        eye_points = np.array(eye_points)
        center = np.mean(eye_points, axis=0)
        return center
    
    def detect_vertical_eye_movement(self, current_eye_center):
        """Detect if there's a vertical eye movement from bottom to top"""
        if len(self.eye_position_history) < self.movement_detection_frames:
            self.eye_position_history.append(current_eye_center)
            return False
        
        # Get recent eye positions
        recent_positions = list(self.eye_position_history)[-self.movement_detection_frames:]
        
        # Calculate vertical movement
        y_positions = [pos[1] for pos in recent_positions]
        
        # Check if movement is from bottom to top (y decreases)
        if len(y_positions) >= 3:
            # Calculate the trend (negative slope means moving up)
            slope = np.polyfit(range(len(y_positions)), y_positions, 1)[0]
            
            # Check if movement is significant and upward
            y_range = max(y_positions) - min(y_positions)
            
            if slope < -self.eye_movement_threshold and y_range > self.eye_movement_threshold:
                return True
        
        return False
    
    def scroll_down(self):
        """Perform scroll down action"""
        current_time = time.time()
        if current_time - self.last_scroll_time > self.scroll_cooldown:
            pyautogui.scroll(-self.scroll_amount)
            self.last_scroll_time = current_time
            print("Scrolled down")
    
    def draw_eye_tracking(self, frame, landmarks, eye_center):
        """Draw eye tracking visualization"""
        h, w, _ = frame.shape
        
        # Convert eye center to pixel coordinates
        eye_pixel = (int(eye_center[0] * w), int(eye_center[1] * h))
        
        # Draw eye center
        cv2.circle(frame, eye_pixel, 5, (0, 255, 0), -1)
        cv2.circle(frame, eye_pixel, 10, (0, 255, 0), 2)
        
        # Draw eye movement path
        if len(self.eye_position_history) > 1:
            points = []
            for pos in self.eye_position_history:
                pixel_pos = (int(pos[0] * w), int(pos[1] * h))
                points.append(pixel_pos)
            
            # Draw path
            for i in range(1, len(points)):
                cv2.line(frame, points[i-1], points[i], (255, 0, 0), 2)
        
        # Draw eye landmarks
        for eye_indices in [self.LEFT_EYE, self.RIGHT_EYE]:
            eye_points = []
            for idx in eye_indices:
                point = landmarks.landmark[idx]
                pixel_point = (int(point.x * w), int(point.y * h))
                eye_points.append(pixel_point)
            
            # Draw eye outline
            eye_points = np.array(eye_points, np.int32)
            cv2.polylines(frame, [eye_points], True, (0, 255, 255), 1)
    
    def run(self):
        """Main loop for eye tracking and scrolling"""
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
                
                if results.multi_face_landmarks:
                    for face_landmarks in results.multi_face_landmarks:
                        # Get eye centers
                        left_eye_center = self.get_eye_center(face_landmarks, self.LEFT_EYE)
                        right_eye_center = self.get_eye_center(face_landmarks, self.RIGHT_EYE)
                        
                        # Use average of both eyes
                        eye_center = (left_eye_center + right_eye_center) / 2
                        
                        # Draw eye tracking
                        self.draw_eye_tracking(frame, face_landmarks, eye_center)
                        
                        # Detect vertical eye movement
                        if self.detect_vertical_eye_movement(eye_center):
                            self.scroll_down()
                            # Highlight when scrolling
                            cv2.putText(frame, "SCROLLING DOWN", 
                                       (10, frame.shape[0] - 20), 
                                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                        
                        # Update eye position history
                        self.eye_position_history.append(eye_center)
                
                # Add instructions to frame
                cv2.putText(frame, "Look from bottom to top to scroll down", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(frame, "Press 'q' to quit", 
                           (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                # Show eye position info
                if len(self.eye_position_history) > 0:
                    current_y = self.eye_position_history[-1][1]
                    cv2.putText(frame, f"Eye Y: {current_y:.3f}", 
                               (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                
                # Display frame
                cv2.imshow('Eye Tracking Scroller', frame)
                
                # Check for quit
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                    
        except KeyboardInterrupt:
            print("\nStopping eye tracking...")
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
    
    scroller = EyeTrackingScroller()
    scroller.run() 