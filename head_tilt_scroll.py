import cv2
import mediapipe as mp
import numpy as np
import pyautogui
import time
from collections import deque

class HeadTiltScroller:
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
        
        # Head tilt detection parameters
        self.tilt_threshold = 15.0      # Degrees threshold for tilt detection
        self.scroll_cooldown = 0.3      # Cooldown between scrolls (seconds)
        self.last_scroll_time = 0
        
        # Scroll parameters
        self.scroll_amount = 5  # Pixels to scroll
        
        # Head landmarks indices (MediaPipe Face Mesh)
        self.NOSE = 1
        self.LEFT_EYE = 33
        self.RIGHT_EYE = 263
        self.LEFT_EAR = 234
        self.RIGHT_EAR = 454
        self.LEFT_CHEEK = 123
        self.RIGHT_CHEEK = 352
        
        # Head movement tracking
        self.head_angle_history = deque(maxlen=10)  # Store last 10 head angles
        self.movement_detection_frames = 5  # Number of frames to detect movement
        
        print("Head Tilt Scroller initialized!")
        print("Tilt your head up/down to scroll")
        print("Press 'q' to quit")
    
    def get_head_landmarks(self, landmarks):
        """Get key head landmark points"""
        h, w, _ = self.cap.read()[1].shape if self.cap.isOpened() else (480, 640, 3)
        
        points = {}
        for name, idx in [('nose', self.NOSE), ('left_eye', self.LEFT_EYE), 
                         ('right_eye', self.RIGHT_EYE), ('left_ear', self.LEFT_EAR),
                         ('right_ear', self.RIGHT_EAR), ('left_cheek', self.LEFT_CHEEK),
                         ('right_cheek', self.RIGHT_CHEEK)]:
            point = landmarks.landmark[idx]
            points[name] = (int(point.x * w), int(point.y * h))
        
        return points
    
    def calculate_head_angles(self, landmarks):
        """Calculate head rotation and tilt angles"""
        points = self.get_head_landmarks(landmarks)
        
        # Calculate head tilt (up/down) using eye positions relative to nose
        left_eye = points['left_eye']
        right_eye = points['right_eye']
        nose = points['nose']
        
        # Calculate vertical tilt angle
        eye_center_y = (left_eye[1] + right_eye[1]) / 2
        nose_y = nose[1]
        
        # Calculate horizontal rotation angle
        eye_center_x = (left_eye[0] + right_eye[0]) / 2
        nose_x = nose[0]
        
        # Calculate angles
        tilt_angle = np.arctan2(nose_y - eye_center_y, abs(left_eye[0] - right_eye[0])) * 180 / np.pi
        rotation_angle = np.arctan2(nose_x - eye_center_x, abs(left_eye[1] - right_eye[1])) * 180 / np.pi
        
        return tilt_angle, rotation_angle
    
    def detect_head_movement(self, current_tilt, current_rotation):
        """Detect head movement direction"""
        if len(self.head_angle_history) < self.movement_detection_frames:
            self.head_angle_history.append((current_tilt, current_rotation))
            return None
        
        # Get recent head angles
        recent_tilts = [angle[0] for angle in list(self.head_angle_history)[-self.movement_detection_frames:]]
        recent_rotations = [angle[1] for angle in list(self.head_angle_history)[-self.movement_detection_frames:]]
        
        # Calculate movement trends
        if len(recent_tilts) >= 3:
            tilt_trend = np.polyfit(range(len(recent_tilts)), recent_tilts, 1)[0]
            rotation_trend = np.polyfit(range(len(recent_rotations)), recent_rotations, 1)[0]
            
            # Determine primary movement direction
            if abs(tilt_trend) > abs(rotation_trend) and abs(tilt_trend) > 2.0:
                # Vertical tilt movement
                if tilt_trend > 0:  # Head tilting up
                    return "tilt_up"
                else:  # Head tilting down
                    return "tilt_down"
            elif abs(rotation_trend) > abs(tilt_trend) and abs(rotation_trend) > 2.0:
                # Horizontal rotation movement
                if rotation_trend > 0:  # Head turning right
                    return "turn_right"
                else:  # Head turning left
                    return "turn_left"
        
        return None
    
    def execute_scroll_action(self, movement_direction):
        """Execute the appropriate scroll action based on head movement"""
        current_time = time.time()
        if current_time - self.last_scroll_time > self.scroll_cooldown:
            if movement_direction == "tilt_up":
                pyautogui.scroll(-self.scroll_amount)
                print("Head tilted up - Scrolled down")
            elif movement_direction == "tilt_down":
                pyautogui.scroll(self.scroll_amount)
                print("Head tilted down - Scrolled up")
            elif movement_direction == "turn_right":
                pyautogui.scroll(-self.scroll_amount * 3)  # Page down
                print("Head turned right - Page down")
            elif movement_direction == "turn_left":
                pyautogui.scroll(self.scroll_amount * 3)   # Page up
                print("Head turned left - Page up")
            
            self.last_scroll_time = current_time
            return True
        
        return False
    
    def draw_head_tracking(self, frame, landmarks, tilt_angle, rotation_angle, movement_direction=None):
        """Draw head tracking visualization"""
        h, w, _ = frame.shape
        
        # Get head landmarks
        points = self.get_head_landmarks(landmarks)
        
        # Draw head outline
        head_points = [
            points['left_ear'], points['left_eye'], points['nose'],
            points['right_eye'], points['right_ear']
        ]
        head_points = np.array(head_points, np.int32)
        
        # Draw head outline with different colors based on movement
        if movement_direction:
            cv2.polylines(frame, [head_points], True, (0, 255, 0), 3)  # Green when moving
        else:
            cv2.polylines(frame, [head_points], True, (255, 255, 255), 2)  # White when still
        
        # Draw key points
        for name, point in points.items():
            if movement_direction:
                cv2.circle(frame, point, 5, (0, 255, 0), -1)  # Green when moving
            else:
                cv2.circle(frame, point, 3, (255, 255, 255), -1)  # White when still
        
        # Draw angle information
        cv2.putText(frame, f"Tilt: {tilt_angle:.1f}°", 
                   (10, frame.shape[0] - 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(frame, f"Rotation: {rotation_angle:.1f}°", 
                   (10, frame.shape[0] - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Draw movement status
        if movement_direction:
            cv2.putText(frame, f"Movement: {movement_direction.replace('_', ' ').title()}", 
                       (10, frame.shape[0] - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, "SCROLLING!", 
                       (10, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    def run(self):
        """Main loop for head tilt detection and scrolling"""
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
                
                movement_detected = False
                current_movement = None
                
                if results.multi_face_landmarks:
                    for face_landmarks in results.multi_face_landmarks:
                        # Calculate head angles
                        tilt_angle, rotation_angle = self.calculate_head_angles(face_landmarks)
                        
                        # Detect head movement
                        movement_direction = self.detect_head_movement(tilt_angle, rotation_angle)
                        
                        if movement_direction:
                            movement_detected = self.execute_scroll_action(movement_direction)
                            current_movement = movement_direction
                        
                        # Draw head tracking
                        self.draw_head_tracking(frame, face_landmarks, tilt_angle, rotation_angle, current_movement)
                        
                        # Update head angle history
                        self.head_angle_history.append((tilt_angle, rotation_angle))
                
                # Add instructions to frame
                cv2.putText(frame, "Tilt head up/down to scroll", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(frame, "Turn head left/right for page scroll", 
                           (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(frame, "Press 'q' to quit", 
                           (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                # Show threshold information
                cv2.putText(frame, f"Threshold: {self.tilt_threshold}°", 
                           (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                
                # Display frame
                cv2.imshow('Head Tilt Scroller', frame)
                
                # Check for quit
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                    
        except KeyboardInterrupt:
            print("\nStopping head tilt detection...")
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
    
    scroller = HeadTiltScroller()
    scroller.run() 