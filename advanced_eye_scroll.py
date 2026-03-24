import cv2
import mediapipe as mp
import numpy as np
import pyautogui
import time
from collections import deque
import math

class AdvancedEyeTrackingScroller:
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
        self.eye_movement_threshold = 0.015  # Threshold for detecting eye movement
        self.scroll_cooldown = 0.3           # Cooldown between scrolls (seconds)
        self.last_scroll_time = 0
        
        # Scroll parameters
        self.scroll_amount = 3  # Pixels to scroll
        
        # Eye landmarks indices (MediaPipe Face Mesh)
        self.LEFT_EYE = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
        self.RIGHT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
        
        # Eye movement tracking
        self.eye_position_history = deque(maxlen=15)  # Store last 15 eye positions
        self.movement_detection_frames = 8  # Number of frames to detect movement
        
        # Screen dimensions
        self.screen_width, self.screen_height = pyautogui.size()
        
        # Calibration
        self.calibration_points = []
        self.is_calibrated = False
        self.calibration_center = None
        
        # Movement detection
        self.last_movement_direction = None
        self.movement_confidence = 0
        
        print("Advanced Eye Tracking Scroller initialized!")
        print("Controls:")
        print("- Look from bottom to top: Scroll down")
        print("- Look from top to bottom: Scroll up")
        print("- Look from left to right: Page down")
        print("- Look from right to left: Page up")
        print("- Press 'c' to calibrate")
        print("- Press 'q' to quit")
    
    def get_eye_center(self, landmarks, eye_indices):
        """Calculate the center point of an eye"""
        eye_points = []
        for idx in eye_indices:
            point = landmarks.landmark[idx]
            eye_points.append([point.x, point.y])
        
        eye_points = np.array(eye_points)
        center = np.mean(eye_points, axis=0)
        return center
    
    def calibrate_eye_position(self, eye_center):
        """Calibrate the center eye position"""
        if len(self.calibration_points) < 10:
            self.calibration_points.append(eye_center)
            return False
        
        # Calculate average center position
        self.calibration_center = np.mean(self.calibration_points, axis=0)
        self.is_calibrated = True
        print("Calibration complete!")
        return True
    
    def detect_eye_movement(self, current_eye_center):
        """Detect eye movement direction and magnitude"""
        if len(self.eye_position_history) < self.movement_detection_frames:
            self.eye_position_history.append(current_eye_center)
            return None, 0
        
        # Get recent eye positions
        recent_positions = list(self.eye_position_history)[-self.movement_detection_frames:]
        
        # Calculate movement in both directions
        x_positions = [pos[0] for pos in recent_positions]
        y_positions = [pos[1] for pos in recent_positions]
        
        if len(x_positions) >= 5:
            # Calculate trends
            x_slope = np.polyfit(range(len(x_positions)), x_positions, 1)[0]
            y_slope = np.polyfit(range(len(y_positions)), y_positions, 1)[0]
            
            # Calculate movement magnitude
            x_range = max(x_positions) - min(x_positions)
            y_range = max(y_positions) - min(y_positions)
            
            # Determine primary movement direction
            if abs(y_slope) > abs(x_slope) and y_range > self.eye_movement_threshold:
                # Vertical movement
                if y_slope < -self.eye_movement_threshold:
                    return "up", y_range
                elif y_slope > self.eye_movement_threshold:
                    return "down", y_range
            elif abs(x_slope) > abs(y_slope) and x_range > self.eye_movement_threshold:
                # Horizontal movement
                if x_slope > self.eye_movement_threshold:
                    return "right", x_range
                elif x_slope < -self.eye_movement_threshold:
                    return "left", x_range
        
        return None, 0
    
    def execute_scroll_action(self, direction, magnitude):
        """Execute the appropriate scroll action based on eye movement"""
        current_time = time.time()
        if current_time - self.last_scroll_time > self.scroll_cooldown:
            if direction == "up":
                pyautogui.scroll(-self.scroll_amount)
                print("Scrolled down")
            elif direction == "down":
                pyautogui.scroll(self.scroll_amount)
                print("Scrolled up")
            elif direction == "right":
                pyautogui.scroll(-self.scroll_amount * 5)  # Page down
                print("Page down")
            elif direction == "left":
                pyautogui.scroll(self.scroll_amount * 5)   # Page up
                print("Page up")
            
            self.last_scroll_time = current_time
            return True
        
        return False
    
    def draw_eye_tracking(self, frame, landmarks, eye_center, movement_direction=None):
        """Draw eye tracking visualization"""
        h, w, _ = frame.shape
        
        # Convert eye center to pixel coordinates
        eye_pixel = (int(eye_center[0] * w), int(eye_center[1] * h))
        
        # Draw eye center with different colors based on movement
        if movement_direction:
            color = (0, 255, 0)  # Green for movement detected
            cv2.circle(frame, eye_pixel, 8, color, -1)
            cv2.circle(frame, eye_pixel, 15, color, 3)
        else:
            color = (255, 255, 255)  # White for no movement
            cv2.circle(frame, eye_pixel, 5, color, -1)
            cv2.circle(frame, eye_pixel, 10, color, 2)
        
        # Draw eye movement path
        if len(self.eye_position_history) > 1:
            points = []
            for pos in self.eye_position_history:
                pixel_pos = (int(pos[0] * w), int(pos[1] * h))
                points.append(pixel_pos)
            
            # Draw path with gradient
            for i in range(1, len(points)):
                alpha = i / len(points)
                color_intensity = int(255 * alpha)
                cv2.line(frame, points[i-1], points[i], (color_intensity, 0, 255), 2)
        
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
        
        # Draw calibration center if available
        if self.calibration_center is not None:
            cal_pixel = (int(self.calibration_center[0] * w), int(self.calibration_center[1] * h))
            cv2.circle(frame, cal_pixel, 3, (255, 0, 0), -1)
            cv2.circle(frame, cal_pixel, 8, (255, 0, 0), 1)
    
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
                
                movement_detected = False
                current_movement = None
                
                if results.multi_face_landmarks:
                    for face_landmarks in results.multi_face_landmarks:
                        # Get eye centers
                        left_eye_center = self.get_eye_center(face_landmarks, self.LEFT_EYE)
                        right_eye_center = self.get_eye_center(face_landmarks, self.RIGHT_EYE)
                        
                        # Use average of both eyes
                        eye_center = (left_eye_center + right_eye_center) / 2
                        
                        # Calibrate if needed
                        if not self.is_calibrated:
                            if self.calibrate_eye_position(eye_center):
                                self.calibration_points = []  # Clear for next calibration
                        
                        # Detect eye movement
                        movement_direction, magnitude = self.detect_eye_movement(eye_center)
                        
                        if movement_direction:
                            movement_detected = self.execute_scroll_action(movement_direction, magnitude)
                            current_movement = movement_direction
                        
                        # Draw eye tracking
                        self.draw_eye_tracking(frame, face_landmarks, eye_center, current_movement)
                        
                        # Update eye position history
                        self.eye_position_history.append(eye_center)
                
                # Add instructions to frame
                cv2.putText(frame, "Look up/down/left/right to scroll", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                cv2.putText(frame, "Press 'c' to calibrate, 'q' to quit", 
                           (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                
                # Show status information
                if len(self.eye_position_history) > 0:
                    current_y = self.eye_position_history[-1][1]
                    current_x = self.eye_position_history[-1][0]
                    cv2.putText(frame, f"Eye X: {current_x:.3f} Y: {current_y:.3f}", 
                               (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                
                # Show movement status
                if current_movement:
                    cv2.putText(frame, f"Movement: {current_movement.upper()}", 
                               (10, frame.shape[0] - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                    if movement_detected:
                        cv2.putText(frame, "SCROLLING!", 
                                   (10, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                
                # Show calibration status
                if not self.is_calibrated:
                    cv2.putText(frame, f"Calibrating... ({len(self.calibration_points)}/10)", 
                               (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                else:
                    cv2.putText(frame, "Calibrated", 
                               (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                
                # Display frame
                cv2.imshow('Advanced Eye Tracking Scroller', frame)
                
                # Check for key presses
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('c'):
                    # Reset calibration
                    self.calibration_points = []
                    self.is_calibrated = False
                    self.calibration_center = None
                    print("Calibration reset. Look at the center of the screen...")
                    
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
    
    scroller = AdvancedEyeTrackingScroller()
    scroller.run() 