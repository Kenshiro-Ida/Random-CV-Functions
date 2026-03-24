import cv2
import mediapipe as mp
import numpy as np
import pyautogui
import time
from collections import deque

class AdvancedHeadScroller:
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
        
        # Head pose detection parameters
        self.movement_threshold = 0.02    # Threshold for movement detection
        self.scroll_cooldown = 0.2        # Cooldown between scrolls (seconds)
        self.last_scroll_time = 0
        
        # Scroll parameters
        self.scroll_amount = 3  # Pixels to scroll
        
        # 3D model points for head pose estimation
        self.model_points = np.array([
            (0.0, 0.0, 0.0),             # Nose tip
            (0.0, -330.0, -65.0),        # Chin
            (-225.0, 170.0, -135.0),     # Left eye left corner
            (225.0, 170.0, -135.0),      # Right eye right corner
            (-150.0, -150.0, -125.0),    # Left mouth corner
            (150.0, -150.0, -125.0)      # Right mouth corner
        ])
        
        # Head movement tracking
        self.head_pose_history = deque(maxlen=15)  # Store last 15 head poses
        self.movement_detection_frames = 8  # Number of frames to detect movement
        
        # Calibration
        self.calibration_points = []
        self.is_calibrated = False
        self.neutral_pose = None
        
        print("Advanced Head Scroller initialized!")
        print("Controls:")
        print("- Tilt head up: Scroll down")
        print("- Tilt head down: Scroll up")
        print("- Turn head right: Page down")
        print("- Turn head left: Page up")
        print("- Press 'c' to calibrate")
        print("- Press 'q' to quit")
    
    def get_face_landmarks_3d(self, landmarks):
        """Get 3D face landmarks for pose estimation"""
        # 2D image points
        image_points = np.array([
            landmarks.landmark[1],   # Nose tip
            landmarks.landmark[152], # Chin
            landmarks.landmark[226], # Left eye left corner
            landmarks.landmark[446], # Right eye right corner
            landmarks.landmark[57],  # Left mouth corner
            landmarks.landmark[287]  # Right mouth corner
        ], dtype="double")
        
        return image_points
    
    def estimate_head_pose(self, landmarks, frame_shape):
        """Estimate 3D head pose using solvePnP"""
        h, w, _ = frame_shape
        
        # Get 2D image points
        image_points = self.get_face_landmarks_3d(landmarks)
        
        # Convert to pixel coordinates
        image_points_px = np.array([
            [int(point.x * w), int(point.y * h)] for point in image_points
        ], dtype="double")
        
        # Camera matrix (assuming standard webcam)
        focal_length = w
        camera_matrix = np.array([
            [focal_length, 0, w/2],
            [0, focal_length, h/2],
            [0, 0, 1]
        ], dtype="double")
        
        # Distortion coefficients (assuming no distortion)
        dist_coeffs = np.zeros((4, 1))
        
        # Solve PnP to get rotation and translation vectors
        success, rotation_vec, translation_vec = cv2.solvePnP(
            self.model_points, image_points_px, camera_matrix, dist_coeffs
        )
        
        if success:
            # Convert rotation vector to rotation matrix
            rotation_mat, _ = cv2.Rodrigues(rotation_vec)
            
            # Extract Euler angles
            euler_angles = self.rotation_matrix_to_euler_angles(rotation_mat)
            
            return euler_angles, rotation_vec, translation_vec
        
        return None, None, None
    
    def rotation_matrix_to_euler_angles(self, R):
        """Convert rotation matrix to Euler angles (pitch, yaw, roll)"""
        sy = np.sqrt(R[0, 0] * R[0, 0] + R[1, 0] * R[1, 0])
        
        singular = sy < 1e-6
        
        if not singular:
            x = np.arctan2(R[2, 1], R[2, 2])
            y = np.arctan2(-R[2, 0], sy)
            z = np.arctan2(R[1, 0], R[0, 0])
        else:
            x = np.arctan2(-R[1, 2], R[1, 1])
            y = np.arctan2(-R[2, 0], sy)
            z = 0
        
        return np.array([x, y, z]) * 180 / np.pi
    
    def calibrate_head_pose(self, euler_angles):
        """Calibrate the neutral head pose"""
        if len(self.calibration_points) < 10:
            self.calibration_points.append(euler_angles)
            return False
        
        # Calculate average neutral pose
        self.neutral_pose = np.mean(self.calibration_points, axis=0)
        self.is_calibrated = True
        print("Calibration complete!")
        return True
    
    def detect_head_movement(self, current_euler_angles):
        """Detect head movement direction using 3D pose"""
        if not self.is_calibrated or current_euler_angles is None:
            return None
        
        # Calculate relative movement from neutral pose
        relative_angles = current_euler_angles - self.neutral_pose
        
        # Add to history
        self.head_pose_history.append(relative_angles)
        
        if len(self.head_pose_history) < self.movement_detection_frames:
            return None
        
        # Get recent pose changes
        recent_poses = list(self.head_pose_history)[-self.movement_detection_frames:]
        
        # Calculate movement trends for each axis
        pitch_trend = np.polyfit(range(len(recent_poses)), [pose[0] for pose in recent_poses], 1)[0]
        yaw_trend = np.polyfit(range(len(recent_poses)), [pose[1] for pose in recent_poses], 1)[0]
        roll_trend = np.polyfit(range(len(recent_poses)), [pose[2] for pose in recent_poses], 1)[0]
        
        # Determine primary movement direction
        trends = [abs(pitch_trend), abs(yaw_trend), abs(roll_trend)]
        max_trend_idx = np.argmax(trends)
        
        if trends[max_trend_idx] > self.movement_threshold:
            if max_trend_idx == 0:  # Pitch (up/down)
                if pitch_trend > 0:
                    return "tilt_up"
                else:
                    return "tilt_down"
            elif max_trend_idx == 1:  # Yaw (left/right)
                if yaw_trend > 0:
                    return "turn_right"
                else:
                    return "turn_left"
            elif max_trend_idx == 2:  # Roll (tilt)
                if roll_trend > 0:
                    return "roll_right"
                else:
                    return "roll_left"
        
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
                pyautogui.scroll(-self.scroll_amount * 5)  # Page down
                print("Head turned right - Page down")
            elif movement_direction == "turn_left":
                pyautogui.scroll(self.scroll_amount * 5)   # Page up
                print("Head turned left - Page up")
            elif movement_direction == "roll_right":
                pyautogui.scroll(-self.scroll_amount * 2)  # Medium scroll
                print("Head rolled right - Medium scroll down")
            elif movement_direction == "roll_left":
                pyautogui.scroll(self.scroll_amount * 2)   # Medium scroll
                print("Head rolled left - Medium scroll up")
            
            self.last_scroll_time = current_time
            return True
        
        return False
    
    def draw_head_pose(self, frame, landmarks, euler_angles, movement_direction=None):
        """Draw 3D head pose visualization"""
        h, w, _ = frame.shape
        
        # Draw face mesh
        self.mp_draw.draw_landmarks(
            frame, 
            landmarks, 
            self.mp_face_mesh.FACEMESH_CONTOURS,
            self.mp_draw.DrawingSpec(color=(255, 0, 0), thickness=1, circle_radius=1),
            self.mp_draw.DrawingSpec(color=(0, 255, 0), thickness=1)
        )
        
        # Draw pose information
        if euler_angles is not None:
            cv2.putText(frame, f"Pitch: {euler_angles[0]:.1f}°", 
                       (10, frame.shape[0] - 120), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(frame, f"Yaw: {euler_angles[1]:.1f}°", 
                       (10, frame.shape[0] - 100), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(frame, f"Roll: {euler_angles[2]:.1f}°", 
                       (10, frame.shape[0] - 80), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Draw movement status
        if movement_direction:
            cv2.putText(frame, f"Movement: {movement_direction.replace('_', ' ').title()}", 
                       (10, frame.shape[0] - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, "SCROLLING!", 
                       (10, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # Draw calibration status
        if not self.is_calibrated:
            cv2.putText(frame, f"Calibrating... ({len(self.calibration_points)}/10)", 
                       (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        else:
            cv2.putText(frame, "Calibrated", 
                       (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    
    def run(self):
        """Main loop for advanced head pose detection and scrolling"""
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
                        # Estimate 3D head pose
                        euler_angles, rotation_vec, translation_vec = self.estimate_head_pose(
                            face_landmarks, frame.shape
                        )
                        
                        if euler_angles is not None:
                            # Calibrate if needed
                            if not self.is_calibrated:
                                if self.calibrate_head_pose(euler_angles):
                                    self.calibration_points = []
                            
                            # Detect head movement
                            movement_direction = self.detect_head_movement(euler_angles)
                            
                            if movement_direction:
                                movement_detected = self.execute_scroll_action(movement_direction)
                                current_movement = movement_direction
                        
                        # Draw head pose
                        self.draw_head_pose(frame, face_landmarks, euler_angles, current_movement)
                
                # Add instructions to frame
                cv2.putText(frame, "Tilt head up/down to scroll", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                cv2.putText(frame, "Turn head left/right for page scroll", 
                           (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                cv2.putText(frame, "Roll head for medium scroll", 
                           (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                cv2.putText(frame, "Press 'c' to calibrate, 'q' to quit", 
                           (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                
                # Display frame
                cv2.imshow('Advanced Head Scroller', frame)
                
                # Check for key presses
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('c'):
                    # Reset calibration
                    self.calibration_points = []
                    self.is_calibrated = False
                    self.neutral_pose = None
                    print("Calibration reset. Look straight ahead...")
                    
        except KeyboardInterrupt:
            print("\nStopping head pose detection...")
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
    
    scroller = AdvancedHeadScroller()
    scroller.run() 