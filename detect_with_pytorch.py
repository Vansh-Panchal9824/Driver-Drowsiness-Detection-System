"""
Real-time Drowsiness Detection - CNN + Eye Detection
With LOUD ALARM SOUND!
"""

import cv2
import torch
import torch.nn as nn
from torchvision import transforms
import numpy as np
import time
import threading
import os
import pygame  # For better sound

# ============= CONFIGURATION =============
IMG_SIZE = 64
DROWSY_THRESHOLD = 0.6
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
EYE_CLOSED_THRESHOLD = 20
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# =========================================

# ---------- Initialize Pygame Mixer ----------
pygame.mixer.init(frequency=22050, size=-16, channels=2, buffer=512)

# ---------- CNN Model ----------
class DrowsinessCNN(nn.Module):
    def __init__(self):
        super(DrowsinessCNN, self).__init__()
        
        self.conv_layers = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.25),
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.25),
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.25),
            
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.25),
        )
        
        self.fc_layers = nn.Sequential(
            nn.Linear(256 * 4 * 4, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        x = self.conv_layers(x)
        x = x.view(x.size(0), -1)
        x = self.fc_layers(x)
        return x

# ---------- Sound Generator ----------
def generate_alert_sound():
    """Generate a LOUD, ANNOYING alert sound"""
    try:
        import numpy as np
        
        sample_rate = 22050
        duration = 0.3
        frequency = 800
        
        t = np.linspace(0, duration, int(sample_rate * duration))
        sound = np.sign(np.sin(2 * np.pi * frequency * t))
        sound = np.clip(sound * 1.5, -1, 1)
        sound = (sound * 32767).astype(np.int16)
        
        stereo = np.zeros((len(sound), 2), dtype=np.int16)
        stereo[:, 0] = sound
        stereo[:, 1] = sound
        
        return pygame.sndarray.make_sound(stereo)
    except:
        return None

class ImprovedDrowsinessDetector:
    def __init__(self):
        # Load PyTorch model
        self.model = None
        model_path = 'models/saved_models/drowsiness_model.pth'
        
        if os.path.exists(model_path):
            self.model = DrowsinessCNN().to(DEVICE)
            self.model.load_state_dict(torch.load(model_path, map_location=DEVICE))
            self.model.eval()
            print("✅ PyTorch CNN Model loaded successfully!")
        else:
            print("❌ Model not found! Train first: python train_pytorch.py")
        
        # Face and Eye detectors
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        self.eye_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_eye.xml'
        )
        
        # Image transforms
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])
        
        # Statistics
        self.total_frames = 0
        self.drowsy_frames = 0
        self.eye_closed_frames = 0
        self.alert_triggers = 0
        self.last_alert_time = 0
        self.start_time = time.time()
        
        self.fps = 0
        self.fps_start_time = time.time()
        self.fps_frame_count = 0
        
        # Generate alert sound
        self.alert_sound = generate_alert_sound()
        print("🔊 LOUD ALARM SOUND READY!")
    
    def play_loud_alarm(self):
        """Play LOUD alarm sound continuously"""
        def alarm_thread():
            if self.alert_sound:
                for i in range(5):
                    self.alert_sound.play(loops=0, maxtime=0)
                    time.sleep(0.5)
                    self.alert_sound.set_volume(1.0)
            else:
                import winsound
                for i in range(5):
                    winsound.Beep(800, 400)
                    time.sleep(0.2)
                winsound.Beep(600, 500)
                time.sleep(0.2)
                winsound.Beep(800, 400)
        
        threading.Thread(target=alarm_thread, daemon=True).start()
    
    def preprocess_face(self, face):
        rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        tensor = self.transform(rgb)
        input_batch = tensor.unsqueeze(0).to(DEVICE)
        return input_batch
    
    def predict_cnn(self, face):
        if self.model is None:
            return None, None
        
        with torch.no_grad():
            input_tensor = self.preprocess_face(face)
            output = self.model(input_tensor)
            confidence = output.item()
        
        if confidence >= DROWSY_THRESHOLD:
            return "DROWSY", confidence
        else:
            return "ALERT", 1 - confidence
    
    def detect_eyes(self, face_roi):
        gray_face = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
        eyes = self.eye_cascade.detectMultiScale(gray_face, 1.1, 10)
        return eyes
    
    def calculate_drowsy_percentage(self):
        if self.total_frames == 0:
            return 0
        return (self.drowsy_frames / self.total_frames) * 100
    
    def get_runtime(self):
        return time.time() - self.start_time
    
    def draw_info_panel(self, frame, status, confidence, eyes_detected):
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (420, 250), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)
        
        y = 40
        
        cv2.putText(frame, "🔥 DROWSINESS DETECTOR", (20, y), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        
        if status == "DROWSY":
            cv2.putText(frame, f"STATUS: {status}", (20, y+35), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        else:
            cv2.putText(frame, f"STATUS: {status}", (20, y+35), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        eye_text = "Eyes: OPEN" if eyes_detected else "Eyes: CLOSED"
        eye_color = (0, 255, 0) if eyes_detected else (0, 0, 255)
        cv2.putText(frame, eye_text, (20, y+65), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, eye_color, 2)
        
        cv2.putText(frame, f"CNN Confidence: {confidence*100:.0f}%", (20, y+95), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        cv2.putText(frame, f"Closed frames: {self.eye_closed_frames}/{EYE_CLOSED_THRESHOLD}", 
                   (20, y+125), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        cv2.putText(frame, f"Drowsy: {self.calculate_drowsy_percentage():.1f}%", (20, y+155), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        cv2.putText(frame, f"Alerts: {self.alert_triggers}", (20, y+175), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        cv2.putText(frame, f"Runtime: {self.get_runtime():.0f}s", (20, y+195), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        cv2.putText(frame, "LOUD ALARM READY!", (20, y+220), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        return frame
    
    def show_alert(self, frame):
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (frame.shape[1], 140), (0, 0, 255), -1)
        
        line1 = "!! WAKE UP !!"
        text_size1 = cv2.getTextSize(line1, cv2.FONT_HERSHEY_SIMPLEX, 1.5, 3)[0]
        text_x1 = (frame.shape[1] - text_size1[0]) // 2
        cv2.putText(overlay, line1, (text_x1, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)
        
        line2 = "LOUD ALARM PLAYING! PULL OVER!"
        text_size2 = cv2.getTextSize(line2, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
        text_x2 = (frame.shape[1] - text_size2[0]) // 2
        cv2.putText(overlay, line2, (text_x2, 110), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        
        frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)
        return frame
    
    def log_alert(self):
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        with open("drowsiness_log.txt", "a", encoding='utf-8') as f:
            f.write(f"{timestamp} - [ALERT] Drowsiness detected! LOUD ALARM TRIGGERED!\n")
        print(f"\n[{timestamp}] [ALERT] Drowsiness detected! LOUD ALARM!")
        self.play_loud_alarm()
    
    def update_fps(self):
        self.fps_frame_count += 1
        if time.time() - self.fps_start_time >= 1.0:
            self.fps = self.fps_frame_count
            self.fps_frame_count = 0
            self.fps_start_time = time.time()
    
    def run(self):
        print("\n" + "="*50)
        print("   DROWSINESS DETECTION")
        print("   WITH LOUD ALARM")
        print("="*50)
        print("Press 'q' to quit")
        print("Press 's' to toggle stats")
        print("Press 'm' to test sound")
        print("="*50)
        print("\nLOUD ALARM: Will play when drowsy!")
        print("Close your eyes to test!\n")
        
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        
        if not cap.isOpened():
            print("Webcam not accessible!")
            return
        
        print("System ready! Monitoring...\n")
        
        show_stats = True
        alert_active = False
        alert_start_time = 0
        
        status = "ALERT"
        confidence = 1.0
        eyes_detected = True
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            self.update_fps()
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(gray, 1.1, 5)
            
            if len(faces) > 0:
                x, y, w, h = faces[0]
                face = frame[y:y+h, x:x+w]
                
                status, confidence = self.predict_cnn(face)
                if status is None:
                    status = "ALERT"
                    confidence = 1.0
                
                eyes = self.detect_eyes(face)
                
                if len(eyes) >= 2:
                    eyes_detected = True
                    self.eye_closed_frames = 0
                else:
                    eyes_detected = False
                    self.eye_closed_frames += 1
                
                is_drowsy = False
                
                if self.eye_closed_frames >= EYE_CLOSED_THRESHOLD:
                    is_drowsy = True
                
                if status == "DROWSY" and confidence > 0.5:
                    is_drowsy = True
                
                if is_drowsy:
                    rect_color = (0, 0, 255)
                elif not eyes_detected and self.eye_closed_frames > 5:
                    rect_color = (0, 0, 255)
                else:
                    rect_color = (0, 255, 0)
                
                cv2.rectangle(frame, (x, y), (x+w, y+h), rect_color, 3)
                
                for (ex, ey, ew, eh) in eyes:
                    cv2.rectangle(face, (ex, ey), (ex+ew, ey+eh), (255, 255, 0), 1)
                
                if is_drowsy:
                    label = "DROWSY!"
                    label_color = (0, 0, 255)
                elif not eyes_detected:
                    label = "Eyes Closed"
                    label_color = (0, 0, 255)
                else:
                    label = "ALERT"
                    label_color = (0, 255, 0)
                
                cv2.putText(frame, label, (x, y-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, label_color, 2)
                
                self.total_frames += 1
                if is_drowsy:
                    self.drowsy_frames += 1
                
                current_time = time.time()
                if is_drowsy and (current_time - self.last_alert_time) >= 10:
                    self.alert_triggers += 1
                    self.last_alert_time = current_time
                    self.log_alert()
                    alert_active = True
                    alert_start_time = current_time
                
                if alert_active and (current_time - alert_start_time) > 5:
                    alert_active = False
            
            if show_stats:
                frame = self.draw_info_panel(frame, status, confidence, eyes_detected)
            
            if alert_active or (not eyes_detected and self.eye_closed_frames > 10):
                frame = self.show_alert(frame)
                if self.eye_closed_frames > 10:
                    cv2.rectangle(frame, (0, 0), (frame.shape[1], frame.shape[0]), 
                                (0, 0, 255), 5)
            
            cv2.putText(frame, f"FPS: {self.fps}", (frame.shape[1]-80, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            
            cv2.putText(frame, "Press 'q': quit | 's': stats | 'm': test sound", 
                       (10, frame.shape[0]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            cv2.imshow('Drowsiness Detection - LOUD ALARM', frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                show_stats = not show_stats
            elif key == ord('m'):
                print("Testing LOUD alarm sound...")
                self.play_loud_alarm()
        
        cap.release()
        cv2.destroyAllWindows()
        self.print_summary()
    
    def print_summary(self):
        print("\n" + "="*50)
        print("              SESSION SUMMARY")
        print("="*50)
        print(f"  Total frames: {self.total_frames}")
        print(f"  Drowsy frames: {self.drowsy_frames} ({self.calculate_drowsy_percentage():.1f}%)")
        print(f"  Alarm triggers: {self.alert_triggers}")
        print(f"  Duration: {self.get_runtime():.1f}s")
        print("="*50)

def main():
    detector = ImprovedDrowsinessDetector()
    detector.run()

if __name__ == "__main__":
    main()