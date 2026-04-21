import cv2
import mediapipe as mp
import os
import pygame
import numpy as np
from moviepy import VideoFileClip

# Konfigurasi Utama
VIDEO_PATH = "vidio/kucing.mp4" 
AUDIO_PATH = VIDEO_PATH.rsplit('.', 1)[0] + "_audio.mp3"
DEBOUNCE_FRAMES = 10 

def init_audio():
    """Mengekstrak audio dari video (jika belum ada) dan menyiapkan pemutar suara PyGame."""
    if not os.path.exists(AUDIO_PATH):
        try:
            with VideoFileClip(VIDEO_PATH) as vid:
                vid.audio.write_audiofile(AUDIO_PATH, logger=None)
        except Exception as e:
            print(f"Gagal mengekstrak audio: {e}")
    pygame.mixer.init()

def check_hand_open(hand_landmarks):
    """Mengembalikan nilai True jika minimal 3 jari terbuka."""
    tips = [8, 12, 16, 20]
    count = sum(1 for tip in tips if hand_landmarks.landmark[tip].y < hand_landmarks.landmark[tip - 2].y)
    return count >= 3 

def process_background(frame, rgb_frame, segmentation):
    """Menerapkan efek blur tingkat tinggi (Gaussian Blur) pada latar belakang layar."""
    seg_results = segmentation.process(rgb_frame)
    mask = cv2.GaussianBlur(seg_results.segmentation_mask, (7, 7), 0)
    alpha = np.stack((mask,) * 3, axis=-1)
    bg_image = cv2.GaussianBlur(frame, (75, 75), 0)
    return (frame * alpha + bg_image * (1 - alpha)).astype(np.uint8)

def main():
    init_audio()
    
    # Inisialisasi model dari MediaPipe (Tangan & Latar Belakang)
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.7)
    mp_draw = mp.solutions.drawing_utils
    segmentation = mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=0)

    cap = cv2.VideoCapture(0)
    video_cap = None
    is_video_playing = False
    cooldown = 0 

    while cap.isOpened():
        success, frame = cap.read()
        if not success: 
            break

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Terapkan filter blur pada latar belakang
        frame = process_background(frame, rgb_frame, segmentation)

        # Proses deteksi kerangka tangan
        results = hands.process(rgb_frame)
        any_hand_open = False
        
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                if check_hand_open(hand_landmarks):
                    any_hand_open = True

        # Logika ambang batas (Anti-flicker) untuk mencegah mati tiba-tiba saat sensor meleset
        cooldown = 0 if any_hand_open else (cooldown + 1 if is_video_playing else DEBOUNCE_FRAMES)

        # Logika pemutaran video
        if cooldown < DEBOUNCE_FRAMES:
            if not is_video_playing:
                video_cap = cv2.VideoCapture(VIDEO_PATH)
                is_video_playing = True
                try:
                    pygame.mixer.music.load(AUDIO_PATH)
                    pygame.mixer.music.play(-1)
                except Exception as e:
                    print(f"Gagal memutar audio: {e}")
                
            if video_cap:
                ret, v_frame = video_cap.read()
                if ret:
                    cv2.imshow("Video Player", v_frame)
                else:
                    video_cap.set(cv2.CAP_PROP_POS_FRAMES, 0) # Ulangi video dari awal (Looping)
                    
        elif cooldown >= DEBOUNCE_FRAMES and is_video_playing:
            # Hentikan pemutaran audio/video dan tutup jendela visual
            cv2.destroyWindow("Video Player")
            if video_cap:
                video_cap.release()
                video_cap = None
            pygame.mixer.music.stop()
            is_video_playing = False

        cv2.imshow("Hand Tracker", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Bersihkan memori dan resource sistem
    cap.release()
    if video_cap: 
        video_cap.release()
    pygame.mixer.quit()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()