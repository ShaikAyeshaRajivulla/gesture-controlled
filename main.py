import cv2
import numpy as np
import mediapipe as mp
import pytesseract
import time

# --- INITIALIZATION ---
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.8, min_tracking_confidence=0.8)

cap = cv2.VideoCapture(0)
cap.set(3, 1280)
cap.set(4, 720)

canvas = np.zeros((720, 1280, 3), np.uint8)
px, py = 0, 0
recognized_text = ""

# --- VARIABLES ---
colors = [(255, 255, 255), (0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255)] 
color_names = ["White", "Red", "Green", "Blue", "Yellow"]
current_color_idx = 0
draw_color = colors[current_color_idx]

fonts = [10, 18, 25, 35] 
font_names = ["Thin", "Medium", "Bold", "Extra Bold"]
current_font_idx = 1
brush_thickness = fonts[current_font_idx]

# --- LOGIC & TIMERS ---
last_write_time = time.time()
ocr_processed = True 
auto_ocr_delay = 1.2 
last_color_tap = last_font_tap = 0
tap_window = 0.5 
is_mid_pinched = is_pinky_pinched = False

# Save & Exit Logic
wave_start_time = 0
save_display_time = 0
save_in_progress = False 

while True:
    success, img = cap.read()
    if not success: break
    img = cv2.flip(img, 1)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    if results.multi_hand_landmarks:
        for hand_lms in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(img, hand_lms, mp_hands.HAND_CONNECTIONS)
            lm_list = [[int(lm.x * 1280), int(lm.y * 720)] for lm in hand_lms.landmark]

            x_thumb_base, y_thumb_base = lm_list[2] # Landmark 2
            x_ring_tip, y_ring_tip = lm_list[16]    # Landmark 16
            x_thumb_tip, y_thumb_tip = lm_list[4]
            x_index_tip, y_index_tip = lm_list[8]
            x_middle_tip, y_middle_tip = lm_list[12]
            x_pinky_tip, y_pinky_tip = lm_list[20]
            
            # Distance Calculations
            dist_idx = np.hypot(x_index_tip - x_thumb_tip, y_index_tip - y_thumb_tip) 
            dist_mid = np.hypot(x_middle_tip - x_thumb_tip, y_middle_tip - y_thumb_tip) 
            dist_pinky = np.hypot(x_pinky_tip - x_thumb_tip, y_pinky_tip - y_thumb_tip) 
            dist_save = np.hypot(x_ring_tip - x_thumb_base, y_ring_tip - y_thumb_base) # SAVE Logic
            
            fingers_up = [lm_list[i][1] < lm_list[i-2][1] for i in [8, 12, 16, 20]]
            up_count = sum(fingers_up)

            # --- 1. EXIT: WAVE BYE ---
            if up_count == 4 and lm_list[12][1] < 200:
                if wave_start_time == 0: wave_start_time = time.time()
                elapsed = time.time() - wave_start_time
                cv2.putText(img, f"EXITING... {max(0, 1.5-elapsed):.1f}s", (480, 360), 2, 1.5, (0, 0, 255), 4)
                if elapsed > 1.5:
                    cap.release()
                    cv2.destroyAllWindows()
                    exit()
            else: wave_start_time = 0

            # --- 2. SAVE: RING FINGER (16) TOUCHING THUMB BASE (2) ---
            if dist_save < 40:
                if not save_in_progress:
                    filename = f"air_canvas_{int(time.time())}.png"
                    cv2.imwrite(filename, canvas)
                    save_display_time = time.time()
                    save_in_progress = True 
                    print(f"Saved as {filename}")
            else:
                save_in_progress = False

            # --- 3. COLOR & FONT TAPS ---
            if dist_mid < 45:
                if not is_mid_pinched and (time.time() - last_color_tap < tap_window):
                    current_color_idx = (current_color_idx + 1) % len(colors)
                    draw_color = colors[current_color_idx]
                    last_color_tap = 0
                else: last_color_tap = time.time()
                is_mid_pinched = True
            else: is_mid_pinched = False

            if dist_pinky < 50:
                if not is_pinky_pinched and (time.time() - last_font_tap < tap_window):
                    current_font_idx = (current_font_idx + 1) % len(fonts)
                    brush_thickness = fonts[current_font_idx]
                    last_font_tap = 0
                else: last_font_tap = time.time()
                is_pinky_pinched = True
            else: is_pinky_pinched = False

            # --- 4. GESTURES (CLEAR, ERASE, WRITE) ---
            if up_count == 4 and dist_pinky > 200: # CLEAR
                canvas = np.zeros((720, 1280, 3), np.uint8)
                px, py = 0, 0
                ocr_processed = True
                recognized_text = ""
            elif up_count == 2 and fingers_up[0] and fingers_up[1]: # ERASER
                cv2.circle(img, (x_index_tip, y_index_tip), 60, (255, 255, 255), 2)
                cv2.circle(canvas, (x_index_tip, y_index_tip), 60, (0, 0, 0), cv2.FILLED)
                last_write_time, ocr_processed = time.time(), False
            elif fingers_up[0] and up_count == 1 and dist_idx > 65: # WRITE
                if px == 0 and py == 0: px, py = x_index_tip, y_index_tip
                cv2.line(canvas, (px, py), (x_index_tip, y_index_tip), draw_color, brush_thickness, cv2.LINE_AA)
                px, py = x_index_tip, y_index_tip
                last_write_time, ocr_processed = time.time(), False
            else:
                px, py = 0, 0

    # --- AUTO-OCR ENGINE ---
    if not ocr_processed and (time.time() - last_write_time > auto_ocr_delay):
        gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        if np.any(gray > 0):
            thresh = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)[1]
            coords = cv2.findNonZero(thresh)
            if coords is not None:
                x, y, w, h = cv2.boundingRect(coords)
                roi = thresh[max(0, y-30):min(720, y+h+30), max(0, x-30):min(1280, x+w+30)]
                roi = cv2.resize(roi, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
                recognized_text = pytesseract.image_to_string(cv2.bitwise_not(roi), config='--oem 3 --psm 6').strip()
        ocr_processed = True

    # --- UI RENDER ---
    img_gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    _, img_inv = cv2.threshold(img_gray, 20, 255, cv2.THRESH_BINARY_INV)
    img_inv = cv2.cvtColor(img_inv, cv2.COLOR_GRAY2BGR)
    img = cv2.bitwise_or(cv2.bitwise_and(img, img_inv), canvas)

    # VISUAL SAVE MESSAGE
    if time.time() - save_display_time < 1.5:
        cv2.rectangle(img, (500, 300), (780, 420), (0, 255, 0), -1)
        cv2.putText(img, "SAVED", (540, 380), cv2.FONT_HERSHEY_DUPLEX, 2, (255, 255, 255), 4)

    cv2.putText(img, f"Color: {color_names[current_color_idx]}", (20, 40), 1, 1.5, draw_color, 2)
    cv2.putText(img, f"Font: {font_names[current_font_idx]}", (20, 80), 1, 1.5, (255, 255, 255), 2)
    cv2.putText(img, f"OCR: {recognized_text}", (20, 120), 1, 1.5, (0, 255, 0), 2)
    
    cv2.imshow("Smart Air Canvas - Tech Expo 2026", img)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()