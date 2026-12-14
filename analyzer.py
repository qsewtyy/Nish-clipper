import cv2
import os
import torch
from ultralytics import YOLO
from collections import deque

def process_video(video_path, output_dir="clips"):
    # Очищаем папку clips перед новым анализом (чтобы старые клипы не мешали)
    if os.path.exists(output_dir):
        for f in os.listdir(output_dir):
            os.remove(os.path.join(output_dir, f))
    else:
        os.makedirs(output_dir)

    PRE_EVENT_SECONDS = 3
    POST_EVENT_SECONDS = 3

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Устройство: {device.upper()}")
    
    # Загружаем модель CS2
    model = YOLO("yolov8n_cs2.pt")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"ОШИБКА: Не удалось открыть {video_path}")
        return []
        
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    buffer_size = int(fps * PRE_EVENT_SECONDS)
    frame_buffer = deque(maxlen=buffer_size)
    
    is_recording = False
    post_frames_left = 0
    clip_count = 1
    out = None
    frame_count = 0
    saved_clips = [] # Список сохраненных клипов
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        frame_count += 1
        frame_buffer.append(frame)

        if is_recording:
            out.write(frame)
            post_frames_left -= 1
            if post_frames_left <= 0:
                is_recording = False
                out.release()
                clip_name = f"highlight_{clip_count}.mp4"
                saved_clips.append(clip_name)
                print(f"  -> Клип {clip_name} сохранен!")
                clip_count += 1
            continue

        if frame_count % 10 == 0:
            results = model(frame, device=device, verbose=False)
            event_found = False
            
            for r in results:
                for box in r.boxes:
                    cls_id = int(box.cls[0])
                    cls_name = model.names[cls_id]
                    
                    if cls_name in ['c', 't', 'ch']:
                        box_area = (box.xyxy[0][2] - box.xyxy[0][0]) * (box.xyxy[0][3] - box.xyxy[0][1])
                        if box_area > (width * height * 0.02):
                            event_found = True
                            break
                if event_found:
                    break
            
            if event_found:
                print(f"  [Событие] Найден игрок на кадре {frame_count}!")
                clip_filename = os.path.join(output_dir, f"highlight_{clip_count}.mp4")
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                out = cv2.VideoWriter(clip_filename, fourcc, fps, (width, height))
                
                for buffered_frame in frame_buffer:
                    out.write(buffered_frame)
                
                is_recording = True
                post_frames_left = int(fps * POST_EVENT_SECONDS)

    cap.release()
    if out:
        out.release()
    return saved_clips 