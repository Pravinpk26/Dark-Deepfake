import cv2

def extract_frames(video_path):
    cap = cv2.VideoCapture(video_path)
    frames = []
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if count % fps == 0:
            frame = cv2.resize(frame, (224, 224))
            frames.append(frame)

        count += 1

    cap.release()
    return frames
