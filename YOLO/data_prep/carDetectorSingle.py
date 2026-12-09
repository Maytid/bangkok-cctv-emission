from ultralytics import YOLO
import cv2
model = YOLO("my_model.pt")
model2 = YOLO("yolo26x.pt")
picture = "archive\\100_cameras\\cctv_images\\542\\542_ทางแยกหลังสวน_ทางแยกหลังสวน_20260825_060939.jpg"
picture2 = "archive\\100_cameras\\cctv_images\\18\\18_แยกสะพานแดง-ด้านถนนทหาร_รถมุ่งหน้าไปแยกเกียกกาย_20260825_062100.jpg"
picture3 = "archive\\100_cameras\\cctv_images\\542\\542_ทางแยกหลังสวน_ทางแยกหลังสวน_20260831_210021.jpg"
picture4 = 'archive\\100_cameras\\cctv_images\\938\\938_TF-KP-03-รามคำแหง-พระราม-9_รามคำแหง-พระราม-9_20260831_205506.jpg'
picture5 = 'archive\\100_cameras\\cctv_images\\1132\\1132_สะพานลอยหน้าวัดสุวรรณ-ตรงข้_รถมาจากแยกเจริญนครใต้_20260825_063155.jpg'
picture6 = 'cleaned_database\\cctv_images\\915\\915_TF-KS-01-วงเวียนใหญ่_วงเวียนใหญ่_20260826_060028.jpg'
picture7 = 'cleaned_database\\cctv_images\\1070\\1070_สะพานลอยใกล้ซอยพหลโยธิน-18-2-ถ_รถมาจากกำแพงเพชร-มุ่งหน้าไป_20260831_191608.jpg'
pictures = [picture,picture2,picture3,picture4,picture5]

results = model(pictures, conf=0.3, imgsz=640, stream=True)

for frame in results:
    for box in frame.boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        confidence = float(box.conf[0])
    frame.show()

results2 = model2(picture4, conf=0.15, imgsz=352, stream=True)
