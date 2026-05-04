import cv2
import numpy as np
import onnxruntime as ort
import time

# Load classes from file
with open("classes.txt", "r") as f:
    classes = [line.strip() for line in f.readlines()]

print("Loaded classes:", len(classes))

# Load ONNX model
so = ort.SessionOptions()
so.intra_op_num_threads = 4  # adjust for your CPU

session = ort.InferenceSession(
    "yolov8n.onnx",
    sess_options=so,
    providers=["CPUExecutionProvider"]
)

input_name = session.get_inputs()[0].name

# Webcam
cap = cv2.VideoCapture(0)

img_size = 640
conf_thres = 0.4
iou_thres = 0.5

while True:
    ret, frame = cap.read()
    if not ret:
        break

    start = time.time()

    h, w, _ = frame.shape

    img = cv2.resize(frame, (img_size, img_size))
    img_input = img / 255.0
    img_input = np.transpose(img_input, (2, 0, 1))
    img_input = np.expand_dims(img_input, axis=0).astype(np.float32)

    # Inference
    outputs = session.run(None, {input_name: img_input})

    preds = outputs[0]

    if preds.shape[1] == 84: 
        preds = np.transpose(preds, (0, 2, 1))

    preds = preds[0]  # (8400, 84)

    boxes = []
    scores = []
    class_ids = []

    # Decode predictions 
    for pred in preds:
        class_scores = pred[4:]
        class_id = np.argmax(class_scores)
        score = class_scores[class_id]

        if score < conf_thres:
            continue

        if class_id >= len(classes):
            continue  # prevent crash

        cx, cy, bw, bh = pred[0:4]

        # Scale back to original frame
        x1 = int((cx - bw / 2) * w / img_size)
        y1 = int((cy - bh / 2) * h / img_size)
        bw = int(bw * w / img_size)
        bh = int(bh * h / img_size)

        boxes.append([x1, y1, bw, bh])
        scores.append(float(score))
        class_ids.append(class_id)

    indices = cv2.dnn.NMSBoxes(boxes, scores, conf_thres, iou_thres)


    if len(indices) > 0:
        for i in indices.flatten():
            x, y, bw, bh = boxes[i]
            label = f"{classes[class_ids[i]]}: {scores[i]:.2f}"

            cv2.rectangle(frame, (x, y), (x + bw, y + bh), (0, 255, 0), 2)
            cv2.putText(frame, label, (x, y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    fps = 1 / (time.time() - start)
    cv2.putText(frame, f"FPS: {fps:.2f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("YOLOv8 ONNX Live", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()