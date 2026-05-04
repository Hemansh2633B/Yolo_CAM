# 🧠 Real-Time Object Detection (YOLOv8 + ONNX + Webcam)

A lightweight Python application for real-time object detection using a YOLOv8 model exported to ONNX, running entirely on CPU.

---

## 🚀 Features

* 🎥 Live webcam detection using OpenCV
* ⚡ Optimized inference with ONNX Runtime
* 🧠 YOLOv8 decoding (no external wrappers)
* 📦 Custom class support via `classes.txt`
* 🎯 Bounding boxes + labels + confidence scores
* 📊 Real-time FPS counter

---

## 🛠️ Tech Stack

* Python 3.x
* ONNX Runtime
* OpenCV
* NumPy

---

## 📂 Project Structure

```
.
├── infernce.py        # Main script
├── requirments.txt       # MOdules
├── classes.txt        # Class labels (one per line)
└── README.md
```

---

## ⚙️ Installation

Install dependencies:

```bash
pip install onnxruntime opencv-python numpy
```

(Optional) If exporting your own model:

```bash
pip install ultralytics
```

---

## 📦 Model Setup

Export YOLOv8 model to ONNX:

```bash
yolo export model=yolov8n.pt format=onnx imgsz=320
```

Place the generated `.onnx` file in the project directory.

---

## 🏷️ Classes File

Ensure `classes.txt` contains one class per line:

```
person
bicycle
car
...
```

⚠️ Must match the model’s training dataset (e.g., 80 classes for COCO)

---

## ▶️ Usage

Run the script:

```bash
python infernce.py
```

Press `ESC` to exit.

---

## ⚡ Performance Tips

* Reduce input size:

  ```python
  img_size = 256
  ```
* Skip frames for higher FPS
* Increase confidence threshold to reduce detections
* Adjust CPU threads:

  ```python
  so.intra_op_num_threads = 2
  ```

---

## 🧠 How It Works

1. Captures frames from webcam
2. Resizes and normalizes input
3. Runs inference using ONNX Runtime
4. Decodes YOLOv8 output:

   * Extracts bounding boxes
   * Selects highest class score
5. Applies Non-Max Suppression (NMS)
6. Draws results on screen

---

## ⚠️ Common Issues

### ❌ IndexError: list index out of range

* Ensure `classes.txt` matches model (e.g., 80 classes)
* Use correct decoding (`pred[4:]` for YOLOv8)

### ❌ Wrong bounding boxes

* Check ONNX output shape:

  * `(1, 8400, 84)` OR `(1, 84, 8400)`
* Apply transpose if needed:

  ```python
  preds = np.transpose(preds, (0, 2, 1))
  ```

### ❌ Low FPS (2–4 FPS)

* Normal for CPU
* Use smaller input size + frame skipping

---

## 📈 Expected Performance

| Setup       | FPS      |
| ----------- | -------- |
| Default CPU | 2–4 FPS  |
| Optimized   | 6–12 FPS |

---

## 🔮 Future Improvements

* INT8 quantization
* OpenVINO acceleration
* Multi-threaded pipeline
* Object tracking (DeepSORT / ByteTrack)
* Mobile deployment (TFLite)

---

## 📜 License

MIT License (or your custom license)

---

## 🙌 Acknowledgements

* YOLOv8 by Ultralytics
* ONNX Runtime team
* OpenCV community

---
