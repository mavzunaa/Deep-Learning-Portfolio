A computer vision project that detects people in video footage using a pretrained YOLO11n object detection model and OpenCV. The application processes video frames, identifies people, draws bounding boxes with confidence scores, and evaluates detection performance against manually annotated ground-truth data.
The goal of this project is to build a Python application that detects people throughout a video and visualizes the results.

A pretrained YOLO11n model is used to perform person detection frame by frame. OpenCV handles video reading, frame resizing, bounding-box visualization, and output video generation.

The project also includes an evaluation experiment in which model predictions are compared with manually annotated reference frames using Intersection over Union (IoU), precision, and recall.
Annotated video: output_demo.mp4

Detection comparison: comparison.png

The comparison image shows the manually annotated bounding boxes alongside YOLO11 predictions for three selected video frames.
- Python – Main programming language.
- YOLO11n (Ultralytics) – Pretrained object detection model.
- OpenCV – Video processing and bounding-box visualization.
- NumPy – Numerical operations.
- Matplotlib – Visualization of evaluation results.
- Jupyter Notebook – Development and experimentation.
The application follows these steps:
1. Load the model: Load pretrained YOLO11n using the Ultralytics library.
2. Read the video: Open the input video and retrieve its frame rate, dimensions, and total number of frames.
3. Resize frames: Resize each frame while maintaining its aspect ratio to reduce computational requirements.
4. Detect people: Run YOLO11n on each frame, filtering predictions to the person class (COCO class ID 0).
5. Visualize detections: Draw green bounding boxes and confidence scores around detected people.
6. Save the output: Write the processed frames into an annotated MP4 video.
7. Evaluate performance: Compare predictions with manually annotated reference frames using IoU, precision, and recall.
Property	Value
Original resolution	2160 × 3840
Frame rate	59.94 FPS
Total frames	996
Duration	Approximately 16.6 seconds
Processing resolution	720 × 1280
Detection model	YOLO11n
Confidence threshold	0.25
Detection class	Person (COCO class 0)
The model is pretrained on the COCO dataset. No additional training or fine-tuning was performed.
Three video frames (100, 500, and 900) were manually annotated to create ground-truth bounding boxes.

Predicted bounding boxes were compared with the reference annotations using Intersection over Union (IoU). An IoU threshold of 0.5 was used to determine whether a prediction matched a ground-truth bounding box. Matching was performed using a greedy one-to-one assignment.
Frame	Ground Truth	Predictions	TP	FP	FN	Precision	Recall	Mean IoU
100	7	9	5	4	2	0.56	0.71	0.74
500	13	9	8	1	5	0.89	0.62	0.72
900	14	11	10	1	4	0.91	0.71	0.67
Overall	34	29	23	6	11	0.79	0.68	—
- True Positive (TP): A correctly detected person matched to a ground-truth annotation.
- False Positive (FP): A predicted detection without a matching ground-truth annotation.
- False Negative (FN): A ground-truth person missed by the model.
- Precision: The proportion of predictions that were correct.
- Recall: The proportion of ground-truth people successfully detected.
- IoU: Measures the overlap between a predicted bounding box and its ground-truth box.
The model achieved an overall precision of 0.79 (79%) and recall of 0.68 (68%) across the three evaluated frames.

The results show that YOLO11n successfully detected many people, but some individuals were missed. The main challenges included:
- Small people in the background.
- Partially occluded individuals.
- People who were difficult to distinguish because of their size or visibility.
Some apparent false positives may represent real people who were not included in the manual annotations. Therefore, the measured precision may underestimate actual detection performance.

These results should be interpreted as a small evaluation sample rather than a comprehensive benchmark of the model.
- Evaluation was performed on only three manually annotated frames.
- Small or partially hidden people may not be detected.
- Resizing the original video can reduce the visibility of distant individuals.
- The model was pretrained and was not fine-tuned for this particular video.
Future improvements could include:
- Evaluating more manually annotated frames.
- Testing larger YOLO11 models, such as YOLO11s or YOLO11m.
- Increasing the processing resolution.
- Comparing different confidence thresholds.
- Evaluating performance on additional videos and environments.
```
git clone https://github.com/mavzunaa/Deep-Learning-Portfolio.git
cd people_detection_YOLO
```
Replace YOUR-USERNAME with your GitHub username.
```
python -m venv venv
```
On macOS or Linux:
```
source venv/bin/activate
```
```
pip install -r requirements.txt
```
```
jupyter notebook
```
Open people_detection_final.ipynb and execute its cells.

The pretrained YOLO11n weights are downloaded automatically by Ultralytics if they are not already available locally.

Note: The original input video is not included in this repository. However, the processed demonstration video (output_demo.mp4), showing the YOLO11 person detections, is included. To reproduce the detection process, provide your own input video and update the video path in the notebook if necessary.

Through this project, I gained practical experience with:
- Applying a pretrained deep learning model to real-world video footage.
- Understanding object detection and bounding-box predictions.
- Processing videos frame by frame using OpenCV.
- Working with confidence thresholds and object classes.
- Creating manual ground-truth annotations.
- Evaluating object detection using IoU, precision, and recall.
- Identifying model limitations and possible improvements.
People Detection in Video with YOLO11

A computer vision project developed using Python, OpenCV, and Ultralytics YOLO11.≈
