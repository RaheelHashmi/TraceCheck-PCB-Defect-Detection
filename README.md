# TraceCheck | Circuit board defect detection

TraceCheck helps you spot tiny flaws on a printed circuit board (PCB). It compares a picture of a board you want to check with a picture of a good board of the same design. It draws numbered boxes around possible problems, such as a broken copper path or two paths that accidentally touch.

For example, a factory inspector could use TraceCheck to decide where to look more closely before a board moves to the next step. A board with no boxes still needs a final check.

## Try it without a camera

1. Follow the setup below, including the sample download. Open [TraceCheck](http://127.0.0.1:5000) while the app is running.
2. The first sample opens automatically. Match each numbered box to the problem listed beside the image. The percentage shows how strongly the model favors that label.
3. Select **Next board** to see another example. Lower **Minimum score** to show more possible problems, or raise it to show fewer.

## Check your own board

Choose **Upload aligned pair**. Under **Golden reference**, choose a picture of a good board. Under **Test board**, choose the picture you want to check. Select **Inspect pair** and review each highlighted area.

Use two black-and-white images exactly 640 × 640 pixels each. The copper paths should be the same color in both images. The boards must line up at the same angle, size and position. Even a small shift can look like damage.

## Run locally

Tested on Windows with Python 3.14. From the project directory in PowerShell, use the following commands. Skip the clone if data/ already exists. The included model is ready for inference. Only load trusted joblib files, which can execute code.

~~~powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
git clone --depth 1 https://github.com/tangsanli5201/DeepPCB.git data
.\.venv\Scripts\python app.py
~~~

Open http://127.0.0.1:5000 and select **Next board** to cycle through test images. Match the numbered boxes to the ranked list. The slider filters by tree ensemble score, which is uncalibrated. The dataset is optional for uploads and camera use.

For uploads use aligned 640 × 640 binary images with matching polarity. For live use, fix the camera above a fixture under uniform lighting. Start the camera, center a good board and select **Set reference**. Replace it with a board of the same design. The browser crops the central square, resizes to 640 pixels and sends one frame at a time to local Flask. Stop the camera when finished. Frames are processed in memory.

## How detection works

1. Threshold both scans at 127. Erode and dilate the reference to tolerate minor edge shifts. Group nearby changed pixels into proposals and filter by area and size.
2. Extract geometry, copper coverage, connected components and pooled spatial features at two scales. Assign proposals with best IoU below 0.15 to background during training.
3. Train an 80-tree Extra Trees classifier with inverse-frequency class weights and a 32-tree regressor for box offsets on positive proposals. Suppress overlapping boxes above 0.35 IoU across classes.

This CPU approach exploits a reference available on repeat manufacturing runs. It requires no pretrained weights. It can merge adjacent defects, ignore very small changes or miss gross misalignment.

## Benchmark

[DeepPCB by Tang et al.](https://github.com/tangsanli5201/DeepPCB) at commit 08e98c4db5922613fb97176eb3d6497d48260cb1 provides 1,000 training and 500 test pairs. The authors added artificial defects to scanned boards. The split can share board designs across sets.

| Score ≥ 0.50, IoU ≥ 0.50 | Result |
| --- | ---: |
| Micro precision | 98.37% |
| Micro recall | 90.22% |
| Micro F1 | 94.12% |
| Median CPU time per pair | 35.6 ms |
| 95th percentile | 53.5 ms |

Predictions match one unused annotation of the same class in descending score order. Across 3,140 annotations there were 2,833 matches, 47 false alarms and 307 misses. Open circuits had the lowest recall at 83.0%. See [per-class results](metrics.json). Timing includes proposals and inference, excluding image decoding, transfer and rendering.

These results measure performance on aligned benchmark scans. Camera performance and false rejects on a mostly defect-free line remain unverified. Before line use, add registration checks and evaluate clean boards and unseen production lots under actual lighting. Never interpret an empty result as certification.

## Reproduce

After setup, run the following commands to replace the model, regenerate metrics and test the Flask routes with a real pair and an identical-image control.

~~~powershell
.\.venv\Scripts\python train.py
.\.venv\Scripts\python -m unittest
~~~

POST multipart files named ref and test to /inspect with an optional threshold from 0 to 1. The JSON response includes ms and results, each with label, score and box in left, top, right, bottom pixel coordinates. Keep the development server local.
