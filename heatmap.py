import cv2

from ultralytics import solutions

cap = cv2.VideoCapture("video.mp4")
assert cap.isOpened(), "Error reading video file"

w, h, fps = (
    int(cap.get(x))
    for x in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FPS)
)
video_writer = cv2.VideoWriter(
    "heatmap_output.avi", cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)
)

region_points = [(20, 400), (1080, 400)]                                  
region_points = [(20, 400), (1080, 400), (1080, 360), (20, 360)]             
region_points = [(20, 400), (1080, 400), (1080, 360), (20, 360), (20, 400)]   

heatmap = solutions.Heatmap(
    show=True,  
    model="yolo11n.pt", 
    colormap=cv2.COLORMAP_PARULA, 
    region=region_points, 
    classes=[0, 2],  
)

while cap.isOpened():
    success, im0 = cap.read()

    if not success:
        print("Video frame is empty or processing is complete.")
        break

    results = heatmap(im0)

    video_writer.write(results.plot_im) 

cap.release()
video_writer.release()
cv2.destroyAllWindows() 

