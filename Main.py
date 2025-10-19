import tkinter as tk
from tkinter import Label
from PIL import Image, ImageTk
import cv2
from ultralytics import YOLO
import threading

# Load YOLOv8 model
model = YOLO('yolov8n.pt')  # lightweight version

# Start capturing from the default camera
cap = cv2.VideoCapture(0)

# Create main window
window = tk.Tk()
window.title("Real-time Object Detection")
window.geometry("800x600")
window.configure(bg='black')

# Label to show video feed
video_label = Label(window)
video_label.pack()

# Label to show detected objects
result_label = Label(window, text="", font=("Arial", 14), fg="white", bg="black")
result_label.pack(pady=10)

def detect_and_display():
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Resize for better performance
        resized_frame = cv2.resize(frame, (640, 480))

        # Run YOLOv8 detection
        results = model(resized_frame, verbose=False)
        annotated_frame = results[0].plot()

        # Extract detected class names
        detected_objects = results[0].names
        classes = results[0].boxes.cls.tolist()
        class_names = [detected_objects[int(cls)] for cls in classes]

        # Update result label
        objects_text = "Detected: " + ", ".join(set(class_names)) if class_names else "No objects detected"
        result_label.config(text=objects_text)

        # Convert frame for Tkinter display
        img = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(img)
        imgtk = ImageTk.PhotoImage(image=img)

        # Display in label
        video_label.imgtk = imgtk
        video_label.configure(image=imgtk)

        # Short pause
        window.update_idletasks()
        window.update()

# Run detection in a separate thread to avoid freezing the UI
thread = threading.Thread(target=detect_and_display)
thread.daemon = True
thread.start()

# Run the GUI loop
window.mainloop()

# Release resources
cap.release()
cv2.destroyAllWindows()
