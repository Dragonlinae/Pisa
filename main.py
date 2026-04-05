import math
import mediapipe as mp
import cv2
import time
import winsound
import tkinter as tk
import threading
import pygetwindow as gw
import win32api
import win32con
import win32gui

# Options
slouch_time_threshold = 30  # Number of frames before triggering the alert
slouch_sensitivity = 20  # Minimum vertical movement in pixels to consider as slouching
debug_camera = False  # Set to True to show the camera feed with detections
buzzer_sound_path = "buzzer.wav"  # Path to the buzzer sound file
buzzer_volume = 0.5  # Volume for the buzzer sound (0.0 to 1.0)
buzzer_enabled = True  # Set to False to disable the buzzer sound

logging_enabled = True  # Set to True to enable logging of slouching events
log_file_path = "./slouching_log.txt"  # Path to the log file
logging_interval = 1  # Minimum time in seconds between log entries
# last_log_time = 0

BaseOptions = mp.tasks.BaseOptions
FaceDetector = mp.tasks.vision.FaceDetector
FaceDetectorOptions = mp.tasks.vision.FaceDetectorOptions
FaceDetectorResult = mp.tasks.vision.FaceDetectorResult
VisionRunningMode = mp.tasks.vision.RunningMode

facebounds = None
facelandmarks = None
facestart = None
overlay = None
isRunning = True
slouchTime = 0

playing = False


def log_event():
    if logging_enabled:
        with open(log_file_path, "a") as log_file:
            log_file.write(
                time.strftime("%Y-%m-%d %H:%M:%S")
                + ","
                + facestart.__str__()
                + ","
                + facebounds.__str__()
                + "\n"
            )


# Run log_event in loop every logging_interval seconds
def logging_loop():
    while isRunning:
        log_event()
        time.sleep(logging_interval)


logging_thread = threading.Thread(target=logging_loop, daemon=True)
logging_thread.start()


def create_control_panel():
    global slouch_time_threshold, slouch_sensitivity, buzzer_volume, buzzer_enabled
    control_panel = tk.Tk()
    control_panel.title("Posture Control Panel")

    # Slouch time threshold slider
    tk.Label(control_panel, text="Slouch Time Threshold (frames)").pack()
    slouch_time_slider = tk.Scale(
        control_panel,
        from_=1,
        to=100,
        orient=tk.HORIZONTAL,
        command=lambda val: globals().__setitem__("slouch_time_threshold", int(val)),
    )
    slouch_time_slider.set(slouch_time_threshold)
    slouch_time_slider.pack()

    # Slouch sensitivity slider
    tk.Label(control_panel, text="Slouch Sensitivity (pixels)").pack()
    slouch_sensitivity_slider = tk.Scale(
        control_panel,
        from_=1,
        to=100,
        orient=tk.HORIZONTAL,
        command=lambda val: globals().__setitem__("slouch_sensitivity", int(val)),
    )
    slouch_sensitivity_slider.set(slouch_sensitivity)
    slouch_sensitivity_slider.pack()

    # Buzzer volume slider
    tk.Label(control_panel, text="Buzzer Volume").pack()
    buzzer_volume_slider = tk.Scale(
        control_panel,
        from_=0,
        to=1,
        resolution=0.01,
        orient=tk.HORIZONTAL,
        command=lambda val: globals().__setitem__("buzzer_volume", float(val)),
    )
    buzzer_volume_slider.set(buzzer_volume)
    buzzer_volume_slider.pack()

    # Buzzer enabled checkbox
    buzzer_enabled_var = tk.BooleanVar(value=buzzer_enabled)
    buzzer_enabled_checkbox = tk.Checkbutton(
        control_panel,
        text="Enable Buzzer",
        variable=buzzer_enabled_var,
        command=lambda: globals().__setitem__(
            "buzzer_enabled", buzzer_enabled_var.get()
        ),
    )
    buzzer_enabled_checkbox.pack()

    # If 'r' is pressed, reset the reference position for slouch detection
    def reset_reference_position():
        global facestart
        facestart = facebounds

    control_panel.bind("<r>", lambda event: reset_reference_position())

    # If 'esc' is pressed, exit the program
    def exit_program():
        global isRunning
        isRunning = False
        control_panel.destroy()

    control_panel.bind("<Escape>", lambda event: exit_program())

    control_panel.mainloop()


control_panel_thread = threading.Thread(target=create_control_panel, daemon=True)
control_panel_thread.start()


# Create a face detector instance with the live stream mode:
def print_result(result: FaceDetectorResult, output_image: mp.Image, timestamp_ms: int):
    # print("face detector result: {}".format(result))
    global facebounds, facerot, facelandmarks, facestart
    if (not result.detections) or len(result.detections) == 0:
        # print("No face detected.")
        facebounds = None
        facerot = None
        facelandmarks = None
    else:
        result.detections.sort(
            key=lambda x: x.bounding_box.width * x.bounding_box.height, reverse=True
        )
        facebounds = result.detections[0].bounding_box
        facelandmarks = result.detections[0].keypoints
    # print(facelandmarks)
    # print(facebounds)

    render_result()


def make_window_click_through(window):
    hwnd = gw.getWindowsWithTitle(window.title())[0]._hWnd
    # This command makes the window ignore mouse clicks
    win32gui.SetWindowLong(
        hwnd,
        win32con.GWL_EXSTYLE,
        win32gui.GetWindowLong(hwnd, win32con.GWL_EXSTYLE)
        | win32con.WS_EX_LAYERED
        | win32con.WS_EX_TRANSPARENT,
    )


def render_result():
    global facebounds, facelandmarks, facestart, overlay, playing, isRunning, slouchTime
    if facebounds is not None:
        # Draw rotated rectangle around the detected face
        cv2.rectangle(
            image,
            (facebounds.origin_x, facebounds.origin_y),
            (
                facebounds.origin_x + facebounds.width,
                facebounds.origin_y + facebounds.height,
            ),
            (255, 0, 0),
            2,
        )
        # Draw landmarks
        for i, landmark in enumerate(facelandmarks):
            cv2.circle(
                image,
                (
                    int(landmark.x * image.shape[1]),
                    int(landmark.y * image.shape[0]),
                ),
                5,
                (0, 255, 0),
                -1,
            )
            # label the landmark
            cv2.putText(
                image,
                f"{i}",
                (
                    int(landmark.x * image.shape[1]) + 5,
                    int(landmark.y * image.shape[0]) - 5,
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                1,
            )

        # Draw the detection point
        detection_point = (
            int(facebounds.origin_x + facebounds.width / 2),
            int(facebounds.origin_y + facebounds.height / 2),
        )

        # Draw the original detection point for the first frame
        if facestart is not None:
            initial_detection_point = (
                int(facestart.origin_x + facestart.width / 2),
                int(facestart.origin_y + facestart.height / 2),
            )
            cv2.circle(image, initial_detection_point, 5, (255, 0, 255), -1)
            cv2.line(image, initial_detection_point, detection_point, (255, 0, 255), 2)

        cv2.circle(image, detection_point, 5, (0, 0, 255), -1)

        if (
            facestart is not None
            and detection_point[1] - (facestart.origin_y + facestart.height / 2)
            > slouch_sensitivity
        ):
            slouchTime += 1
            if slouchTime > slouch_time_threshold:
                cv2.putText(
                    image,
                    "SLOUCHING >:(",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    2,
                )
                # Play buzzer sound asynchronously
                if buzzer_enabled and not playing:
                    playing = True
                    winsound.PlaySound(
                        buzzer_sound_path,
                        winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_LOOP,
                    )
                if overlay is not None:
                    slouchTotalTime = slouchTime - slouch_time_threshold
                    overlay.attributes(
                        "-alpha", math.sin((slouchTotalTime) * 0.1)
                    )  # Make the overlay fully visible
        else:
            slouchTime = 0
            if playing:
                playing = False
                winsound.PlaySound(None, winsound.SND_PURGE)
            if overlay is not None:
                overlay.attributes("-alpha", 0.0)

    if debug_camera:
        cv2.imshow("MediaPipe Face Detection", image)
    if cv2.waitKey(5) & 0xFF == 27:
        isRunning = False
    if cv2.waitKey(5) & 0xFF == ord("r"):
        facestart = facebounds


# Function to run the fullscreen overlay
def run_overlay():
    global overlay
    # Create the Tkinter window
    overlay = tk.Tk()

    # Set the window attributes for fullscreen and always on top
    overlay.attributes("-topmost", True)  # Always on top
    overlay.attributes("-fullscreen", True)  # Fullscreen mode
    overlay.attributes("-alpha", 0.0)  # Transparency level (0.0 to 1.0)
    overlay.attributes(
        "-transparentcolor", "white"
    )  # Set white as the transparent color

    # Remove the window border and title bar
    overlay.overrideredirect(True)

    # Create a red border around the edges of the screen, transparent in the middle, with a feathered/glowing effect
    border_width = 50
    border_color = "red"
    screen_width = overlay.winfo_screenwidth()
    screen_height = overlay.winfo_screenheight()
    canvas = tk.Canvas(
        overlay,
        width=screen_width,
        height=screen_height,
        highlightthickness=0,
        bg="white",
    )
    canvas.pack()

    # Create feathered/glowing border effect
    for i in range(border_width, 0, -1):
        alpha = int(255 * (i / border_width))
        feather_color = f"#{alpha:02x}0000"
        canvas.create_rectangle(
            border_width - i,
            border_width - i,
            screen_width - (border_width - i),
            screen_height - (border_width - i),
            outline=feather_color,
            width=1,
        )

    # Make the window click-through after it has been created by delaying the call to make_window_click_through
    overlay.after(10, lambda: make_window_click_through(overlay))

    # Run the Tkinter main loop
    overlay.mainloop()


overlay_thread = threading.Thread(target=run_overlay, daemon=True)
overlay_thread.start()

if __name__ == "__main__":
    options = FaceDetectorOptions(
        base_options=BaseOptions(model_asset_path="./blaze_face_full_range.tflite"),
        running_mode=VisionRunningMode.LIVE_STREAM,
        result_callback=print_result,
    )
    with FaceDetector.create_from_options(options) as detector:
        # Continuously capture images from the webcam and feed them into the face detector:
        cap = cv2.VideoCapture(0)
        while cap.isOpened() and isRunning:
            success, image = cap.read()
            if not success:
                # print("Ignoring empty camera frame.")
                continue
            numpy_frame_from_opencv = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB, data=numpy_frame_from_opencv
            )
            detector.detect_async(mp_image, int(time.time() * 1000))
        cap.release()
    cv2.destroyAllWindows()
