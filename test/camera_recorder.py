"""从仓库根目录运行 python test/camera_recorder.py，预览并录制测试视频。"""

import sys
import threading
import time
import tkinter as tk
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, ttk

import cv2

# Support the IDE's "Run Python File" button as well as the documented script command.
ROOT = Path(__file__).resolve().parents[1]
if __package__ in ("", None):
    sys.path.insert(0, str(ROOT))
from camera import close_camera, open_camera, record_clip


class RecorderWindow:
    def __init__(self, root):
        self.root = root
        root.title("测试视频录制")
        root.attributes("-topmost", True)
        root.geometry("760x670")
        root.minsize(540, 430)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(1, weight=1)

        self.worker = ThreadPoolExecutor(max_workers=1)
        self.job = None
        self.action = None
        self.stream = None
        self.frame_id = 0
        self.stop_event = threading.Event()
        self.release_requested = False
        self.disconnect_reason = ""
        self.closing = False

        self.device = tk.StringVar(value="0")
        self.directory = tk.StringVar(value=str(ROOT / "fixtures/test-videos"))
        self.status = tk.StringVar(value="正在连接摄像头…")
        self.timer = tk.StringVar(value="00:00")
        self.started = 0.0

        top = ttk.Frame(root, padding=(16, 12))
        top.grid(row=0, column=0, sticky="ew")
        ttk.Label(top, text="摄像头编号").pack(side="left")
        self.device_input = ttk.Spinbox(top, from_=0, to=99, width=4, textvariable=self.device)
        self.device_input.pack(side="left", padx=8)
        self.connection = ttk.Button(top, text="连接", command=self.toggle_connection)
        self.connection.pack(side="left")
        self.size_label = ttk.Label(top)
        self.size_label.pack(side="right")

        self.canvas = tk.Canvas(root, bg="#15232b", highlightthickness=0, width=640, height=480)
        self.canvas.grid(row=1, column=0, sticky="nsew", padx=16)
        self.picture = self.canvas.create_image(0, 0)
        self.photo = None

        controls = ttk.Frame(root, padding=(16, 12))
        controls.grid(row=2, column=0, sticky="ew")
        controls.columnconfigure(1, weight=1)
        self.record = ttk.Button(controls, text="开始录制", command=self.toggle_recording)
        self.record.grid(row=0, column=0, sticky="w")
        ttk.Label(controls, textvariable=self.timer, font=("Consolas", 15)).grid(row=0, column=2)
        ttk.Label(controls, textvariable=self.status, wraplength=480).grid(
            row=0, column=1, sticky="w", padx=12)
        ttk.Label(controls, text="保存位置").grid(row=1, column=0, sticky="w", pady=(12, 0))
        ttk.Entry(controls, textvariable=self.directory, state="readonly").grid(
            row=1, column=1, sticky="ew", padx=8, pady=(12, 0))
        self.browse = ttk.Button(controls, text="更改目录", command=self.choose_directory)
        self.browse.grid(row=1, column=2, pady=(12, 0))

        root.protocol("WM_DELETE_WINDOW", self.request_close)
        self.toggle_connection()
        root.after(20, self.tick)

    def choose_directory(self):
        current = Path(self.directory.get())
        chosen = filedialog.askdirectory(parent=self.root, title="选择视频保存目录",
                                         initialdir=current if current.is_dir() else ROOT)
        if chosen:
            self.directory.set(chosen)

    def run_task(self, action, function, *args, **kwargs):
        self.action = action
        self.job = self.worker.submit(function, *args, **kwargs)
        self.update_buttons()

    def update_buttons(self):
        available = not self.closing and not self.release_requested
        idle = available and self.job is None
        recording = self.action == "record"
        self.device_input.configure(state="normal" if idle and self.stream is None else "disabled")
        self.connection.configure(text="断开" if self.stream is not None else "连接",
                                  state="normal" if idle else "disabled")
        self.browse.configure(state="normal" if idle else "disabled")
        can_record = idle and self.stream is not None
        can_stop = available and recording and not self.stop_event.is_set()
        self.record.configure(text="停止并保存" if recording else "开始录制",
                              state="normal" if can_record or can_stop else "disabled")

    def toggle_connection(self):
        if self.stream is not None:
            self.release_requested = True
            self.status.set("正在断开摄像头…")
            self.update_buttons()
            return
        try:
            device_id = int(self.device.get())
            if device_id < 0:
                raise ValueError
        except ValueError:
            self.status.set("请输入非负整数作为摄像头编号。")
            return
        self.status.set("正在连接摄像头…")
        self.run_task("connect", open_camera, device_id, mirror=True)

    def toggle_recording(self):
        if self.action == "record":
            self.stop_event.set()
            self.status.set("正在保存视频…")
            self.update_buttons()
            return
        name = datetime.now().strftime("test-%Y%m%d-%H%M%S-%f.avi")
        self.started = time.monotonic()
        self.stop_event.clear()
        self.status.set("正在录制")
        self.run_task("record", record_clip, self.stream, Path(self.directory.get()) / name,
                      seconds=None, stop_event=self.stop_event)

    def finish_task(self):
        job, action = self.job, self.action
        self.job = self.action = None
        try:
            result = job.result()
            if action == "connect":
                self.stream = result
                self.frame_id = 0
                self.status.set("已连接，可以开始录制。")
            elif action == "record":
                self.status.set(f"已保存 {result.name}")
            elif action == "disconnect":
                self.stream = None
                self.status.set(self.disconnect_reason or "摄像头已断开。")
                self.disconnect_reason = ""
        except Exception as exc:
            if action == "record":
                self.status.set(f"录像未保存：{exc}")
                if self.closing:
                    self.closing = self.release_requested = False
            else:
                self.status.set(str(exc))
        self.update_buttons()

    def preview(self):
        try:
            frame = self.stream.wait_for_frame(after_id=self.frame_id, timeout=0)
        except TimeoutError:
            return
        self.frame_id = frame.frame_id
        height, width = frame.bgr.shape[:2]
        cw, ch = self.canvas.winfo_width(), self.canvas.winfo_height()
        if cw < 2 or ch < 2:
            return
        scale = min(cw / width, ch / height, 1)
        image = frame.bgr
        if scale < 1:
            image = cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))),
                               interpolation=cv2.INTER_AREA)
        ok, ppm = cv2.imencode(".ppm", image)
        if not ok:
            raise RuntimeError("无法显示摄像头画面")
        self.photo = tk.PhotoImage(master=self.root, data=ppm.tobytes(), format="PPM")
        self.canvas.itemconfigure(self.picture, image=self.photo)
        self.canvas.coords(self.picture, cw // 2, ch // 2)
        self.size_label.configure(text=f"{width} × {height}")

    def request_close(self):
        self.closing = self.release_requested = True
        self.stop_event.set()
        self.status.set("正在保存并关闭…" if self.action == "record" else "正在关闭…")
        self.update_buttons()

    def tick(self):
        if self.job is not None and self.job.done():
            self.finish_task()
        if self.release_requested and self.job is None:
            self.release_requested = False
            if self.stream is not None:
                self.canvas.itemconfigure(self.picture, image="")
                self.size_label.configure(text="")
                self.run_task("disconnect", close_camera)
        if self.closing and self.job is None:
            self.worker.shutdown(wait=False)
            self.root.destroy()
            return
        if self.stream is not None and self.action != "disconnect" and not self.release_requested:
            try:
                self.preview()
            except (RuntimeError, cv2.error, tk.TclError) as exc:
                self.disconnect_reason = str(exc)
                self.status.set(self.disconnect_reason)
                self.release_requested = True
                self.stop_event.set()
                self.update_buttons()
        if self.action == "record":
            elapsed = int(time.monotonic() - self.started)
            self.timer.set(f"{elapsed // 60:02d}:{elapsed % 60:02d}")
        self.root.after(33, self.tick)


if __name__ == "__main__":
    window = tk.Tk()
    RecorderWindow(window)
    window.mainloop()
