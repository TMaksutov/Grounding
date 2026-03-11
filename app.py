import sys
import re
import numpy as np
import cv2
import torch
import time
import json
import threading
import tkinter as tk
import logging
import warnings
warnings.filterwarnings("ignore")
logging.getLogger("transformers.generation.utils").setLevel(logging.ERROR)
from PIL import Image
from transformers import pipeline, AutoProcessor

MODEL = "Qwen/Qwen3.5-4B"
device = "cuda"

print(f"Loading {MODEL} on {device}...")
processor = AutoProcessor.from_pretrained(MODEL, trust_remote_code=True)
def _no_think(fn):
    return lambda *a, **kw: fn(*a, **{**kw, "enable_thinking": False})
processor.tokenizer.apply_chat_template = _no_think(processor.tokenizer.apply_chat_template)
processor.apply_chat_template = _no_think(processor.apply_chat_template)
pipe = pipeline("image-text-to-text", model=MODEL, device=device, dtype=torch.float16, processor=processor)
print("Model loaded.")

SYSTEM_PROMPT = "Return bounding boxes scaled 0-1000 as JSON array: [{\"bbox_2d\": [xmin,ymin,xmax,ymax], \"label\": \"...\"}]. Return at most 5 objects. Return ONLY the JSON array, no markdown."
latest_raw = ""
image_quality = "256"
prompt = "chair"
latest_boxes = []
latest_crops = []
latest_inferred_frame = None
inference_fps = 0.0
running = True
latest_frame = None


class VideoStream:
    def __init__(self, src="input.mp4"):
        self.stream = cv2.VideoCapture(src)
        self.fps = self.stream.get(cv2.CAP_PROP_FPS) or 30.0
        self.frame_interval = 1.0 / self.fps
        self.grabbed, self.frame = self.stream.read()
        self.running = True
        print(f"Video source: {src} | FPS: {self.fps:.2f} | Frame interval: {self.frame_interval*1000:.1f}ms")

    def start(self):
        threading.Thread(target=self._update, daemon=True).start()
        return self

    def _update(self):
        while self.running:
            t0 = time.time()
            grabbed, frame = self.stream.read()
            if not grabbed:
                print("Video ended, looping back.")
                self.stream.set(cv2.CAP_PROP_POS_FRAMES, 0)
                grabbed, frame = self.stream.read()
            if grabbed:
                self.grabbed, self.frame = grabbed, frame
            elapsed = time.time() - t0
            sleep_time = self.frame_interval - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    def read(self):
        return self.grabbed, self.frame

    def release(self):
        self.running = False
        self.stream.release()


def parse_boxes(text: str) -> list:
    if '</think>' in text:
        text = text.split('</think>')[-1]
    text = text.strip()
    # Strip markdown code fences
    if text.startswith('```'):
        text = text.split('\n', 1)[-1]
    if text.endswith('```'):
        text = text.rsplit('```', 1)[0]
    text = text.strip()
    start, end = text.find('['), text.rfind(']')
    if start != -1 and end >= start:
        try:
            parsed = json.loads(text[start:end + 1])
            if not isinstance(parsed, list):
                return []
            # bbox_2d dict format: [{"bbox_2d": [x,y,x,y], "label": "..."}, ...]
            if parsed and isinstance(parsed[0], dict) and 'bbox_2d' in parsed[0]:
                return [[float(v) for v in item['bbox_2d']] for item in parsed if 'bbox_2d' in item and len(item['bbox_2d']) == 4]
            # Single flat box: [xmin, ymin, xmax, ymax]
            if len(parsed) == 4 and all(isinstance(v, (int, float)) for v in parsed):
                print(f"Single box detected, wrapping: {parsed}")
                return [[float(v) for v in parsed]]
            # Nested list format: [[x,y,x,y], ...]
            return [[float(v) for v in item] for item in parsed if isinstance(item, list) and len(item) == 4]
        except Exception:
            pass
    # Regex fallback: salvage complete bbox_2d entries from truncated JSON
    hits = re.findall(r'"bbox_2d"\s*:\s*\[(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\]', text)
    if hits:
        print(f"Regex fallback: recovered {len(hits)} boxes from truncated output")
        return [[float(v) for v in h] for h in hits]
    return []


def make_grid(crops, gh, gw):
    n = len(crops)
    if n == 0:
        return np.zeros((gh, gw, 3), dtype=np.uint8)
    if n == 1:   cols, rows = 1, 1
    elif n == 2: cols, rows = 1, 2
    elif n <= 4: cols, rows = 2, 2
    elif n <= 9: cols, rows = 3, 3
    else:        cols, rows = 4, 4
    crops = crops[:cols * rows]
    cell_w, cell_h = max(1, gw // cols), max(1, gh // rows)
    canvas = np.zeros((gh, gw, 3), dtype=np.uint8)
    for i, crop in enumerate(crops):
        r, c = divmod(i, cols)
        tile = cv2.resize(crop, (cell_w, cell_h))
        canvas[r * cell_h:(r + 1) * cell_h, c * cell_w:(c + 1) * cell_w] = tile
    return canvas


def detect(frame_pil: Image.Image, obj_prompt: str) -> list:
    global latest_raw
    messages = [{"role": "user", "content": [
        {"type": "image", "image": frame_pil},
        {"type": "text", "text": f"{SYSTEM_PROMPT}\n\nDetect: '{obj_prompt}'."}
    ]}]
    t_infer = time.time()
    out = pipe(text=messages, max_new_tokens=300, do_sample=False)
    infer_ms = (time.time() - t_infer) * 1000
    gt = out[0]['generated_text']
    txt = gt[-1]['content'] if isinstance(gt, list) else str(gt)
    tok_count = len(txt.split())
    tok_per_sec = tok_count / max(0.001, infer_ms / 1000)
    vram_used = torch.cuda.memory_allocated() / 1024**2
    vram_free = (torch.cuda.get_device_properties(0).total_memory - torch.cuda.memory_reserved()) / 1024**2
    print(f"[Infer] {infer_ms:.0f}ms | ~{tok_count} tokens | {tok_per_sec:.1f} tok/s | VRAM used={vram_used:.0f}MB free={vram_free:.0f}MB")
    latest_raw = txt
    print(f"Raw: {txt}")
    return parse_boxes(txt)


def detection_loop():
    global latest_boxes, latest_crops, latest_inferred_frame, inference_fps, prompt, image_quality
    while running:
        time.sleep(0.01)
        if latest_frame is None:
            continue
        t0 = time.time()
        cur_prompt, cur_quality = prompt, image_quality
        frame_copy = latest_frame.copy()
        t_resize = time.time()
        pil = Image.fromarray(cv2.cvtColor(frame_copy, cv2.COLOR_BGR2RGB))
        orig_size = pil.size
        if cur_quality != "No Resize":
            pil.thumbnail((int(cur_quality), int(cur_quality)), Image.Resampling.LANCZOS)
        print(f"[Frame] orig={orig_size} -> input={pil.size} | resize={( time.time()-t_resize)*1000:.1f}ms")
        boxes = detect(pil, cur_prompt)
        t_post = time.time()
        if prompt == cur_prompt and image_quality == cur_quality:
            latest_boxes = boxes
            h, w = frame_copy.shape[:2]
            # Draw all boxes+labels onto the frozen inference frame
            annotated = frame_copy.copy()
            crops = []
            for b in boxes:
                xmin = int(b[0] / 1000 * w)
                ymin = int(b[1] / 1000 * h)
                xmax = int(b[2] / 1000 * w)
                ymax = int(b[3] / 1000 * h)
                cv2.rectangle(annotated, (xmin, ymin), (xmax, ymax), (0, 255, 0), 2)
                (lw, lh), _ = cv2.getTextSize(cur_prompt, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(annotated, (xmin, ymin - lh - 8), (xmin + lw + 4, ymin), (0, 255, 0), -1)
                cv2.putText(annotated, cur_prompt, (xmin + 2, ymin - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
                # Crop +20% padding
                pad_x = int((xmax - xmin) * 0.20)
                pad_y = int((ymax - ymin) * 0.20)
                x1, y1 = max(0, xmin - pad_x), max(0, ymin - pad_y)
                x2, y2 = min(w, xmax + pad_x), min(h, ymax + pad_y)
                if x2 > x1 and y2 > y1:
                    crops.append(frame_copy[y1:y2, x1:x2].copy())
            latest_inferred_frame = annotated
            latest_crops = crops
            post_ms = (time.time() - t_post) * 1000
            total_ms = (time.time() - t0) * 1000
            print(f"[Done] boxes={len(boxes)} crops={len(crops)} | post={post_ms:.1f}ms | total={total_ms:.0f}ms | fps={1000/max(1,total_ms):.2f}")
        inference_fps = 1.0 / max(1e-5, time.time() - t0)


def ui_loop():
    root = tk.Tk()
    root.title("Grounding Control")
    root.geometry("500x580")
    root.attributes("-topmost", True)
    root.protocol("WM_DELETE_WINDOW", lambda: globals().update(running=False))

    fps_label = tk.Label(root, text="Inference FPS: 0.00", font=("Arial", 12, "bold"), fg="blue")
    fps_label.pack(pady=(10, 0))

    tk.Label(root, text="Image Quality (Max Size):", font=("Arial", 10, "bold")).pack(pady=(10, 0))
    quality_var = tk.StringVar(value=image_quality)
    tk.OptionMenu(root, quality_var, "No Resize", "1024", "768", "512", "256").pack(pady=5)

    tk.Label(root, text="Target Prompt:", font=("Arial", 10, "bold")).pack(pady=(10, 0))
    prompt_var = tk.StringVar(value=prompt)
    tk.Entry(root, textvariable=prompt_var, width=60).pack(pady=5)

    tk.Label(root, text="System Prompt:", font=("Arial", 10, "bold")).pack(pady=(10, 0))
    sys_text = tk.Text(root, height=6, width=60)
    sys_text.insert(tk.END, SYSTEM_PROMPT)
    sys_text.pack(pady=5)

    tk.Label(root, text="Raw Response:", font=("Arial", 10, "bold")).pack(pady=(10, 0))
    raw_text = tk.Text(root, height=6, width=60, state=tk.DISABLED)
    raw_text.pack(pady=5)

    def tick():
        global prompt, SYSTEM_PROMPT, latest_boxes, image_quality
        new_p = prompt_var.get()
        if new_p != prompt:
            prompt = new_p
            latest_boxes = []
        new_q = quality_var.get()
        if new_q != image_quality:
            image_quality = new_q
            latest_boxes = []
        new_sys = sys_text.get("1.0", tk.END).strip()
        if new_sys != SYSTEM_PROMPT:
            SYSTEM_PROMPT = new_sys
        raw_text.config(state=tk.NORMAL)
        raw_text.delete("1.0", tk.END)
        raw_text.insert(tk.END, latest_raw.strip())
        raw_text.config(state=tk.DISABLED)
        fps_label.config(text=f"Inference FPS: {inference_fps:.2f}")
        if running:
            root.after(200, tick)
        else:
            root.destroy()

    root.after(200, tick)
    root.mainloop()


if __name__ == '__main__':
    prompt = sys.argv[1] if len(sys.argv) > 1 else "person"
    print(f"Target: '{prompt}'. Starting...")

    cap = VideoStream("input.mp4").start()
    time.sleep(1)

    for win in ('Real-time Grounding', 'Detections', 'Crops Grid'):
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    threading.Thread(target=detection_loop, daemon=True).start()
    threading.Thread(target=ui_loop, daemon=True).start()

    win_w, win_h = 0, 0

    while running:
        ret, frame = cap.read()
        if ret and frame is not None:
            latest_frame = frame
            fh, fw = frame.shape[:2]
            # Set all windows to video frame size once
            if win_w != fw or win_h != fh:
                win_w, win_h = fw, fh
                for win in ('Real-time Grounding', 'Detections', 'Crops Grid'):
                    cv2.resizeWindow(win, fw, fh)
                print(f"Windows set to {fw}x{fh}")
            # Window 1: clean live feed
            cv2.imshow('Real-time Grounding', frame)
            # Window 2: frozen inference frame with all boxes+labels
            if latest_inferred_frame is not None:
                cv2.imshow('Detections', latest_inferred_frame)
            # Window 3: grid of all cropped objects
            grid = make_grid(latest_crops, fh, fw)
            cv2.imshow('Crops Grid', grid)
        cv2.waitKey(1)
        try:
            if cv2.getWindowProperty('Real-time Grounding', cv2.WND_PROP_VISIBLE) < 1:
                running = False
        except:
            running = False

    import os
    os._exit(0)