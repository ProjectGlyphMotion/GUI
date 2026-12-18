# Project GlyphMotion v5.0 🎯🌀

This project is a fully-featured desktop GUI application for relational multi-object detection and tracking powered by [YOLOv8](https://github.com/ultralytics/ultralytics) and the **GlyphMotion v5.0** engine. It lets users load videos, preview detections live side-by-side, customize bounding box colors and tracking settings, and export annotated videos—complete with original audio.

---

## 🚀 Features

- ✅ **GlyphMotion v5.0 Relational Tracking Engine** (YOLOv8 + BoT-SORT, 2-pass tracklet stitching, ReID, Witness Gossip & Cut Rescue)
- 🖼️ **Workstation GUI with Resizable Side-by-Side `INPUT` / `OUTPUT` Preview & Collapsible Console**
- 📈 **Live Header Hardware Monitor** (`CPU`, `RAM`, `GPU`, and `VRAM` via `psutil` + NVML)
- 📂 **Drag-and-Drop or File Picker for Input Videos** (with automatic metadata & upright first-frame preview)
- 🎨 **Customizable Bounding Box Colors (RGB & Color Picker)**
- ⚙️ **Unified Settings Dialog** (model, tracker, confidence, classes, v5.0 toggles, ROI, watermark & encoding)
- ⚡ **Automatic CUDA & NVENC Hardware Encoding** (`hevc_nvenc` / `h264_nvenc` with software fallback)
- 🔊 **Audio Preserved Using FFmpeg (if installed)**
- 🎬 **Processed Videos Gallery & Auto-Saved Output in Timestamped Folders**

## ✨ What's New in v5.0
- 🧠 **GlyphMotion v5.0 Engine:** Ported the full v5.0 relational tracking pipeline with 2-pass tracklet stitching, scene-cut rescue, witness gossip, and optional engine/profile switching (`python GUI.py -d`).
- 🖥️ **Workstation UI Overhaul:** Dark charcoal desktop layout with a resizable dual preview pane, collapsible timestamped console, inline hardware monitor, unified Settings dialog, and Processed Videos gallery.
- 🔲 **Interactive Region of Interest (ROI):** Draw a custom bounding box on the first frame of your video to restrict YOLOv8 tracking to a specific area. This dramatically reduces processing overhead and focuses your results.
- 📱 **Portrait Video Correction:** Automatically detects video rotation metadata and rotates mobile portrait videos to their correct orientation before processing.

---

## 🛠️ Setup

### 📋 Clone the Repository

```bash
git clone https://github.com/ProjectGlyphMotion/GUI && cd GUI
```

### 📦 Install Dependencies

```bash
pip install -r requirements.txt
```

On Linux, you may also need:
```bash
sudo apt install python3-pil.imagetk
```

> Ensure **FFmpeg** is installed and accessible from the command line.

### 🎮 GPU Acceleration (Optional but Recommended)

By default, `pip install torch` installs the **CPU-only** version. The app will still work on CPU, but tracking will be significantly slower.

To enable GPU acceleration, install **PyTorch with CUDA** from the [official PyTorch site](https://pytorch.org/get-started/locally/) based on your setup:

| CUDA Version | Install Command |
|---|---|
| CUDA 12.6 | `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126` |
| CUDA 12.8 | `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128` |
| CUDA 13.0 | `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130` |
| CPU Only | `pip install torch torchvision` (default) |

> **Not sure which CUDA version you have?** Run `nvcc --version` or `nvidia-smi` in your terminal.

> ⚠️ CUDA can be a pain in the 🍑 if you have a 30 or 40 series card — here is a [FIX](https://www.reddit.com/r/StableDiffusion/comments/13n16r7/cuda_not_available_fix_for_anybody_that_is/)

**Verify GPU is detected:**
```bash
python -c "import torch; print(torch.cuda.is_available())"
```

---

### 🚀 Launch the GUI:

```bash
python3 GUI.py
```

### 🖥️ Inside the GUI:

1. Browse or drag a `.mp4`, `.avi`, or `.mov` file into the window.
2. Select the desired bounding box color (RGB inputs or **Pick** color picker).
3. Optionally configure **Settings** or draw a **Select ROI** region on the first frame.
4. Click **▸ Start Tracking** and view exports anytime via **Processed Videos**.
---

## 👀 Preview

https://github.com/user-attachments/assets/e208aedc-7615-455f-9de9-25101d01d356

---

## 🖥️ UI Design

### Main Workspace
![Main Workspace](assets/ui_main.png)

### Tracking & Encoding Settings
![Tracking Settings](assets/ui_settings.png)

### Processed Videos
![Processed Videos](assets/ui_processed.png)
---

## 📂 Output

- Format: `<original_filename>_tracked.mp4`
- Saved under: `output/DD-MM-YYYY-HH-MM-SS/`
- If FFmpeg is available, original audio is preserved.

---

## ✅ [Example](https://drive.google.com/file/d/1LvyAFXvXy03LXBlhp-yG3kaQcWL1nHmM/view) Result

---

## 📃 License

MIT License © 2025 Sayan Sarkar & Shitij Halder

---

## ❤️ Credits

Made with love by **Sayan** and **Shitij**

This project is based on the [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics), an acclaimed real-time object detection and image segmentation model.
