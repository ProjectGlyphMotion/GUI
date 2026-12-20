import tkinter as tk
from tkinter import ttk, filedialog, messagebox, font as tkfont
from tkinterdnd2 import TkinterDnD, DND_FILES
from PIL import Image, ImageTk
from tkinter.colorchooser import askcolor
import argparse
import ctypes
import threading
import queue
import os
import subprocess
import sys
import cv2
import time

def resource_path(relative_path):
    """ Get absolute path to resource, works for dev and for PyInstaller """
    try:
        # PyInstaller creates a temp folder and stores path in _MEIPASS
        base_path = sys._MEIPASS
    except Exception:
        base_path = os.path.abspath(".")
    return os.path.join(base_path, relative_path)

# Specify the resources directory in the system path for imports
sys.path.append(resource_path("resources"))

# Path For Resources
logo_path = resource_path("resources/LOGO.png")
icon_path = resource_path("resources/Icon.ico")

# Import the tracking engine and shared defaults from resources/ot.py
try:
    import ot as ot_backend
    from ot import (
        DEFAULT_ALLOWED_CLASSES,
        DEFAULT_CONFIDENCE_THRESHOLD,
        DEFAULT_MODEL_PATH,
        DEFAULT_OUTPUT_VIDEO_PATH_MARKER,
        DEFAULT_ROI_OVERLAY_OPACITY,
        DEFAULT_ROI_SHOW_OVERLAY,
        DEFAULT_TRACKER_CONFIG,
        DEFAULT_V5_PROFILE,
        FFMPEG_CRF_VALUE,
        FFMPEG_PRESET,
        FFMPEG_VIDEO_CODEC,
        _ensure_runtime_imports,
        apply_frame_rotation,
        detect_engine_version_tag,
        normalize_input_video_path,
        open_video_capture,
        probe_system,
        resolve_video_rotation,
        run_pipeline,
    )
except ImportError as e:
    messagebox.showerror("Error", f"Could not import tracker engine from ot.py... Error: {e}")
    sys.exit(1)


# Dark charcoal workstation color palette
COL_BG           = "#0d0d0f"
COL_CANVAS       = "#08080a"
COL_SURFACE      = "#141417"
COL_PANEL        = "#18181b"
COL_INPUT        = "#111114"
COL_HOVER        = "#232328"
COL_PRESSED      = "#2c2c33"
COL_BORDER       = "#26262c"
COL_BORDER_SUB   = "#1d1d22"
COL_BORDER_HI    = "#36363f"
COL_BORDER_WARM  = "#472a16"
COL_SASH         = "#1f1f24"
COL_ACCENT       = "#ea6c15"
COL_ACCENT_HI    = "#f47d2a"
COL_ACCENT_DARK  = "#cf5b0c"
COL_ACCENT_TEXT  = "#f2914b"
COL_ACCENT_SOFT  = "#25170e"
COL_DANGER       = "#b83737"
COL_DANGER_HI    = "#cb4343"
COL_DANGER_DARK  = "#9d2d2d"
COL_DANGER_SOFT  = "#241314"
COL_DANGER_TEXT  = "#d86b6b"
COL_OK           = "#4ead7a"
COL_OK_SOFT      = "#112219"
COL_WARN         = "#d49b38"
COL_WARN_SOFT    = "#231c0f"
COL_ERR          = "#d86b6b"
COL_TEXT         = "#e4e4e7"
COL_TEXT_SEC     = "#a1a1aa"
COL_TEXT_DIM     = "#6e6e78"
COL_TEXT_MUTED   = "#50505a"
COL_CONSOLE_FG   = "#bdbdc6"
COL_DIS_BG       = "#151518"
COL_DIS_FG       = "#52525b"
COL_DIS_BD       = "#202026"

# Engine dropdown labels paired with their backend (engine, profile) keys
ENGINE_OPTIONS = (
    ("v5.0 — Flagship (BoT-SORT + 2-Pass Stitch)", "v5.0", "flagship"),
    ("v5.0 — Fast (ByteTrack + 2-Pass Stitch)", "v5.0", "fast"),
    ("v5.0 — Online (BoT-SORT + 1-Pass Real-Time)", "v5.0", "online"),
    ("v4.5 — TrackTrack-Fast + ROI HFDR (1-Pass)", "v4.5", "legacy_v45"),
    ("v4.0 — BoT-SORT GMC + FP32 (1-Pass)", "v4.0", "legacy_v40"),
)
ENGINE_LABELS = tuple(label for label, _eng, _prof in ENGINE_OPTIONS)
ENGINE_BY_LABEL = {label: (eng, prof) for label, eng, prof in ENGINE_OPTIONS}


# Match the Windows 10/11 title bar and frame border to the dark header
def _apply_dark_titlebar(win):
    if sys.platform != "win32":
        return
    try:
        win.update_idletasks()
        # Use the outer frame HWND so DWM styles the top-level window border
        hwnd = ctypes.windll.user32.GetParent(win.winfo_id()) or win.winfo_id()
        dwm = ctypes.windll.dwmapi.DwmSetWindowAttribute
        on = ctypes.c_int(1)
        if dwm(hwnd, 20, ctypes.byref(on), ctypes.sizeof(on)) != 0:
            dwm(hwnd, 19, ctypes.byref(on), ctypes.sizeof(on))
        # DWM expects COLORREF in 0x00BBGGRR order
        caption = ctypes.c_int(0x00171414)
        border = ctypes.c_int(0x002C2626)
        dwm(hwnd, 35, ctypes.byref(caption), ctypes.sizeof(caption))
        dwm(hwnd, 34, ctypes.byref(border), ctypes.sizeof(border))
    except Exception:
        pass


# Lightweight delayed hover tooltip clamped to the visible screen
class _Tooltip:
    def __init__(self, widget, text, font, delay=420):
        self.widget = widget
        self.text = text
        self.font = font
        self.delay = delay
        self._after_id = None
        self._tip = None
        widget.bind("<Enter>", self._schedule, add="+")
        widget.bind("<Leave>", self._hide, add="+")
        widget.bind("<ButtonPress>", self._hide, add="+")
        widget.bind("<Destroy>", self._hide, add="+")

    def _schedule(self, _event=None):
        self._cancel()
        if not self.text:
            return
        self._after_id = self.widget.after(self.delay, self._show)

    def _cancel(self):
        if self._after_id is not None:
            try:
                self.widget.after_cancel(self._after_id)
            except Exception:
                pass
            self._after_id = None

    def _show(self):
        self._after_id = None
        if self._tip is not None or not self.widget.winfo_exists() or not self.text:
            return
        x = self.widget.winfo_rootx() + 10
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 6
        tip = tk.Toplevel(self.widget)
        tip.wm_overrideredirect(True)
        tip.configure(bg=COL_BORDER_HI)
        tk.Label(tip, text=self.text, bg=COL_PANEL, fg=COL_TEXT, font=self.font, padx=8, pady=4, justify="left").pack(padx=1, pady=1)
        tip.update_idletasks()
        sw, sh = tip.winfo_screenwidth(), tip.winfo_screenheight()
        tw, th = tip.winfo_reqwidth(), tip.winfo_reqheight()
        x = max(8, min(x, sw - tw - 8))
        if y + th > sh - 8:
            y = max(8, self.widget.winfo_rooty() - th - 6)
        tip.wm_geometry(f"+{x}+{y}")
        self._tip = tip

    def _hide(self, _event=None):
        self._cancel()
        if self._tip is not None:
            try:
                self._tip.destroy()
            except Exception:
                pass
            self._tip = None


class App:
    def __init__(self, root, dev_mode=False):
        self.root = root
        self.dev_mode = bool(dev_mode)
        self.root.title("Project GlyphMotion")
        # Size and center the window to fit comfortably within the current display
        scr_w = self.root.winfo_screenwidth()
        scr_h = self.root.winfo_screenheight()
        win_w = min(1240, max(960, scr_w - 64))
        win_h = min(780, max(620, scr_h - 80))
        pos_x = max(0, (scr_w - win_w) // 2)
        pos_y = max(0, (scr_h - win_h - 40) // 2)
        self.root.geometry(f"{win_w}x{win_h}+{pos_x}+{pos_y}")
        self.root.minsize(980 if self.dev_mode else 860, 620)
        self.root.resizable(True, True)
        self.root.configure(bg=COL_BG)

        try:
            self.root.iconbitmap(icon_path)
        except Exception as e:
            print(f"[WARNING] Icon.ico not found or could not be loaded: {e}. Skipping icon display.")

        self._init_fonts()
            

        # Tkinter variables bound to toolbar and settings controls
        self.video_path = tk.StringVar()
        self.r_val = tk.StringVar(value="0")
        self.g_val = tk.StringVar(value="255")
        self.b_val = tk.StringVar(value="0")
        self.watermark_enabled = tk.BooleanVar(value=True)
        self.roi_bbox = None  # (x, y, w, h) or None

        self.model_var = tk.StringVar(value=DEFAULT_MODEL_PATH)
        self.output_video_var = tk.StringVar(value=DEFAULT_OUTPUT_VIDEO_PATH_MARKER)
        default_engine_label = next(
            (label for label, _eng, prof in ENGINE_OPTIONS if prof == DEFAULT_V5_PROFILE),
            ENGINE_OPTIONS[0][0],
        )
        self.engine_var = tk.StringVar(value=default_engine_label)
        self.tracker_var = tk.StringVar(value=DEFAULT_TRACKER_CONFIG or "auto")
        self.conf_var = tk.StringVar(value=str(DEFAULT_CONFIDENCE_THRESHOLD))
        self.classes_var = tk.StringVar(value=", ".join(DEFAULT_ALLOWED_CLASSES))
        self.stitch_var = tk.StringVar(value="auto")
        self.witness_gossip_var = tk.BooleanVar(value=True)
        self.constellation_var = tk.BooleanVar(value=True)
        self.use_nvenc_var = tk.BooleanVar(value=True)
        self.codec_var = tk.StringVar(value=FFMPEG_VIDEO_CODEC)
        self.preset_var = tk.StringVar(value=FFMPEG_PRESET)
        self.crf_var = tk.StringVar(value=str(FFMPEG_CRF_VALUE))
        self.roi_enabled_var = tk.BooleanVar(value=False)
        self.roi_x_var = tk.StringVar(value="0.0")
        self.roi_y_var = tk.StringVar(value="0.0")
        self.roi_w_var = tk.StringVar(value="1.0")
        self.roi_h_var = tk.StringVar(value="1.0")
        self.roi_show_overlay_var = tk.BooleanVar(value=DEFAULT_ROI_SHOW_OVERLAY)
        self.roi_overlay_opacity_var = tk.StringVar(value=str(DEFAULT_ROI_OVERLAY_OPACITY))
        self.preview_enabled_var = tk.BooleanVar(value=True)
        self.use_gpu_var = tk.BooleanVar(value=True)
        self.adaptive_hfdr_var = tk.BooleanVar(value=False)
        self.adaptive_unsharp_var = tk.BooleanVar(value=False)
        self.status_var = tk.StringVar(value="Ready")
        self.pct_var = tk.StringVar(value="")
        self.status_file_var = tk.StringVar(value="No source selected")
        self.input_info_var = tk.StringVar(value="No source")
        self.output_info_var = tk.StringVar(value="Standby")
        self.console_meta_var = tk.StringVar(value="0 lines")

        # Shared state passed between background worker threads and the main UI loop
        self.settings_win = None
        self._v5_only_widgets = []
        self._latest_progress = None
        self._latest_sysmon = None
        self._pending_video_probe = None
        self._pending_finish = None
        self._progress_lock = threading.Lock()
        self._startup_done = threading.Event()
        self._closing = threading.Event()
        self._probe_seq = 0
        self._probe_after_id = None
        self._last_probed_path = ""
        self._video_meta_dims = ""
        self._last_frames = {"input": None, "output": None}
        self._resize_after_ids = {"input": None, "output": None}
        self._output_has_frame = False
        self._console_collapsed = False
        self._console_saved_h = 160
        self._console_lines = 0
        self._console_paused = False
        self._auto_scroll = True
        self._split_initialized = False
        self._drag_active = False

        self.tracker_running = False
        self.output_queue = queue.Queue()
        self.raw_frame_queue = queue.Queue(maxsize=2)
        self.processed_frame_queue = queue.Queue(maxsize=2)

        self.video_playback_thread = None
        self.stop_event = threading.Event()
        self.video_frame_delay_ms = 10


        # Load and resize the header brand mark
        try:
            self.logo_img = Image.open(logo_path).convert("RGBA").resize((24, 24), Image.LANCZOS)
            self.logo_photo = ImageTk.PhotoImage(self.logo_img)
        except FileNotFoundError:
            self.output_queue.put(f"[WARNING] LOGO.png not found at {logo_path}. Skipping logo display.")
            self.logo_photo = None

        self.setup_styles()
        self.create_widgets()
        # Register window-wide drag-and-drop for video files
        self.root.drop_target_register(DND_FILES)
        self.root.dnd_bind("<<Drop>>", self.on_drop)
        for ev, cb in (("<<DropEnter>>", self._on_drag_enter), ("<<DropLeave>>", self._on_drag_leave)):
            try:
                self.root.dnd_bind(ev, cb)
            except Exception:
                pass
        for var in (self.r_val, self.g_val, self.b_val):
            var.trace_add("write", self._update_color_swatch)
        self._update_color_swatch()
        self.video_path.trace_add("write", self._on_video_path_changed)
        _apply_dark_titlebar(self.root)
        # Position splitters after Tk finishes the initial layout pass
        self.root.after(20, self._init_pane_sashes)
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.poll_output_queue()
        self.poll_video_frames()
        # Snapshot Tk vars on the main thread before starting background probes
        threading.Thread(
            target=self._run_startup_check,
            args=(self._selected_engine_profile()[1], self.model_var.get()),
            daemon=True,
        ).start()
        threading.Thread(target=self._sysmon_loop, daemon=True).start()

    # Pick the cleanest installed UI and monospace font families
    def _init_fonts(self):
        try:
            avail = set(tkfont.families(self.root))
        except Exception:
            avail = set()
        disp_semi = next((f for f in ("Inter SemiBold", "Geist SemiBold", "Segoe UI Semibold", "Segoe UI") if f in avail), "Segoe UI")
        disp = next((f for f in ("Inter", "Geist", "Segoe UI Variable Display", "Segoe UI") if f in avail), "Segoe UI")
        ui = next((f for f in ("Inter", "Geist", "Segoe UI Variable Text", "Segoe UI") if f in avail), "Segoe UI")
        ui_semi = next((f for f in ("Inter Medium", "Inter SemiBold", "Geist Medium", "Segoe UI Variable Text Semibold", "Segoe UI Semibold", "Segoe UI") if f in avail), "Segoe UI")
        ui_sm = next((f for f in ("Inter", "Geist", "Segoe UI Variable Small", "Segoe UI Variable Text", "Segoe UI") if f in avail), "Segoe UI")
        mono = next((f for f in ("JetBrains Mono", "Geist Mono", "Cascadia Mono", "Consolas") if f in avail), "Consolas")
        mono_semi = next((f for f in ("JetBrains Mono Medium", "Cascadia Mono SemiBold", "Cascadia Mono", "Consolas") if f in avail), "Consolas")
        self.font_brand = (disp_semi, 12)
        self.font_brand_light = (disp, 12)
        self.font_title = (disp_semi, 11)
        self.font_section = (ui_semi, 9)
        self.font_eyebrow = (ui_semi, 8)
        self.font_heading = (ui_semi, 9)
        self.font_label = (ui, 9)
        self.font_small = (ui, 9)
        self.font_subtitle = (ui_sm, 8)
        self.font_button = (ui, 9)
        self.font_button_primary = (ui_semi, 9)
        self.font_console = (mono, 8)
        self.font_console_semi = (mono_semi, 8)
        self.font_mono_sm = (mono, 8)
        self.font_mono_semi = (mono_semi, 8)
        self.font_mono_input = (mono, 9)
        self.font_footer = (ui_sm, 8)
        self.font_empty_title = (ui_semi, 10)

    def _tip(self, widget, text):
        return _Tooltip(widget, text, self.font_footer)

    # Configure clam ttk styles for buttons, comboboxes, progress bar, and scrollbars
    def setup_styles(self):
        self.style = ttk.Style(self.root)
        try:
            self.style.theme_use("clam")
        except Exception:
            self.style.theme_use("default")

        # Omit Button.focus from the layout to avoid dotted focus rectangles
        btn_layout = [
            ("Button.border", {
                "sticky": "nswe",
                "border": "1",
                "children": [("Button.padding", {
                    "sticky": "nswe",
                    "children": [("Button.label", {"sticky": "nswe"})],
                })],
            }),
        ]
        btn_specs = {
            "Primary.TButton": (
                self.font_button_primary, (14, 5),
                COL_ACCENT, "#0d0d0f", COL_ACCENT,
                COL_ACCENT_HI, COL_ACCENT_HI,
                COL_ACCENT_DARK, COL_ACCENT_DARK,
                COL_DIS_BG, COL_DIS_FG, COL_DIS_BD,
            ),
            "Secondary.TButton": (
                self.font_button, (11, 5),
                "#1e1e23", COL_TEXT, COL_BORDER_HI,
                "#27272e", "#454550",
                "#303038", "#4e4e5a",
                COL_DIS_BG, COL_DIS_FG, COL_DIS_BD,
            ),
            "Compact.TButton": (
                self.font_button, (9, 4),
                "#1e1e23", COL_TEXT, COL_BORDER_HI,
                "#27272e", "#454550",
                "#303038", "#4e4e5a",
                COL_DIS_BG, COL_DIS_FG, COL_DIS_BD,
            ),
            "Danger.TButton": (
                self.font_button, (11, 5),
                COL_DANGER, "#fafafa", COL_DANGER,
                COL_DANGER_HI, COL_DANGER_HI,
                COL_DANGER_DARK, COL_DANGER_DARK,
                "#171213", "#644446", "#261b1c",
            ),
            "SubtleDanger.TButton": (
                self.font_button, (9, 4),
                "#1f1516", COL_DANGER_TEXT, "#3a2224",
                "#2c1a1c", "#542d30",
                "#381f22", "#68363a",
                COL_DIS_BG, COL_DIS_FG, COL_DIS_BD,
            ),
            "Ghost.TButton": (
                self.font_footer, (6, 2),
                COL_SURFACE, COL_TEXT_SEC, COL_SURFACE,
                COL_HOVER, COL_BORDER,
                COL_PRESSED, COL_BORDER_HI,
                COL_SURFACE, COL_TEXT_MUTED, COL_SURFACE,
            ),
        }
        for name, (fnt, pad, bg, fg, bd, hbg, hbd, pbg, pbd, dbg, dfg, dbd) in btn_specs.items():
            self.style.layout(name, btn_layout)
            # width=0 disables clam's default 10-character minimum button width
            self.style.configure(name,
                font=fnt, padding=pad, width=0, anchor="center",
                background=bg, foreground=fg, bordercolor=bd,
                lightcolor=bg, darkcolor=bg, borderwidth=1, relief="solid",
            )
            self.style.map(name,
                background=[("disabled", dbg), ("pressed", pbg), ("active", hbg)],
                foreground=[("disabled", dfg), ("pressed", fg), ("active", fg)],
                bordercolor=[("disabled", dbd), ("pressed", pbd), ("focus", COL_ACCENT), ("active", hbd)],
                lightcolor=[("disabled", dbg), ("pressed", pbg), ("active", hbg)],
                darkcolor=[("disabled", dbg), ("pressed", pbg), ("active", hbg)],
            )

        self.style.configure("Custom.Horizontal.TProgressbar",
            troughcolor=COL_BORDER_SUB,
            background=COL_ACCENT,
            bordercolor=COL_BORDER_SUB,
            lightcolor=COL_ACCENT,
            darkcolor=COL_ACCENT,
            borderwidth=0,
            thickness=3,
            pbarrelief="flat",
            troughrelief="flat",
        )
        self.style.configure("Custom.TCombobox",
            fieldbackground=COL_INPUT,
            background=COL_INPUT,
            foreground=COL_TEXT,
            arrowcolor=COL_TEXT_DIM,
            arrowsize=11,
            bordercolor=COL_BORDER_HI,
            lightcolor=COL_INPUT,
            darkcolor=COL_INPUT,
            focusfill=COL_INPUT,
            selectbackground=COL_INPUT,
            selectforeground=COL_TEXT,
            insertcolor=COL_ACCENT,
            borderwidth=1,
            relief="flat",
            padding=(8, 4),
        )
        self.style.map("Custom.TCombobox",
            fieldbackground=[("disabled", COL_DIS_BG), ("readonly", COL_INPUT)],
            background=[("disabled", COL_DIS_BG), ("active", COL_HOVER), ("hover", COL_HOVER)],
            foreground=[("disabled", COL_DIS_FG), ("readonly", COL_TEXT)],
            bordercolor=[("disabled", COL_DIS_BD), ("focus", COL_ACCENT), ("hover", "#484854")],
            arrowcolor=[("disabled", COL_DIS_FG), ("active", COL_TEXT), ("hover", COL_TEXT_SEC)],
            selectbackground=[("readonly", COL_INPUT)],
            selectforeground=[("readonly", COL_TEXT)],
        )
        # Arrowless dark scrollbar for the console and gallery
        self.style.layout("Dark.Vertical.TScrollbar", [
            ("Vertical.Scrollbar.trough", {
                "sticky": "ns",
                "children": [("Vertical.Scrollbar.thumb", {"expand": "1", "sticky": "nswe"})],
            }),
        ])
        self.style.configure("Dark.Vertical.TScrollbar",
            troughcolor=COL_CANVAS,
            background="#26262d",
            bordercolor=COL_CANVAS,
            lightcolor="#26262d",
            darkcolor="#26262d",
            borderwidth=2,
            relief="flat",
            width=9,
        )
        self.style.map("Dark.Vertical.TScrollbar",
            background=[("pressed", COL_ACCENT), ("active", "#3e3e48")],
            lightcolor=[("pressed", COL_ACCENT), ("active", "#3e3e48")],
            darkcolor=[("pressed", COL_ACCENT), ("active", "#3e3e48")],
        )
        self.root.option_add("*TCombobox*Listbox.background", COL_PANEL)
        self.root.option_add("*TCombobox*Listbox.foreground", COL_TEXT)
        self.root.option_add("*TCombobox*Listbox.selectBackground", COL_ACCENT)
        self.root.option_add("*TCombobox*Listbox.selectForeground", "#0d0d0f")
        self.root.option_add("*TCombobox*Listbox.font", self.font_small)

    # Helpers

    def _set_button_state(self, btn, enabled):
        btn.configure(state=tk.NORMAL if enabled else tk.DISABLED, cursor="hand2" if enabled else "arrow")

    def _make_button(self, parent, text, command, variant="secondary", state=tk.NORMAL, tooltip=None, **kwargs):
        style_map = {
            "primary": "Primary.TButton",
            "secondary": "Secondary.TButton",
            "compact": "Compact.TButton",
            "danger": "Danger.TButton",
            "subtle_danger": "SubtleDanger.TButton",
            "ghost": "Ghost.TButton",
        }
        btn = ttk.Button(
            parent, text=text, command=command,
            style=style_map[variant], state=state,
            cursor="hand2" if state != tk.DISABLED else "arrow",
            **kwargs,
        )
        if tooltip:
            self._tip(btn, tooltip)
        return btn

    def _make_entry(self, parent, textvariable=None, width=40, font=None, tooltip=None, **kwargs):
        ent = tk.Entry(parent, textvariable=textvariable, width=width,
            bg=COL_INPUT, fg=COL_TEXT, insertbackground=COL_ACCENT, insertwidth=1,
            selectbackground=COL_ACCENT_SOFT, selectforeground=COL_TEXT,
            relief=tk.FLAT, bd=4, font=font or self.font_label,
            highlightthickness=1, highlightbackground=COL_BORDER_HI,
            highlightcolor=COL_ACCENT, **kwargs)
        ent.bind("<Enter>", lambda _e, w=ent: w.focus_get() is not w and w.config(highlightbackground="#484854"), add="+")
        ent.bind("<Leave>", lambda _e, w=ent: w.focus_get() is not w and w.config(highlightbackground=COL_BORDER_HI), add="+")
        if tooltip:
            self._tip(ent, tooltip)
        return ent

    def _vsep(self, parent, bg=COL_BORDER, height=18, padx=8, pady=0):
        sep = tk.Frame(parent, bg=bg, width=1, height=height)
        sep.pack(side="left", padx=padx, pady=pady)
        return sep

    # Keep the box color swatch in sync with the RGB inputs
    def _update_color_swatch(self, *_args):
        swatch = getattr(self, "color_swatch", None)
        if swatch is None or not swatch.winfo_exists():
            return
        try:
            r, g, b = int(self.r_val.get()), int(self.g_val.get()), int(self.b_val.get())
            if not all(0 <= c <= 255 for c in (r, g, b)):
                raise ValueError
            swatch.config(bg=f"#{r:02x}{g:02x}{b:02x}", text="")
        except Exception:
            swatch.config(bg=COL_INPUT, text="!", fg=COL_ERR)

    def _set_run_badge(self, label, fg, bg, border):
        self.state_pill.config(text=f"●  {label}", fg=fg, bg=bg, highlightbackground=border)

    # Poll host CPU, RAM, and NVIDIA GPU/VRAM on a daemon thread so the UI never stalls
    def _sysmon_loop(self):
        # Wait for the startup probe so telemetry init does not race
        self._startup_done.wait(timeout=5.0)
        if self._closing.is_set():
            return
        try:
            ot_backend._init_lightweight_telemetry()
        except Exception:
            pass
        if ot_backend.PSUTIL_AVAILABLE and ot_backend.psutil is not None:
            try:
                ot_backend.psutil.cpu_percent(interval=None)
            except Exception:
                pass
        # Load NVML directly when pynvml isn't installed to avoid spawning nvidia-smi
        nvml_lib = None
        nvml_handle = None
        nvml_inited = False
        if not (ot_backend.PYNVML_AVAILABLE and ot_backend._PYNVML_HANDLE is not None):
            try:
                lib = ctypes.WinDLL("nvml.dll") if sys.platform == "win32" else ctypes.CDLL("libnvidia-ml.so.1")
                lib.nvmlInit_v2.restype = ctypes.c_int
                lib.nvmlShutdown.restype = ctypes.c_int
                lib.nvmlDeviceGetHandleByIndex_v2.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)]
                lib.nvmlDeviceGetHandleByIndex_v2.restype = ctypes.c_int
                lib.nvmlDeviceGetUtilizationRates.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
                lib.nvmlDeviceGetUtilizationRates.restype = ctypes.c_int
                lib.nvmlDeviceGetMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
                lib.nvmlDeviceGetMemoryInfo.restype = ctypes.c_int
                if lib.nvmlInit_v2() == 0:
                    nvml_inited = True
                    handle = ctypes.c_void_p()
                    if lib.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(handle)) == 0:
                        nvml_lib = lib
                        nvml_handle = handle
                    else:
                        lib.nvmlShutdown()
                        nvml_inited = False
            except Exception:
                nvml_lib = None
                nvml_handle = None
        smi_ok = True
        last_gpu = None
        gpu_misses = 0
        nvml_util = (ctypes.c_uint * 2)()
        nvml_mem = (ctypes.c_ulonglong * 3)()
        try:
            if self._closing.wait(0.35):
                return
            while not self._closing.is_set():
                cpu_pct = None
                ram_pct = None
                gpu_pct = None
                vram_pct = None
                vram_text = None
                if ot_backend.PSUTIL_AVAILABLE and ot_backend.psutil is not None:
                    try:
                        cpu_pct = float(ot_backend.psutil.cpu_percent(interval=None))
                        ram_pct = float(ot_backend.psutil.virtual_memory().percent)
                    except Exception:
                        pass
                if ot_backend.PYNVML_AVAILABLE and ot_backend._PYNVML_HANDLE is not None:
                    try:
                        rates = ot_backend.pynvml.nvmlDeviceGetUtilizationRates(ot_backend._PYNVML_HANDLE)
                        mem = ot_backend.pynvml.nvmlDeviceGetMemoryInfo(ot_backend._PYNVML_HANDLE)
                        gpu_pct = float(rates.gpu)
                        used_mb = mem.used / (1024.0 * 1024.0)
                        tot_mb = max(1.0, mem.total / (1024.0 * 1024.0))
                        vram_pct = (used_mb / tot_mb) * 100.0
                        vram_text = self._fmt_vram(used_mb)
                    except Exception:
                        pass
                elif nvml_lib is not None and nvml_handle is not None:
                    try:
                        if (
                            nvml_lib.nvmlDeviceGetUtilizationRates(nvml_handle, nvml_util) == 0
                            and nvml_lib.nvmlDeviceGetMemoryInfo(nvml_handle, nvml_mem) == 0
                        ):
                            gpu_pct = float(nvml_util[0])
                            used_mb = nvml_mem[2] / (1024.0 * 1024.0)
                            tot_mb = max(1.0, nvml_mem[0] / (1024.0 * 1024.0))
                            vram_pct = (used_mb / tot_mb) * 100.0
                            vram_text = self._fmt_vram(used_mb)
                    except Exception:
                        pass
                elif smi_ok:
                    # Fall back to nvidia-smi only if NVML could not be loaded
                    try:
                        res = subprocess.run(
                            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
                            capture_output=True, text=True, timeout=3.0,
                            creationflags=ot_backend._SUBPROC_FLAGS,
                        )
                        if res.returncode == 0 and res.stdout.strip():
                            parts = [p.strip() for p in res.stdout.strip().splitlines()[0].split(",")]
                            if len(parts) >= 3:
                                gpu_pct = float(parts[0])
                                used_mb = float(parts[1])
                                tot_mb = max(1.0, float(parts[2]))
                                vram_pct = (used_mb / tot_mb) * 100.0
                                vram_text = self._fmt_vram(used_mb)
                    except FileNotFoundError:
                        smi_ok = False
                    except Exception:
                        pass
                # Hold the last GPU reading across brief misses so the header doesn't flicker
                if gpu_pct is not None and vram_pct is not None:
                    last_gpu = (gpu_pct, vram_pct, vram_text)
                    gpu_misses = 0
                elif last_gpu is not None:
                    gpu_misses += 1
                    if gpu_misses < 3:
                        gpu_pct, vram_pct, vram_text = last_gpu
                    else:
                        last_gpu = None
                with self._progress_lock:
                    self._latest_sysmon = (cpu_pct, ram_pct, gpu_pct, vram_pct, vram_text)
                if self._closing.wait(1.5):
                    return
        finally:
            if nvml_inited and nvml_lib is not None:
                try:
                    nvml_lib.nvmlShutdown()
                except Exception:
                    pass

    @staticmethod
    def _fmt_vram(used_mb):
        if used_mb >= 10240.0:
            return f"{used_mb / 1024.0:.0f}G"
        if used_mb >= 1024.0:
            return f"{used_mb / 1024.0:.1f}G"
        return f"{used_mb:.0f}M"

    def _update_sysmon(self, sample):
        cpu_pct, ram_pct, gpu_pct, vram_pct, vram_text = sample
        # Reveal GPU and VRAM cells only once a valid GPU reading arrives
        if (gpu_pct is not None or vram_pct is not None) and not self._sysmon_gpu_shown:
            self._sysmon_gpu_shown = True
            for w, is_sep in self._sysmon_gpu_widgets:
                if is_sep:
                    w.pack(side="left", fill="y", pady=7)
                else:
                    w.pack(side="left", padx=8, pady=4)
        self._set_sysmon_cell("cpu", f"{cpu_pct:2.0f}%" if cpu_pct is not None else "--%", cpu_pct)
        self._set_sysmon_cell("ram", f"{ram_pct:2.0f}%" if ram_pct is not None else "--%", ram_pct)
        if self._sysmon_gpu_shown:
            self._set_sysmon_cell("gpu", f"{gpu_pct:2.0f}%" if gpu_pct is not None else "--%", gpu_pct)
            self._set_sysmon_cell("vram", vram_text if vram_text is not None else "--", vram_pct)

    def _set_sysmon_cell(self, key, text, pct):
        val_lbl, bar_fill = self._sysmon_cells[key]
        if pct is None:
            val_lbl.config(text=text, fg=COL_TEXT_DIM)
            bar_fill.place_forget()
            return
        clamped = max(0.0, min(100.0, pct))
        if clamped >= 85.0:
            val_fg, bar_bg = COL_ERR, COL_ERR
        elif clamped >= 70.0:
            val_fg, bar_bg = COL_WARN, COL_WARN
        else:
            val_fg, bar_bg = COL_TEXT, COL_ACCENT
        val_lbl.config(text=text, fg=val_fg)
        bar_fill.config(bg=bar_bg)
        bar_fill.place(x=0, y=0, relheight=1.0, relwidth=max(0.03 if clamped > 0 else 0.0, clamped / 100.0))

    def choose_color(self):
        try:
            initial = (
                max(0, min(255, int(self.r_val.get()))),
                max(0, min(255, int(self.g_val.get()))),
                max(0, min(255, int(self.b_val.get()))),
            )
        except Exception:
            initial = (0, 255, 0)
        color = askcolor(title="Select Box Color", initialcolor=initial)
        if color[0]:
            r, g, b = map(int, color[0])
            self.r_val.set(str(r))
            self.g_val.set(str(g))
            self.b_val.set(str(b))

    # Probe FFmpeg, NVENC, and GPU support once in the background at launch
    def _run_startup_check(self, prof, model_path):
        try:
            tag = detect_engine_version_tag(v5_profile=prof)
            probe_system(tag, prof, model_path, use_nvenc=True, load_imports=False, log_cb=self.output_queue.put)
        except Exception as e:
            self.output_queue.put(f"⚠️ [WARNING] Startup check failed: {e}")
        finally:
            self._startup_done.set()
        # Pre-load torch, torchvision, scipy, and ultralytics while the user picks a video
        try:
            _ensure_runtime_imports(silent=True)
        except Exception:
            pass

    def _selected_engine_profile(self):
        return ENGINE_BY_LABEL.get(self.engine_var.get(), ENGINE_OPTIONS[0][1:])

    def _on_engine_changed(self, _event=None):
        self._refresh_v5_widget_states()

    # Disable v5.0-only settings when a legacy v4.x engine is chosen
    def _refresh_v5_widget_states(self):
        is_legacy = self._selected_engine_profile()[1] in ("legacy_v45", "legacy_v40")
        alive = []
        for widget, active_state in self._v5_only_widgets:
            if widget.winfo_exists():
                widget.config(state="disabled" if is_legacy else active_state)
                alive.append((widget, active_state))
        self._v5_only_widgets = alive

    # Keep the ROI badge and Clear ROI button aligned with the current ROI state
    def _sync_roi_status(self):
        if self.roi_enabled_var.get():
            if self.roi_bbox:
                rx, ry, rw, rh = self.roi_bbox
                txt = f"ROI: {rw}×{rh} @ ({rx},{ry})"
            else:
                txt = f"ROI: ({self.roi_x_var.get()},{self.roi_y_var.get()}) {self.roi_w_var.get()}×{self.roi_h_var.get()}"
            self.roi_status_label.config(
                text=txt, fg=COL_ACCENT_TEXT, bg=COL_ACCENT_SOFT,
                highlightthickness=1, highlightbackground=COL_BORDER_WARM,
                padx=8, pady=3,
            )
            self._set_button_state(self.roi_clear_button, True)
        else:
            self.roi_status_label.config(
                text="", fg=COL_TEXT_DIM, bg=COL_PANEL,
                highlightthickness=0, padx=0, pady=0,
            )
            self._set_button_state(self.roi_clear_button, False)

    def _browse_model(self):
        path = filedialog.askopenfilename(title="Select Model File", filetypes=[("Model files", "*.pt *.onnx *.engine"), ("All files", "*.*")])
        if path:
            self.model_var.set(path)

    def _browse_output_video(self):
        path = filedialog.asksaveasfilename(title="Save Output Video As", defaultextension=".mp4", filetypes=[("MP4 video", "*.mp4")])
        if path:
            self.output_video_var.set(path)

    def _make_check(self, parent, text, variable, command=None, bg=COL_BG, tooltip=None):
        chk = tk.Checkbutton(
            parent, text=text, variable=variable, command=command,
            bg=bg, fg=COL_TEXT, selectcolor=COL_INPUT,
            activebackground=bg, activeforeground=COL_TEXT,
            disabledforeground=COL_DIS_FG, font=self.font_small,
            highlightthickness=0, bd=0, cursor="hand2",
        )
        if tooltip:
            self._tip(chk, tooltip)
        return chk

    def _make_combo(self, parent, variable, values, width=14, state="readonly", tooltip=None):
        cb = ttk.Combobox(parent, textvariable=variable, values=values, width=width, state=state, style="Custom.TCombobox", font=self.font_small)
        if tooltip:
            self._tip(cb, tooltip)
        return cb

    def _make_modal_header(self, win, title, subtitle=None):
        hdr = tk.Frame(win, bg=COL_SURFACE)
        hdr.pack(fill="x")
        inner = tk.Frame(hdr, bg=COL_SURFACE)
        inner.pack(fill="x", padx=18, pady=12)
        tk.Label(inner, text=title, fg=COL_TEXT, bg=COL_SURFACE, font=self.font_title).pack(side="left")
        if subtitle:
            tk.Label(inner, text=subtitle, fg=COL_TEXT_DIM, bg=COL_SURFACE, font=self.font_subtitle).pack(side="left", padx=(10, 0), pady=(2, 0))
        tk.Frame(win, bg=COL_BORDER, height=1).pack(fill="x")
        return inner

    def _center_over_root(self, win):
        win.update_idletasks()
        rw, rh = self.root.winfo_width(), self.root.winfo_height()
        rx, ry = self.root.winfo_rootx(), self.root.winfo_rooty()
        ww, wh = win.winfo_reqwidth(), win.winfo_reqheight()
        sw, sh = win.winfo_screenwidth(), win.winfo_screenheight()
        x = max(8, min(rx + (rw - ww) // 2, sw - ww - 8))
        y = max(8, min(ry + (rh - wh) // 2, sh - wh - 40))
        win.geometry(f"+{x}+{y}")

    # Open the settings dialog or bring the existing one to the front
    def open_settings(self):
        if self.tracker_running:
            return
        if self.settings_win is not None and self.settings_win.winfo_exists():
            self.settings_win.lift()
            self.settings_win.focus_force()
            return

        win = tk.Toplevel(self.root)
        self.settings_win = win
        self._v5_only_widgets = []
        win.title("Settings — Project GlyphMotion")
        win.configure(bg=COL_BG)
        win.resizable(False, False)
        win.transient(self.root)
        try:
            win.iconbitmap(icon_path)
        except Exception:
            pass

        self._make_modal_header(
            win, "Settings",
            "Model, engine, ROI & encoding" if self.dev_mode else "Model, tracking, ROI & encoding",
        )

        body = tk.Frame(win, bg=COL_BG)
        body.pack(fill=tk.BOTH, expand=True, padx=18, pady=(14, 10))
        body.grid_columnconfigure(0, weight=1)

        def section(row_idx, title, first=False):
            wrap = tk.Frame(body, bg=COL_BG)
            wrap.grid(row=row_idx, column=0, sticky="ew")
            if not first:
                tk.Frame(wrap, bg=COL_BORDER, height=1).pack(fill="x", pady=(10, 12))
            tk.Label(wrap, text=title, fg=COL_TEXT, bg=COL_BG, font=self.font_section).pack(anchor="w", pady=(0, 8))
            return wrap

        io_sec = section(0, "Model & Output", first=True)
        r_mod = tk.Frame(io_sec, bg=COL_BG)
        r_mod.pack(fill="x", pady=(0, 6))
        tk.Label(r_mod, text="Model", fg=COL_TEXT_SEC, bg=COL_BG, font=self.font_small, width=12, anchor="w").pack(side="left")
        self._make_entry(r_mod, textvariable=self.model_var, width=42, tooltip="Path to YOLOv8 weights (.pt, .onnx, .engine)").pack(side="left", fill="x", expand=True, padx=(0, 6))
        self._make_button(r_mod, "Browse", self._browse_model, variant="compact").pack(side="left")

        r_out = tk.Frame(io_sec, bg=COL_BG)
        r_out.pack(fill="x")
        tk.Label(r_out, text="Output Video", fg=COL_TEXT_SEC, bg=COL_BG, font=self.font_small, width=12, anchor="w").pack(side="left")
        self._make_entry(r_out, textvariable=self.output_video_var, width=42, tooltip="Leave as 'auto' to save under output/DD-MM-YYYY-HH-MM-SS/").pack(side="left", fill="x", expand=True, padx=(0, 6))
        self._make_button(r_out, "Browse", self._browse_output_video, variant="compact").pack(side="left", padx=(0, 4))
        self._make_button(r_out, "Auto", lambda: self.output_video_var.set(DEFAULT_OUTPUT_VIDEO_PATH_MARKER), variant="compact", tooltip="Reset to automatic timestamped output path").pack(side="left")

        trk_sec = section(1, "Engine & Tracking" if self.dev_mode else "Tracking")
        r_t1 = tk.Frame(trk_sec, bg=COL_BG)
        r_t1.pack(fill="x", pady=(0, 7))
        if self.dev_mode:
            tk.Label(r_t1, text="Engine", fg=COL_TEXT_SEC, bg=COL_BG, font=self.font_small).pack(side="left", padx=(0, 6))
            cb_eng = self._make_combo(r_t1, self.engine_var, ENGINE_LABELS, width=38)
            cb_eng.pack(side="left", fill="x", expand=True, padx=(0, 14))
            cb_eng.bind("<<ComboboxSelected>>", self._on_engine_changed)
        tk.Label(r_t1, text="Tracker", fg=COL_TEXT_SEC, bg=COL_BG, font=self.font_small).pack(side="left", padx=(0, 6))
        self._make_combo(r_t1, self.tracker_var, ("auto", "botsort.yaml", "bytetrack.yaml", "tracktrack_fast", "botsort_fast"), width=15, tooltip="Base multi-object tracker override ('auto' uses engine default)").pack(side="left")

        r_t2 = tk.Frame(trk_sec, bg=COL_BG)
        r_t2.pack(fill="x", pady=(0, 7))
        tk.Label(r_t2, text="Confidence", fg=COL_TEXT_SEC, bg=COL_BG, font=self.font_small).pack(side="left", padx=(0, 6))
        self._make_entry(r_t2, textvariable=self.conf_var, width=6, font=self.font_mono_input, justify="center", tooltip="Minimum detection confidence (0.0 to 1.0)").pack(side="left", padx=(0, 14))
        tk.Label(r_t2, text="Tracklet Stitch", fg=COL_TEXT_SEC, bg=COL_BG, font=self.font_small).pack(side="left", padx=(0, 6))
        cb_stitch = self._make_combo(r_t2, self.stitch_var, ("auto", "true", "false"), width=6, tooltip="Two-pass offline tracklet stitching across occlusions (v5.0)")
        cb_stitch.pack(side="left", padx=(0, 14))
        self._v5_only_widgets.append((cb_stitch, "readonly"))
        chk_wg = self._make_check(r_t2, "Witness Gossip", self.witness_gossip_var, tooltip="Neighbor consensus vouching for ID recovery (v5.0)")
        chk_wg.pack(side="left", padx=(0, 12))
        self._v5_only_widgets.append((chk_wg, "normal"))
        chk_cc = self._make_check(r_t2, "Constellation Cut Rescue", self.constellation_var, tooltip="Scale- and tint-invariant ID rescue across scene cuts (v5.0)")
        chk_cc.pack(side="left")
        self._v5_only_widgets.append((chk_cc, "normal"))

        r_t3 = tk.Frame(trk_sec, bg=COL_BG)
        r_t3.pack(fill="x", pady=(0, 7))
        self._make_check(r_t3, "Use GPU (CUDA)", self.use_gpu_var, tooltip="Run YOLO inference on CUDA GPU when available").pack(side="left", padx=(0, 18))
        self._make_check(r_t3, "Live Preview", self.preview_enabled_var, tooltip="Stream annotated frames to the workspace while rendering").pack(side="left")

        r_cls = tk.Frame(trk_sec, bg=COL_BG)
        r_cls.pack(fill="x")
        tk.Label(r_cls, text="Classes", fg=COL_TEXT_SEC, bg=COL_BG, font=self.font_small, width=12, anchor="w").pack(side="left")
        self._make_entry(r_cls, textvariable=self.classes_var, width=40, tooltip="Comma-separated class names, or * for all COCO classes").pack(side="left", fill="x", expand=True, padx=(0, 6))
        self._make_button(r_cls, "Default", lambda: self.classes_var.set(", ".join(DEFAULT_ALLOWED_CLASSES)), variant="compact").pack(side="left", padx=(0, 4))
        self._make_button(r_cls, "All", lambda: self.classes_var.set("*"), variant="compact").pack(side="left")

        roi_sec = section(2, "Region of Interest & Display")
        r_roi = tk.Frame(roi_sec, bg=COL_BG)
        r_roi.pack(fill="x", pady=(0, 7))
        self._make_check(r_roi, "Enable ROI", self.roi_enabled_var, command=self._sync_roi_status, tooltip="Restrict tracking to the normalized bounding region").pack(side="left", padx=(0, 14))
        for lbl, var in (("X", self.roi_x_var), ("Y", self.roi_y_var), ("W", self.roi_w_var), ("H", self.roi_h_var)):
            tk.Label(r_roi, text=lbl, fg=COL_TEXT_DIM, bg=COL_BG, font=self.font_mono_sm).pack(side="left", padx=(6, 3))
            ent = self._make_entry(r_roi, textvariable=var, width=6, font=self.font_mono_input, justify="center")
            ent.pack(side="left")
            # Drop cached pixel ROI when normalized values are edited manually
            ent.bind("<KeyRelease>", lambda _e: setattr(self, "roi_bbox", None))

        r_disp = tk.Frame(roi_sec, bg=COL_BG)
        r_disp.pack(fill="x")
        self._make_check(r_disp, "Show ROI Overlay", self.roi_show_overlay_var).pack(side="left", padx=(0, 14))
        tk.Label(r_disp, text="Opacity", fg=COL_TEXT_SEC, bg=COL_BG, font=self.font_small).pack(side="left", padx=(0, 6))
        self._make_entry(r_disp, textvariable=self.roi_overlay_opacity_var, width=5, font=self.font_mono_input, justify="center", tooltip="Dimming opacity outside ROI (0–100%)").pack(side="left", padx=(0, 18))
        self._make_check(r_disp, "Watermark", self.watermark_enabled).pack(side="left")

        enc_sec = section(3, "Encoding & Enhancement")
        r_e1 = tk.Frame(enc_sec, bg=COL_BG)
        r_e1.pack(fill="x", pady=(0, 7))
        self._make_check(r_e1, "Use NVENC", self.use_nvenc_var, tooltip="Hardware HEVC encoding via NVIDIA NVENC when supported").pack(side="left", padx=(0, 14))
        tk.Label(r_e1, text="Codec", fg=COL_TEXT_SEC, bg=COL_BG, font=self.font_small).pack(side="left", padx=(0, 6))
        self._make_combo(r_e1, self.codec_var, ("libx264", "libx265", "mpeg4", "libvpx-vp9"), width=10, state="normal", tooltip="Software fallback FFmpeg video codec").pack(side="left", padx=(0, 12))
        tk.Label(r_e1, text="Preset", fg=COL_TEXT_SEC, bg=COL_BG, font=self.font_small).pack(side="left", padx=(0, 6))
        self._make_combo(r_e1, self.preset_var, ("ultrafast", "superfast", "veryfast", "faster", "fast", "medium", "slow", "slower", "veryslow"), width=10, state="normal").pack(side="left", padx=(0, 12))
        tk.Label(r_e1, text="CRF", fg=COL_TEXT_SEC, bg=COL_BG, font=self.font_small).pack(side="left", padx=(0, 6))
        self._make_entry(r_e1, textvariable=self.crf_var, width=4, font=self.font_mono_input, justify="center", tooltip="Quality factor 0–51 (lower is higher quality)").pack(side="left")

        r_e2 = tk.Frame(enc_sec, bg=COL_BG)
        r_e2.pack(fill="x", pady=(0, 4))
        self._make_check(r_e2, "Adaptive HFDR", self.adaptive_hfdr_var, tooltip="High-frequency detail restoration during render").pack(side="left", padx=(0, 18))
        self._make_check(r_e2, "FFmpeg Unsharp", self.adaptive_unsharp_var, tooltip="Apply FFmpeg unsharp filter on exported video").pack(side="left")

        def close_settings(_event=None):
            self.roi_bbox = None if not self.roi_enabled_var.get() else self.roi_bbox
            self._sync_roi_status()
            self._v5_only_widgets = []
            self.settings_win = None
            win.destroy()

        tk.Frame(win, bg=COL_BORDER, height=1).pack(fill="x", pady=(6, 0))
        foot = tk.Frame(win, bg=COL_SURFACE)
        foot.pack(fill="x")
        foot_in = tk.Frame(foot, bg=COL_SURFACE)
        foot_in.pack(fill="x", padx=18, pady=10)
        tk.Label(foot_in, text="Changes apply to the next tracking run", fg=COL_TEXT_DIM, bg=COL_SURFACE, font=self.font_footer).pack(side="left")
        self._make_button(foot_in, "Done", close_settings, variant="primary").pack(side="right")

        win.bind("<Escape>", close_settings)
        win.protocol("WM_DELETE_WINDOW", close_settings)
        self._refresh_v5_widget_states()
        self._center_over_root(win)
        _apply_dark_titlebar(win)

    # Widget Creation

    def create_widgets(self):
        # Top header bar with brand wordmark, hardware monitor, and status badge
        header_bar = tk.Frame(self.root, bg=COL_SURFACE)
        header_bar.pack(fill="x")

        header_inner = tk.Frame(header_bar, bg=COL_SURFACE)
        header_inner.pack(fill="x", padx=14, pady=8)

        brand_left = tk.Frame(header_inner, bg=COL_SURFACE)
        brand_left.pack(side="left")

        if self.logo_photo:
            tk.Label(brand_left, image=self.logo_photo, bg=COL_SURFACE, bd=0).pack(side="left", padx=(0, 10))

        wordmark = tk.Frame(brand_left, bg=COL_SURFACE)
        wordmark.pack(side="left")
        tk.Label(wordmark, text="Project ", fg=COL_TEXT_SEC, bg=COL_SURFACE, font=self.font_brand_light, padx=0, bd=0).pack(side="left")
        tk.Label(wordmark, text="Glyph", fg=COL_TEXT, bg=COL_SURFACE, font=self.font_brand, padx=0, bd=0).pack(side="left")
        tk.Label(wordmark, text="Motion", fg=COL_ACCENT, bg=COL_SURFACE, font=self.font_brand, padx=0, bd=0).pack(side="left")
        tk.Label(wordmark, text="v5.0", fg=COL_TEXT_DIM, bg=COL_INPUT, font=self.font_mono_sm,
            highlightthickness=1, highlightbackground=COL_BORDER, padx=5, pady=0).pack(side="left", padx=(8, 0), pady=(1, 0))
        self._vsep(brand_left, bg=COL_BORDER, height=16, padx=(12, 12))
        tk.Label(brand_left, text="Relational object tracking · YOLOv8",
            fg=COL_TEXT_DIM, bg=COL_SURFACE, font=self.font_subtitle).pack(side="left", pady=(1, 0))

        header_right = tk.Frame(header_inner, bg=COL_SURFACE)
        header_right.pack(side="right")

        self.sysmon_frame = tk.Frame(header_right, bg=COL_SURFACE)
        self.sysmon_frame.pack(side="left", padx=(0, 6))
        self._sysmon_cells = {}
        self._sysmon_gpu_widgets = []
        self._sysmon_gpu_shown = False

        def add_metric(key, title, optional=False, tip=""):
            cell = tk.Frame(self.sysmon_frame, bg=COL_SURFACE)
            top = tk.Frame(cell, bg=COL_SURFACE)
            top.pack(fill="x")
            tk.Label(top, text=title, fg=COL_TEXT_DIM, bg=COL_SURFACE, font=self.font_mono_sm, padx=0, pady=0).pack(side="left")
            val = tk.Label(top, text="--%" if key != "vram" else "--", fg=COL_TEXT_DIM, bg=COL_SURFACE, font=self.font_mono_semi, padx=0, pady=0, width=4, anchor="e")
            val.pack(side="right", padx=(5, 0))
            track = tk.Frame(cell, bg=COL_BORDER, width=56, height=2)
            track.pack(fill="x", pady=(2, 0))
            track.pack_propagate(False)
            fill = tk.Frame(track, bg=COL_ACCENT, height=2)
            fill.place(x=0, y=0, relheight=1.0, width=0)
            self._sysmon_cells[key] = (val, fill)
            if tip:
                self._tip(cell, tip)
            if optional:
                self._sysmon_gpu_widgets.append((cell, False))
            else:
                cell.pack(side="left", padx=8, pady=4)

        def add_sep(optional=False):
            sep = tk.Frame(self.sysmon_frame, bg=COL_BORDER_SUB, width=1)
            if optional:
                self._sysmon_gpu_widgets.append((sep, True))
            else:
                sep.pack(side="left", fill="y", pady=7)

        add_metric("cpu", "CPU", tip="Host CPU utilization")
        add_sep()
        add_metric("ram", "RAM", tip="Host memory utilization (prefetch limits above 88%)")
        add_sep(optional=True)
        add_metric("gpu", "GPU", optional=True, tip="NVIDIA GPU utilization (NVML)")
        add_sep(optional=True)
        add_metric("vram", "VRAM", optional=True, tip="NVIDIA VRAM used (bar shows share of total)")

        self._vsep(header_right, bg=COL_BORDER, height=18, padx=(4, 10))

        self.state_pill = tk.Label(header_right, text="●  IDLE",
            fg=COL_TEXT_SEC, bg=COL_INPUT, font=self.font_mono_sm,
            highlightthickness=1, highlightbackground=COL_BORDER, padx=9, pady=4)
        self.state_pill.pack(side="left")

        tk.Frame(self.root, bg=COL_BORDER, height=1).pack(fill="x")

        # Docked source, color, engine, and action toolbar
        toolbar = tk.Frame(self.root, bg=COL_PANEL)
        toolbar.pack(fill="x")

        source_row = tk.Frame(toolbar, bg=COL_PANEL)
        source_row.pack(fill="x", padx=14, pady=(8, 6))

        # Pack right-side controls first so the source path entry shrinks instead of clipping them
        self.settings_button = self._make_button(source_row, "Settings", self.open_settings, variant="compact", tooltip="Model, tracker, ROI, and encoding settings")
        self.settings_button.pack(side="right", padx=(8, 0))

        self.engine_combo = None
        if self.dev_mode:
            self.engine_combo = self._make_combo(source_row, self.engine_var, ENGINE_LABELS, width=41, tooltip="Tracking engine and profile")
            self.engine_combo.pack(side="right", padx=(6, 0))
            self.engine_combo.bind("<<ComboboxSelected>>", self._on_engine_changed)
            tk.Label(source_row, text="Engine", fg=COL_TEXT_SEC, bg=COL_PANEL, font=self.font_label).pack(side="right", padx=(10, 0))
            tk.Frame(source_row, bg=COL_BORDER, width=1, height=18).pack(side="right", padx=(10, 0))

        color_grp = tk.Frame(source_row, bg=COL_PANEL)
        color_grp.pack(side="right", padx=(12, 0))
        tk.Label(color_grp, text="Box", fg=COL_TEXT_SEC, bg=COL_PANEL, font=self.font_label).pack(side="left", padx=(0, 6))
        swatch_box = tk.Frame(color_grp, bg=COL_BORDER_HI, width=24, height=24)
        swatch_box.pack(side="left", padx=(0, 6))
        swatch_box.pack_propagate(False)
        self.color_swatch = tk.Label(swatch_box, text="", bg="#00ff00", font=self.font_mono_sm, cursor="hand2")
        self.color_swatch.pack(fill=tk.BOTH, expand=True, padx=1, pady=1)
        self.color_swatch.bind("<Button-1>", lambda _e: self.choose_color())
        self._tip(self.color_swatch, "Active bounding box color — click to pick")

        for ch, var in (("R", self.r_val), ("G", self.g_val), ("B", self.b_val)):
            tk.Label(color_grp, text=ch, fg=COL_TEXT_DIM, bg=COL_PANEL, font=self.font_mono_sm).pack(side="left", padx=(0, 2))
            self._make_entry(color_grp, textvariable=var, width=3, font=self.font_mono_input, justify="center").pack(side="left", padx=(0, 4))

        self.pick_button = self._make_button(color_grp, "Pick", self.choose_color, variant="compact", tooltip="Open color picker")
        self.pick_button.pack(side="left", padx=(2, 0))

        tk.Frame(source_row, bg=COL_BORDER, width=1, height=18).pack(side="right", padx=(10, 0))
        self._make_button(source_row, "Browse", self.browse_video, variant="compact", tooltip="Select input video file").pack(side="right")

        tk.Label(source_row, text="Source", fg=COL_TEXT_SEC, bg=COL_PANEL, font=self.font_label).pack(side="left", padx=(0, 8))
        self.video_entry = self._make_entry(source_row, textvariable=self.video_path, width=14)
        self.video_entry.pack(side="left", fill="x", expand=True, padx=(0, 6))
        self._video_entry_tip = self._tip(self.video_entry, "Video file path (.mp4, .avi, .mov) — drag and drop anywhere")

        tk.Frame(toolbar, bg=COL_BORDER_SUB, height=1).pack(fill="x")

        action_row = tk.Frame(toolbar, bg=COL_PANEL)
        action_row.pack(fill="x", padx=14, pady=6)

        self.run_button = self._make_button(action_row, "▸  Start Tracking", self.run_tracker, variant="primary", tooltip="Start object tracking on the selected video")
        self.run_button.pack(side="left", padx=(0, 6))

        self.stop_button = self._make_button(action_row, "■  Stop", self.stop_tracker, variant="danger", state=tk.DISABLED, tooltip="Stop the active tracking run")
        self.stop_button.pack(side="left")

        self._vsep(action_row, bg=COL_BORDER, height=18, padx=10)

        self.roi_button = self._make_button(action_row, "Select ROI", self.select_roi, variant="secondary", tooltip="Draw a region of interest on the first frame")
        self.roi_button.pack(side="left", padx=(0, 6))

        self.roi_clear_button = self._make_button(action_row, "Clear ROI", self.clear_roi, variant="secondary", state=tk.DISABLED, tooltip="Clear ROI and track the full frame")
        self.roi_clear_button.pack(side="left")

        self.roi_status_label = tk.Label(action_row, text="", fg=COL_TEXT_DIM, bg=COL_PANEL, font=self.font_mono_sm)
        self.roi_status_label.pack(side="left", padx=(10, 0))

        self.gallery_button = self._make_button(action_row, "Processed Videos", self.open_processed_videos, variant="secondary", tooltip="Open exported tracking videos")
        self.gallery_button.pack(side="right")

        tk.Frame(self.root, bg=COL_BORDER, height=1).pack(fill="x")

        # Resizable split workspace holding the dual video monitors above the console
        self.workspace_host = tk.Frame(self.root, bg=COL_BG)
        self.workspace_host.pack(fill=tk.BOTH, expand=True)

        self.v_pane = tk.PanedWindow(
            self.workspace_host, orient=tk.VERTICAL, bg=COL_SASH,
            sashwidth=4, sashpad=0, sashrelief=tk.FLAT, showhandle=False,
            opaqueresize=True, bd=0, sashcursor="sb_v_double_arrow",
        )
        self.v_pane.pack(fill=tk.BOTH, expand=True)

        self.preview_wrap = tk.Frame(self.v_pane, bg=COL_BG)
        self.h_pane = tk.PanedWindow(
            self.preview_wrap, orient=tk.HORIZONTAL, bg=COL_SASH,
            sashwidth=4, sashpad=0, sashrelief=tk.FLAT, showhandle=False,
            opaqueresize=True, bd=0, sashcursor="sb_h_double_arrow",
        )
        self.h_pane.pack(fill=tk.BOTH, expand=True)

        def make_viewport(side_key, title, info_var, empty_title, empty_sub, clickable=False):
            pane = tk.Frame(self.h_pane, bg=COL_CANVAS, highlightthickness=1, highlightbackground=COL_CANVAS)
            bar = tk.Frame(pane, bg=COL_SURFACE)
            bar.pack(fill="x")
            dot = tk.Label(bar, text="●", fg=COL_TEXT_MUTED, bg=COL_SURFACE, font=self.font_mono_sm, padx=0, pady=0)
            dot.pack(side="left", padx=(12, 6), pady=5)
            tk.Label(bar, text=title, fg=COL_TEXT_SEC, bg=COL_SURFACE, font=self.font_eyebrow).pack(side="left", pady=5)
            if side_key == "output":
                self._make_button(bar, "1:1", self._reset_preview_split, variant="ghost", tooltip="Reset Input / Output divider to 50 / 50").pack(side="right", padx=(2, 6), pady=2)
            info_lbl = tk.Label(bar, textvariable=info_var, fg=COL_TEXT_DIM, bg=COL_SURFACE, font=self.font_mono_sm, anchor="e")
            info_lbl.pack(side="right", padx=(8, 6 if side_key == "output" else 12), pady=5)
            tk.Frame(pane, bg=COL_BORDER_SUB, height=1).pack(fill="x")
            holder = tk.Frame(pane, bg=COL_CANVAS)
            holder.pack(fill=tk.BOTH, expand=True)
            holder.pack_propagate(False)
            lbl = tk.Label(
                holder, text=f"{empty_title}\n{empty_sub}",
                fg=COL_TEXT_DIM, bg=COL_CANVAS, font=self.font_small,
                justify="center", cursor="hand2" if clickable else "arrow",
            )
            lbl.pack(fill=tk.BOTH, expand=True)
            lbl._side_key = side_key
            lbl._empty_text = f"{empty_title}\n{empty_sub}"
            if clickable:
                lbl.bind("<Button-1>", lambda _e: self._on_input_viewport_click())
            holder.bind("<Configure>", lambda _e, k=side_key, w=lbl: self._schedule_preview_rescale(k, w))
            self.h_pane.add(pane, minsize=260, stretch="always")
            return pane, dot, lbl

        self.input_pane, self.input_dot, self.video_input_label = make_viewport(
            "input", "INPUT", self.input_info_var,
            "Drop a video file here", "MP4, AVI, or MOV — or click to browse", clickable=True,
        )
        self.output_pane, self.output_dot, self.video_output_label = make_viewport(
            "output", "OUTPUT", self.output_info_var,
            "Processed output", "Start tracking to view annotated frames",
        )

        # Docked tracking console pane
        self.console_pane = tk.Frame(self.v_pane, bg=COL_CANVAS)
        self.console_bar = tk.Frame(self.console_pane, bg=COL_SURFACE)
        self.console_bar.pack(fill="x")
        self.console_toggle_btn = self._make_button(self.console_bar, "▾  Console", self._toggle_console, variant="ghost", tooltip="Collapse or expand console")
        self.console_toggle_btn.pack(side="left", padx=(6, 6), pady=3)
        tk.Label(self.console_bar, textvariable=self.console_meta_var, fg=COL_TEXT_DIM, bg=COL_SURFACE, font=self.font_mono_sm).pack(side="left", pady=3)
        self._make_button(self.console_bar, "Clear", self._clear_console, variant="ghost", tooltip="Clear console output").pack(side="right", padx=(6, 8), pady=3)
        tk.Frame(self.console_pane, bg=COL_BORDER_SUB, height=1).pack(fill="x")

        self.console_body = tk.Frame(self.console_pane, bg=COL_CANVAS)
        self.console_body.pack(fill=tk.BOTH, expand=True)
        self.console_body.grid_rowconfigure(0, weight=1)
        self.console_body.grid_columnconfigure(0, weight=1)

        self.output_text = tk.Text(
            self.console_body, width=80, height=7, wrap="word",
            bg=COL_CANVAS, fg=COL_CONSOLE_FG,
            insertbackground=COL_ACCENT,
            selectbackground=COL_ACCENT_SOFT, selectforeground=COL_TEXT,
            font=self.font_console, relief=tk.FLAT, bd=0,
            padx=12, pady=7, spacing1=2, spacing3=2,
            highlightthickness=0,
        )
        self.term_scroll = ttk.Scrollbar(self.console_body, orient="vertical", command=self._on_console_scroll_cmd, style="Dark.Vertical.TScrollbar")
        self.output_text.configure(yscrollcommand=self._on_console_yview, state="disabled")
        for ev in ("<MouseWheel>", "<ButtonRelease-1>", "<KeyRelease-Up>", "<KeyRelease-Down>", "<KeyRelease-Prior>", "<KeyRelease-Next>"):
            self.output_text.bind(ev, lambda _e: self.root.after_idle(self._sync_console_scroll_state), add="+")
        self.output_text.grid(row=0, column=0, sticky="nsew")
        self.term_scroll.grid(row=0, column=1, sticky="ns")

        self.output_text.tag_configure("ts", foreground=COL_TEXT_MUTED)
        self.output_text.tag_configure("info", foreground=COL_CONSOLE_FG)
        self.output_text.tag_configure("ok", foreground=COL_OK)
        self.output_text.tag_configure("warn", foreground=COL_WARN)
        self.output_text.tag_configure("err", foreground=COL_ERR)
        self.output_text.tag_configure("accent", foreground=COL_ACCENT_TEXT, font=self.font_console_semi)
        self.output_text.tag_configure("dim", foreground=COL_TEXT_DIM)

        self.v_pane.add(self.preview_wrap, minsize=220, stretch="always")
        self.v_pane.add(self.console_pane, minsize=96, stretch="never")

        # Compact bar shown at the bottom when the console pane is collapsed
        self.console_dock_bar = tk.Frame(self.workspace_host, bg=COL_SURFACE)
        tk.Frame(self.console_dock_bar, bg=COL_BORDER, height=1).pack(fill="x")
        dock_in = tk.Frame(self.console_dock_bar, bg=COL_SURFACE)
        dock_in.pack(fill="x")
        self._make_button(dock_in, "▸  Console", self._toggle_console, variant="ghost", tooltip="Expand console").pack(side="left", padx=(6, 6), pady=3)
        tk.Label(dock_in, textvariable=self.console_meta_var, fg=COL_TEXT_DIM, bg=COL_SURFACE, font=self.font_mono_sm).pack(side="left", pady=3)
        self._make_button(dock_in, "Clear", self._clear_console, variant="ghost", tooltip="Clear console output").pack(side="right", padx=(6, 8), pady=3)

        # Fixed 3px wrapper keeps clam's progress bar from inflating vertically
        progress_wrap = tk.Frame(self.root, bg=COL_BORDER_SUB, height=3)
        progress_wrap.pack(fill="x")
        progress_wrap.pack_propagate(False)
        self.progress = ttk.Progressbar(
            progress_wrap, orient="horizontal", mode="determinate",
            style="Custom.Horizontal.TProgressbar",
        )
        self.progress.pack(fill=tk.BOTH, expand=True)

        # Compact bottom status bar
        status_bar = tk.Frame(self.root, bg=COL_SURFACE)
        status_bar.pack(fill="x")
        status_in = tk.Frame(status_bar, bg=COL_SURFACE)
        status_in.pack(fill="x", padx=12, pady=4)

        tk.Label(status_in, textvariable=self.status_var, fg=COL_TEXT_SEC, bg=COL_SURFACE, font=self.font_mono_sm, anchor="w").pack(side="left")
        self.pct_label = tk.Label(status_in, textvariable=self.pct_var, fg=COL_ACCENT_TEXT, bg=COL_SURFACE, font=self.font_mono_semi)
        self.pct_label.pack(side="left", padx=(8, 0))
        self._vsep(status_in, bg=COL_BORDER, height=12, padx=10)
        tk.Label(status_in, textvariable=self.status_file_var, fg=COL_TEXT_DIM, bg=COL_SURFACE, font=self.font_footer, anchor="w").pack(side="left", fill="x", expand=True)

        credit = tk.Frame(status_in, bg=COL_SURFACE)
        credit.pack(side="right")
        tk.Label(credit, text="Made with ", fg=COL_TEXT_DIM, bg=COL_SURFACE, font=self.font_footer, padx=0, bd=0).pack(side="left")
        tk.Label(credit, text="♥", fg=COL_ACCENT, bg=COL_SURFACE, font=("Segoe UI", 8), padx=0, bd=0).pack(side="left")
        tk.Label(credit, text=" by Sayan and Shitij", fg=COL_TEXT_DIM, bg=COL_SURFACE, font=self.font_footer, padx=0, bd=0).pack(side="left")

    # Place horizontal and vertical splitters once initial geometry is known
    def _init_pane_sashes(self):
        if self._split_initialized or not self.root.winfo_exists():
            return
        self.root.update_idletasks()
        hw = self.h_pane.winfo_width()
        vh = self.v_pane.winfo_height()
        if hw > 200 and vh > 200:
            self.h_pane.sash_place(0, hw // 2, 0)
            if not self._console_collapsed:
                self.v_pane.sash_place(0, 0, max(240, vh - self._console_saved_h))
            self._split_initialized = True

    def _reset_preview_split(self):
        hw = self.h_pane.winfo_width()
        if hw > 200:
            self.h_pane.sash_place(0, hw // 2, 0)

    # Collapse or expand the console while remembering its last open height
    def _toggle_console(self):
        if not self._console_collapsed:
            ch = self.console_pane.winfo_height()
            if ch >= 96:
                self._console_saved_h = ch
            self.v_pane.forget(self.console_pane)
            self.console_dock_bar.pack(fill="x", side="bottom")
            self._console_collapsed = True
        else:
            self.console_dock_bar.pack_forget()
            self.v_pane.add(self.console_pane, minsize=96, stretch="never")
            self.root.update_idletasks()
            vh = self.v_pane.winfo_height()
            if vh > 200:
                self.v_pane.sash_place(0, 0, max(220, vh - self._console_saved_h))
            self._console_collapsed = False

    def _on_console_scroll_cmd(self, *args):
        self.output_text.yview(*args)
        self._sync_console_scroll_state()

    def _on_console_yview(self, first, last):
        self.term_scroll.set(first, last)
        try:
            if float(first) <= 0.0 and float(last) >= 1.0 and self._console_paused:
                self._auto_scroll = True
                self._console_paused = False
                self._refresh_console_meta()
        except Exception:
            pass

    # Pause auto-scroll when the user scrolls up to inspect earlier log lines
    def _sync_console_scroll_state(self):
        try:
            first, last = self.output_text.yview()
            fits_all = first <= 0.0 and last >= 1.0
            at_bottom = fits_all or last >= 0.98
        except Exception:
            at_bottom = True
        self._auto_scroll = at_bottom
        self._console_paused = (not at_bottom) and self._console_lines > 0
        self._refresh_console_meta()

    def _refresh_console_meta(self):
        unit = "line" if self._console_lines == 1 else "lines"
        suffix = " · scroll paused" if self._console_paused else ""
        self.console_meta_var.set(f"{self._console_lines} {unit}{suffix}")

    def _on_input_viewport_click(self):
        if not self.tracker_running and self._last_frames["input"] is None:
            self.browse_video()

    def _set_drag_highlight(self, active):
        if self._drag_active == active:
            return
        self._drag_active = active
        self.input_pane.config(highlightbackground=COL_ACCENT if active else COL_CANVAS)
        self.video_entry.config(highlightbackground=COL_ACCENT if active else COL_BORDER_HI)
        if active and self._last_frames["input"] is None:
            self.video_input_label.config(text="Release to load video\nMP4, AVI, or MOV", fg=COL_ACCENT_TEXT)
        elif not active and self._last_frames["input"] is None:
            self.video_input_label.config(text=self.video_input_label._empty_text, fg=COL_TEXT_DIM)

    def _on_drag_enter(self, event):
        self._set_drag_highlight(True)
        return event.action

    def _on_drag_leave(self, _event):
        self._set_drag_highlight(False)

    # Debounce path edits before probing video metadata and frame 1
    def _on_video_path_changed(self, *_args):
        if self._probe_after_id is not None:
            try:
                self.root.after_cancel(self._probe_after_id)
            except Exception:
                pass
        self._probe_after_id = self.root.after(180, self._trigger_video_probe)

    def _trigger_video_probe(self):
        self._probe_after_id = None
        path = normalize_input_video_path(self.video_path.get())
        self._video_entry_tip.text = path if path else "Video file path (.mp4, .avi, .mov) — drag and drop anywhere"
        if not path:
            self._last_probed_path = ""
            self._video_meta_dims = ""
            self.status_file_var.set("No source selected")
            if not self.tracker_running:
                self.input_info_var.set("No source")
                self.input_dot.config(fg=COL_TEXT_MUTED)
                self._clear_viewport("input")
            return
        name = os.path.basename(path)
        self.status_file_var.set(name)
        if path == self._last_probed_path:
            return
        self._last_probed_path = path
        if not os.path.isfile(path) or not path.lower().endswith((".mp4", ".avi", ".mov")):
            self._video_meta_dims = ""
            if not self.tracker_running:
                self.input_info_var.set(name)
            return
        self._probe_seq += 1
        seq = self._probe_seq
        threading.Thread(target=self._probe_video_worker, args=(seq, path), daemon=True).start()

    # Read video metadata and the first upright frame off the main thread
    def _probe_video_worker(self, seq, path):
        dims = ""
        meta = os.path.basename(path)
        frame = None
        try:
            cap = open_video_capture(path)
            if cap.isOpened():
                ret, fr = cap.read()
                fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
                n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                rot = resolve_video_rotation(cap, path) if ret else 0
                cap.release()
                if ret and fr is not None:
                    fr = apply_frame_rotation(fr, rot)
                    fh, fw = fr.shape[:2]
                    dims = f"{fw}×{fh}"
                    parts = [os.path.basename(path), dims]
                    if fps > 0:
                        parts.append(f"{fps:.0f} fps" if abs(fps - round(fps)) < 0.05 else f"{fps:.2f} fps")
                    if fps > 0 and n_frames > 0:
                        secs = int(round(n_frames / fps))
                        m, s = divmod(secs, 60)
                        h, m = divmod(m, 60)
                        parts.append(f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}")
                    meta = " · ".join(parts)
                    # Cap cached preview frame size so resizing stays fast and light on RAM
                    if max(fw, fh) > 1280:
                        sc = 1280.0 / max(fw, fh)
                        fr = cv2.resize(fr, (max(1, int(fw * sc)), max(1, int(fh * sc))), interpolation=cv2.INTER_AREA)
                    frame = fr
            else:
                cap.release()
        except Exception:
            pass
        if not self._closing.is_set():
            with self._progress_lock:
                self._pending_video_probe = (seq, dims, meta, frame)

    def _clear_viewport(self, side_key, message=None):
        self._last_frames[side_key] = None
        lbl = self.video_input_label if side_key == "input" else self.video_output_label
        lbl.imgtk = None
        lbl.config(
            image="", text=message if message is not None else lbl._empty_text,
            fg=COL_TEXT_DIM, cursor="hand2" if (side_key == "input" and not self.tracker_running and message is None) else "arrow",
        )

    # Rescale cached preview frames when the user resizes the window or splitters
    def _schedule_preview_rescale(self, side_key, label_widget):
        frame = self._last_frames.get(side_key)
        if frame is None:
            return
        prev = self._resize_after_ids.get(side_key)
        if prev is not None:
            try:
                self.root.after_cancel(prev)
            except Exception:
                pass
        self._resize_after_ids[side_key] = self.root.after(45, lambda: self._render_cached_frame(side_key, label_widget))

    def _render_cached_frame(self, side_key, label_widget):
        self._resize_after_ids[side_key] = None
        frame = self._last_frames.get(side_key)
        if frame is not None and label_widget.winfo_exists():
            self.update_video_label(label_widget, frame)


    # Functionality
    def browse_video(self):
        file_path = filedialog.askopenfilename(title="Select Video File", filetypes=[("Video files", "*.mp4 *.avi *.mov")])
        if file_path:
            self.video_path.set(file_path)

    def select_roi(self):
        """Open a Tkinter-based ROI selector on the first frame of the selected video."""
        video_file = normalize_input_video_path(self.video_path.get())
        if not video_file:
            messagebox.showerror("Error", "Please select a video file first.")
            return
        if not os.path.exists(video_file):
            messagebox.showerror("Error", "Selected video file does not exist.")
            return

        cap = open_video_capture(video_file)
        if not cap.isOpened():
            messagebox.showerror("Error", "Could not open video file.")
            return

        ret, first_frame = cap.read()
        orientation = resolve_video_rotation(cap, video_file) if ret else 0
        cap.release()
        if ret:
            first_frame = apply_frame_rotation(first_frame, orientation)

        if not ret:
            messagebox.showerror("Error", "Could not read first frame from video.")
            return

        # Dynamic resizing for selection window
        MAX_WINDOW_H = 700
        MAX_WINDOW_W = 1200
        h, w = first_frame.shape[:2]
        scale_factor = 1.0

        if h > MAX_WINDOW_H or w > MAX_WINDOW_W:
            scale_factor = min(MAX_WINDOW_H / h, MAX_WINDOW_W / w)

        disp_w = int(w * scale_factor)
        disp_h = int(h * scale_factor)
        display_frame = cv2.resize(first_frame, (disp_w, disp_h)) if scale_factor != 1.0 else first_frame

        # Convert to PIL for Tkinter display
        rgb_frame = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb_frame)
        tk_img = ImageTk.PhotoImage(pil_img)

        roi_win = tk.Toplevel(self.root)
        roi_win.title("Select ROI — Project GlyphMotion")
        roi_win.configure(bg=COL_BG)
        roi_win.resizable(False, False)
        roi_win.transient(self.root)
        try:
            roi_win.iconbitmap(icon_path)
        except Exception:
            pass
        roi_win.grab_set()

        roi_hdr_in = self._make_modal_header(roi_win, "Select Region of Interest")
        roi_hint = tk.Label(roi_hdr_in, text="Drag a rectangle on the frame", fg=COL_TEXT_DIM, bg=COL_SURFACE, font=self.font_mono_sm)
        roi_hint.pack(side="right")

        canvas_host = tk.Frame(roi_win, bg=COL_CANVAS)
        canvas_host.pack(fill="both", expand=True)
        canvas_wrap = tk.Frame(canvas_host, bg=COL_BORDER_HI)
        canvas_wrap.pack(padx=16, pady=14)
        canvas = tk.Canvas(canvas_wrap, width=disp_w, height=disp_h,
                           bg=COL_CANVAS, highlightthickness=0, cursor="crosshair")
        canvas.pack(padx=1, pady=1)
        canvas.create_image(0, 0, anchor="nw", image=tk_img)
        # Keep a reference to PhotoImage so Tkinter does not garbage-collect it
        canvas._tk_img = tk_img

        roi_state = {"start_x": 0, "start_y": 0, "rect_id": None, "result": None}

        def _update_hint(x1, y1, x2, y2):
            rw = int(abs(x2 - x1) / scale_factor)
            rh = int(abs(y2 - y1) / scale_factor)
            sx = int(min(x1, x2) / scale_factor)
            sy = int(min(y1, y2) / scale_factor)
            roi_hint.config(text=f"{rw} × {rh} px @ ({sx}, {sy})", fg=COL_ACCENT_TEXT)

        def on_press(event):
            sx = max(0, min(disp_w, event.x))
            sy = max(0, min(disp_h, event.y))
            roi_state["start_x"] = sx
            roi_state["start_y"] = sy
            if roi_state["rect_id"]:
                canvas.delete(roi_state["rect_id"])
            roi_state["rect_id"] = canvas.create_rectangle(
                sx, sy, sx, sy, outline=COL_ACCENT, width=2, dash=(4, 4))

        def on_drag(event):
            if roi_state["rect_id"]:
                ex = max(0, min(disp_w, event.x))
                ey = max(0, min(disp_h, event.y))
                canvas.coords(roi_state["rect_id"], roi_state["start_x"], roi_state["start_y"], ex, ey)
                _update_hint(roi_state["start_x"], roi_state["start_y"], ex, ey)

        def on_release(event):
            if roi_state["rect_id"]:
                ex = max(0, min(disp_w, event.x))
                ey = max(0, min(disp_h, event.y))
                canvas.coords(roi_state["rect_id"], roi_state["start_x"], roi_state["start_y"], ex, ey)
                _update_hint(roi_state["start_x"], roi_state["start_y"], ex, ey)

        def confirm():
            if roi_state["rect_id"]:
                x1, y1, x2, y2 = canvas.coords(roi_state["rect_id"])
                # Normalize so x1<x2 and y1<y2
                sx, sy = min(x1, x2), min(y1, y2)
                ex, ey = max(x1, x2), max(y1, y2)
                rw, rh = ex - sx, ey - sy
                if rw > 5 and rh > 5:
                    # Map back to full resolution
                    real_x = int(sx / scale_factor)
                    real_y = int(sy / scale_factor)
                    real_w = int(rw / scale_factor)
                    real_h = int(rh / scale_factor)
                    roi_state["result"] = (real_x, real_y, real_w, real_h)
            roi_win.destroy()

        def cancel():
            roi_win.destroy()

        canvas.bind("<ButtonPress-1>", on_press)
        canvas.bind("<B1-Motion>", on_drag)
        canvas.bind("<ButtonRelease-1>", on_release)

        tk.Frame(roi_win, bg=COL_BORDER, height=1).pack(fill="x")
        roi_foot = tk.Frame(roi_win, bg=COL_SURFACE)
        roi_foot.pack(fill="x")
        btn_frame = tk.Frame(roi_foot, bg=COL_SURFACE)
        btn_frame.pack(fill="x", padx=16, pady=10)
        tk.Label(btn_frame, text="Enter to confirm · Esc to cancel", fg=COL_TEXT_DIM, bg=COL_SURFACE, font=self.font_footer).pack(side="left")
        self._make_button(btn_frame, "Confirm ROI", confirm, variant="primary").pack(side="right")
        self._make_button(btn_frame, "Cancel", cancel, variant="secondary").pack(side="right", padx=(0, 8))
        roi_win.bind("<Return>", lambda _e: confirm())
        roi_win.bind("<Escape>", lambda _e: cancel())
        self._center_over_root(roi_win)
        _apply_dark_titlebar(roi_win)

        self.output_queue.put("[INFO] ROI selector opened. Draw a rectangle and click Confirm.")

        # Wait for the window to close
        self.root.wait_window(roi_win)

        if roi_state["result"]:
            # Store pixel bbox for the toolbar badge and normalized coords for the backend
            real_x, real_y, real_w, real_h = roi_state["result"]
            self.roi_bbox = roi_state["result"]
            nx = max(0.0, min(1.0, real_x / max(1, w)))
            ny = max(0.0, min(1.0, real_y / max(1, h)))
            nw = max(0.0, min(1.0 - nx, real_w / max(1, w)))
            nh = max(0.0, min(1.0 - ny, real_h / max(1, h)))
            self.roi_x_var.set(f"{nx:.4f}")
            self.roi_y_var.set(f"{ny:.4f}")
            self.roi_w_var.set(f"{nw:.4f}")
            self.roi_h_var.set(f"{nh:.4f}")
            self.roi_enabled_var.set(True)
            self.output_queue.put(f"✅ [SUCCESS] ROI selected: x={real_x}, y={real_y}, w={real_w}, h={real_h}")
            self._sync_roi_status()
        else:
            self.output_queue.put("⚠️ [WARNING] ROI selection cancelled. Processing full frame.")

    def clear_roi(self):
        """Clear the current ROI selection."""
        self.roi_bbox = None
        self.roi_enabled_var.set(False)
        self.roi_x_var.set("0.0")
        self.roi_y_var.set("0.0")
        self.roi_w_var.set("1.0")
        self.roi_h_var.set("1.0")
        self._sync_roi_status()
        self.output_queue.put("[INFO] ROI cleared. Will process full frame.")

    def open_processed_videos(self):
        """Open a new window showing all processed videos from the output directory."""
        parent_dir = os.path.dirname(os.path.abspath(__file__))
        output_base_dir = os.path.join(parent_dir, "output")

        # Build Toplevel window
        gallery_win = tk.Toplevel(self.root)
        gallery_win.title("Processed Videos — Project GlyphMotion")
        gallery_win.geometry("820x620")
        gallery_win.configure(bg=COL_BG)
        gallery_win.resizable(True, True)
        gallery_win.minsize(600, 400)
        try:
            gallery_win.iconbitmap(icon_path)
        except Exception:
            pass

        gallery_count_var = tk.StringVar(value="")
        header_inner = self._make_modal_header(gallery_win, "Processed Videos")
        tk.Label(header_inner, textvariable=gallery_count_var, fg=COL_TEXT_DIM, bg=COL_SURFACE, font=self.font_mono_sm).pack(side="left", padx=(10, 0), pady=(2, 0))
        self._make_button(header_inner, "↻  Refresh", lambda: populate(), variant="compact", tooltip="Rescan output directory").pack(side="right")

        content_frame = tk.Frame(gallery_win, bg=COL_BG)
        content_frame.pack(fill="both", expand=True)

        canvas = tk.Canvas(content_frame, bg=COL_BG, highlightthickness=0, bd=0)
        scrollbar = ttk.Scrollbar(content_frame, orient="vertical", command=canvas.yview, style="Dark.Vertical.TScrollbar")
        scroll_frame = tk.Frame(canvas, bg=COL_BG)

        scroll_frame.bind("<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all")))

        canvas_window = canvas.create_window((0, 0), window=scroll_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)

        def _on_canvas_configure(event):
            canvas.itemconfig(canvas_window, width=event.width)
        canvas.bind("<Configure>", _on_canvas_configure)

        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        def _on_mousewheel(event):
            canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
        canvas.bind_all("<MouseWheel>", _on_mousewheel)
        gallery_win.bind("<Destroy>", lambda e: e.widget is gallery_win and canvas.unbind_all("<MouseWheel>"))

        # Thumbnail cache 
        gallery_win._thumb_cache = []

        def _get_thumbnail(video_path, size=(160, 90)):
            """Extract the first frame of a video as a PhotoImage thumbnail."""
            try:
                cap = cv2.VideoCapture(video_path)
                ret, frame = cap.read()
                cap.release()
                if ret and frame is not None:
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    pil_img = Image.fromarray(frame_rgb)
                    pil_img.thumbnail(size, Image.LANCZOS)
                    photo = ImageTk.PhotoImage(pil_img)
                    gallery_win._thumb_cache.append(photo)
                    return photo
            except Exception:
                pass
            return None

        def populate():
            """Scan the output directory and populate the list."""
            for widget in scroll_frame.winfo_children():
                widget.destroy()
            gallery_win._thumb_cache.clear()

            if not os.path.isdir(output_base_dir):
                gallery_count_var.set("0 items")
                _show_empty("No output directory found.\nProcess a video first to create one.")
                return

            # Support both current DD-MM-YYYY-HH-MM-SS and legacy YYYYMMDD-HHMMSS folders
            def _parse_folder_ts(name):
                for fmt in ("%d-%m-%Y-%H-%M-%S", "%Y%m%d-%H%M%S"):
                    try:
                        return time.strptime(name, fmt)
                    except ValueError:
                        pass
                return None

            def _folder_sort_key(name):
                parsed = _parse_folder_ts(name)
                if parsed is not None:
                    return (parsed[:6], name)
                try:
                    return (time.localtime(os.path.getmtime(os.path.join(output_base_dir, name)))[:6], name)
                except OSError:
                    return ((0, 0, 0, 0, 0, 0), name)

            video_entries = []
            for folder_name in sorted(os.listdir(output_base_dir), key=_folder_sort_key, reverse=True):
                folder_path = os.path.join(output_base_dir, folder_name)
                if not os.path.isdir(folder_path):
                    continue
                for file_name in os.listdir(folder_path):
                    if file_name.lower().endswith((".mp4", ".avi", ".mov")):
                        full_path = os.path.join(folder_path, file_name)
                        video_entries.append((folder_name, file_name, full_path))

            if not video_entries:
                gallery_count_var.set("0 items")
                _show_empty("No processed videos yet.\nStart tracking a video to see exports here.")
                return

            gallery_count_var.set(f"{len(video_entries)} item{'s' if len(video_entries) != 1 else ''}")

            for idx, (folder_name, file_name, full_path) in enumerate(video_entries):
                row_wrap = tk.Frame(scroll_frame, bg=COL_BG)
                row_wrap.pack(fill="x")

                card_content = tk.Frame(row_wrap, bg=COL_BG)
                card_content.pack(fill="x", padx=18, pady=12)

                thumb_frame = tk.Frame(card_content, bg=COL_CANVAS, width=152, height=86,
                    highlightthickness=1, highlightbackground=COL_BORDER_HI)
                thumb_frame.pack(side="left", padx=(0, 16))
                thumb_frame.pack_propagate(False)

                thumb_photo = _get_thumbnail(full_path, size=(150, 84))
                if thumb_photo:
                    thumb_label = tk.Label(thumb_frame, image=thumb_photo, bg=COL_CANVAS, cursor="hand2")
                    thumb_label.pack(expand=True)
                    thumb_label.bind("<Button-1>", lambda e, p=full_path: self._play_video(p))
                else:
                    tk.Label(thumb_frame, text="NO PREVIEW", fg=COL_TEXT_MUTED, bg=COL_CANVAS,
                        font=self.font_mono_sm).pack(expand=True)

                # Pack buttons before the info column so long filenames never push them off-screen
                btn_frame = tk.Frame(card_content, bg=COL_BG)
                btn_frame.pack(side="right", padx=(14, 0))

                self._make_button(btn_frame, "▸  Play", lambda p=full_path: self._play_video(p), variant="compact", tooltip="Open in default media player").pack(side="left", padx=(0, 6))
                self._make_button(btn_frame, "Folder", lambda p=full_path: os.startfile(os.path.dirname(p)), variant="compact", tooltip="Show in Explorer").pack(side="left", padx=(0, 6))
                self._make_button(btn_frame, "Delete", lambda p=full_path, co=row_wrap: self._delete_video(p, co, populate), variant="subtle_danger", tooltip="Delete video file").pack(side="left")

                info_col = tk.Frame(card_content, bg=COL_BG)
                info_col.pack(side="left", fill="both", expand=True)

                name_lbl = tk.Label(info_col, text=file_name,
                    fg=COL_TEXT, bg=COL_BG, font=self.font_heading,
                    anchor="w", justify="left")
                name_lbl.pack(anchor="w", fill="x", pady=(6, 0))
                self._tip(name_lbl, file_name)
                info_col.bind("<Configure>", lambda e, nl=name_lbl: e.width > 60 and nl.config(wraplength=e.width - 4))

                try:
                    size_bytes = os.path.getsize(full_path)
                    if size_bytes >= 1_073_741_824:
                        size_str = f"{size_bytes / 1_073_741_824:.2f} GB"
                    elif size_bytes >= 1_048_576:
                        size_str = f"{size_bytes / 1_048_576:.1f} MB"
                    elif size_bytes >= 1024:
                        size_str = f"{size_bytes / 1024:.1f} KB"
                    else:
                        size_str = f"{size_bytes} B"
                except Exception:
                    size_str = "Unknown"

                parsed_ts = _parse_folder_ts(folder_name)
                date_str = time.strftime("%b %d, %Y · %H:%M", parsed_ts) if parsed_ts is not None else folder_name

                tk.Label(info_col, text=f"{date_str}  ·  {size_str}",
                    fg=COL_TEXT_DIM, bg=COL_BG, font=self.font_mono_sm).pack(anchor="w", pady=(4, 0))
                tk.Label(info_col, text=folder_name,
                    fg=COL_TEXT_MUTED, bg=COL_BG, font=self.font_mono_sm).pack(anchor="w", pady=(2, 0))

                tk.Frame(row_wrap, bg=COL_BORDER_SUB, height=1).pack(fill="x", padx=18)

        def _show_empty(msg):
            empty_frame = tk.Frame(scroll_frame, bg=COL_BG)
            empty_frame.pack(fill="both", expand=True, pady=90)
            tk.Label(empty_frame, text="No exports yet", fg=COL_TEXT_SEC, bg=COL_BG, font=self.font_empty_title).pack()
            tk.Label(empty_frame, text=msg, fg=COL_TEXT_DIM, bg=COL_BG,
                font=self.font_small, justify="center").pack(pady=(6, 0))

        populate()
        gallery_win.bind("<Escape>", lambda _e: gallery_win.destroy())
        self._center_over_root(gallery_win)
        _apply_dark_titlebar(gallery_win)

    def _play_video(self, video_path):
        """Play a video using the system's default video player."""
        try:
            os.startfile(video_path)
        except Exception as e:
            messagebox.showerror("Error", f"Could not play video:\n{e}")

    def _delete_video(self, video_path, card_widget, refresh_callback):
        """Delete a processed video file after confirmation."""
        if not messagebox.askyesno("Confirm Delete",
                f"Are you sure you want to delete:\n{os.path.basename(video_path)}?\n\nThis cannot be undone."):
            return
        try:
            os.remove(video_path)
            parent_folder = os.path.dirname(video_path)
            if os.path.isdir(parent_folder) and not os.listdir(parent_folder):
                os.rmdir(parent_folder)
            self.output_queue.put(f"[INFO] Deleted: {os.path.basename(video_path)}")
            refresh_callback()
        except Exception as e:
            messagebox.showerror("Error", f"Could not delete video:\n{e}")

    # Load the first dropped video file without interrupting with a modal dialog
    def on_drop(self, event):
        self._set_drag_highlight(False)
        try:
            items = self.root.tk.splitlist(event.data)
            raw_path = items[0] if items else event.data.strip('{}')
        except Exception:
            raw_path = event.data.strip('{}')
        file_path = normalize_input_video_path(raw_path)
        if os.path.isfile(file_path) and file_path.lower().endswith((".mp4", ".avi", ".mov")):
            self.video_path.set(file_path)
            self.output_queue.put(f"[INFO] Loaded source video: {file_path}")
            if not self.tracker_running:
                self.status_var.set("Ready")
        else:
            messagebox.showerror("Invalid File", "Only video files (.mp4, .avi, .mov) are supported.")

    def _clear_console(self):
        self.output_text.configure(state="normal")
        self.output_text.delete("1.0", tk.END)
        self.output_text.configure(state="disabled")
        self._console_lines = 0
        self._auto_scroll = True
        self._console_paused = False
        self._refresh_console_meta()

    # Append a timestamped, severity-colored log line and cap history at 1000 lines
    def append_output(self, text):
        cleaned = text.replace('\r', '').strip()
        if not cleaned:
            return
        upper = cleaned.upper()
        if "[ERROR]" in upper or "❌" in cleaned or "TRACEBACK" in upper:
            tag = "err"
        elif "[WARNING]" in upper or "⚠" in cleaned:
            tag = "warn"
        elif "[SUCCESS]" in upper or "✅" in cleaned or "[DONE]" in upper:
            tag = "ok"
        elif "===" in cleaned or "GLYPHMOTION" in upper or "🚀" in cleaned:
            tag = "accent"
        else:
            tag = "info"
        ts = time.strftime("%H:%M:%S")
        self.output_text.configure(state="normal")
        self.output_text.insert(tk.END, f"{ts}  ", "ts")
        if cleaned.startswith("[OK]"):
            self.output_text.insert(tk.END, "[OK]", "ok")
            self.output_text.insert(tk.END, cleaned[4:] + "\n", "info")
        elif cleaned.startswith("[WARN]"):
            self.output_text.insert(tk.END, "[WARN]", "warn")
            self.output_text.insert(tk.END, cleaned[6:] + "\n", "info")
        else:
            self.output_text.insert(tk.END, cleaned + "\n", tag)
        line_count = int(self.output_text.index("end-1c").split(".")[0]) - 1
        if line_count > 1000:
            self.output_text.delete("1.0", f"{line_count - 1000 + 1}.0")
            line_count = 1000
        self._console_lines = max(0, line_count)
        if self._auto_scroll:
            self.output_text.see(tk.END)
        self.output_text.configure(state="disabled")
        self._console_paused = (not self._auto_scroll) and self._console_lines > 0
        self._refresh_console_meta()

    # Drain worker logs, telemetry, video probes, and finish state strictly on the main thread
    def poll_output_queue(self):
        while not self.output_queue.empty():
            line = self.output_queue.get()
            self.append_output(line)
        with self._progress_lock:
            prog = self._latest_progress
            self._latest_progress = None
            sysmon = self._latest_sysmon
            self._latest_sysmon = None
            vprobe = self._pending_video_probe
            self._pending_video_probe = None
            finish = self._pending_finish
            self._pending_finish = None
        if vprobe is not None:
            seq, dims, meta, frame = vprobe
            if seq == self._probe_seq and not self.tracker_running:
                self._video_meta_dims = dims
                self.input_info_var.set(meta)
                if frame is not None:
                    self.input_dot.config(fg=COL_OK)
                    self.update_video_label(self.video_input_label, frame)
                else:
                    self.input_dot.config(fg=COL_TEXT_MUTED)
        if sysmon is not None:
            self._update_sysmon(sysmon)
        if prog is not None:
            phase, current, total, detail, two_pass = prog
            extra = str(detail or "").strip()
            if total and total > 0:
                if str(self.progress.cget("mode")) != "determinate":
                    self.progress.stop()
                    self.progress.config(mode="determinate")
                clamped = min(current, total)
                if two_pass:
                    bar_max = total * 2
                    bar_val = clamped if phase.startswith("Pass 1") else total + clamped
                else:
                    bar_max = total
                    bar_val = clamped
                self.progress.config(maximum=bar_max, value=bar_val)
                pct = int(round((clamped / float(total)) * 100))
                overall = int(round((bar_val / float(bar_max)) * 100))
                self.status_var.set(f"{phase} · {clamped}/{total} ({pct}%) | {extra}" if extra else f"{phase} · {clamped}/{total} ({pct}%)")
                self.pct_label.config(fg=COL_ACCENT_TEXT)
                self.pct_var.set(f"{overall}%")
                dim_tail = f" · {self._video_meta_dims}" if self._video_meta_dims else ""
                self.input_info_var.set(f"Frame {clamped}/{total}{dim_tail}")
                # Pass 1 only indexes tracks, so let the user know preview starts in Pass 2
                if phase.startswith("Pass 1") and not self._output_has_frame:
                    self.output_dot.config(fg=COL_ACCENT)
                    self.output_info_var.set(f"Pass 1/2 · {clamped}/{total} ({pct}%)")
                    self._clear_viewport("output", f"Pass 1 / 2 — Tracking & indexing\n{clamped} of {total} frames ({pct}%) · preview streams in Pass 2")
                else:
                    self.output_dot.config(fg=COL_ACCENT)
                    self.output_info_var.set(f"{extra} · {clamped}/{total}" if extra else f"Live · {clamped}/{total}")
            else:
                if str(self.progress.cget("mode")) != "indeterminate":
                    self.progress.config(mode="indeterminate")
                    self.progress.start(20)
                self.status_var.set(f"{phase} · {current} frames | {extra}" if extra else f"{phase} · {current} frames")
                self.pct_label.config(fg=COL_ACCENT_TEXT)
                self.pct_var.set("···")
                self.output_info_var.set(f"{phase} · {current} frames")
        if finish is not None:
            self._on_run_finished(*finish)
        self.root.after(100, self.poll_output_queue)

    def poll_video_frames(self):
        """Polls queues for new video frames and updates the labels."""
        try:
            if not self.raw_frame_queue.empty():
                raw_frame = self.raw_frame_queue.get_nowait()
                self.update_video_label(self.video_input_label, raw_frame)

            if not self.processed_frame_queue.empty():
                processed_frame = self.processed_frame_queue.get_nowait()
                self.update_video_label(self.video_output_label, processed_frame)
        except queue.Empty:
            pass
        except Exception as e:
            self.output_queue.put(f"[ERROR] Video frame polling error: {e}")

        self.root.after(self.video_frame_delay_ms, self.poll_video_frames)

    def update_video_label(self, label_widget, frame):
        """Converts an OpenCV frame to PhotoImage and updates a Tkinter Label."""
        if frame is None:
            return

        label_width = label_widget.winfo_width() - 8
        label_height = label_widget.winfo_height() - 8

        if label_width < 40 or label_height < 40:
            label_width = 480
            label_height = 270

        h_frame, w_frame, _ = frame.shape

        # Fit frame inside the viewport without distorting its aspect ratio
        aspect_ratio_frame = w_frame / h_frame
        aspect_ratio_label = label_width / label_height

        new_width, new_height = label_width, label_height

        if aspect_ratio_frame > aspect_ratio_label:
            new_height = int(label_width / aspect_ratio_frame)
            new_width = label_width
        else:
            new_width = int(label_height * aspect_ratio_frame)
            new_height = label_height

        new_width = max(1, new_width)
        new_height = max(1, new_height)

        cv2image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        cv2image = cv2.resize(cv2image, (new_width, new_height), interpolation=cv2.INTER_AREA)

        img = Image.fromarray(cv2image)
        imgtk = ImageTk.PhotoImage(image=img)
        # Cache the latest frame so splitter or window resizes can redraw immediately
        side_key = getattr(label_widget, "_side_key", None)
        if side_key is not None:
            self._last_frames[side_key] = frame
            if side_key == "output":
                self._output_has_frame = True
        label_widget.imgtk = imgtk
        label_widget.config(image=imgtk, text="", cursor="arrow")


    # Validate settings, build pipeline arguments, and launch the tracking worker
    def run_tracker(self):
        if self.tracker_running:
            messagebox.showwarning("Busy", "Tracker is already running.")
            return
        video_path = normalize_input_video_path(self.video_path.get())
        if not video_path:
            messagebox.showerror("Error", "Please select a video file.")
            return
        if not os.path.exists(video_path) and not os.path.isabs(video_path):
            cand = os.path.join(os.path.dirname(os.path.abspath(__file__)), "input", video_path)
            if os.path.isfile(cand):
                video_path = cand
        if not os.path.isfile(video_path):
            messagebox.showerror("Error", "Selected video file does not exist.")
            return

        try:
            r, g, b = int(self.r_val.get()), int(self.g_val.get()), int(self.b_val.get())
            if not all(0 <= c <= 255 for c in (r, g, b)):
                raise ValueError
        except ValueError:
            messagebox.showerror("Error", "Box color RGB values must be integers between 0 and 255.")
            return

        try:
            conf = float(self.conf_var.get())
            if not (0.0 <= conf <= 1.0):
                raise ValueError
        except ValueError:
            messagebox.showerror("Error", "Confidence threshold must be between 0.0 and 1.0.")
            return

        try:
            crf = int(self.crf_var.get())
            if not (0 <= crf <= 51):
                raise ValueError
        except ValueError:
            messagebox.showerror("Error", "CRF must be an integer between 0 and 51.")
            return

        try:
            roi_opacity = int(self.roi_overlay_opacity_var.get())
            if not (0 <= roi_opacity <= 100):
                raise ValueError
        except ValueError:
            messagebox.showerror("Error", "ROI overlay opacity must be an integer between 0 and 100.")
            return

        roi_enabled = self.roi_enabled_var.get()
        try:
            roi_x = float(self.roi_x_var.get())
            roi_y = float(self.roi_y_var.get())
            roi_w = float(self.roi_w_var.get())
            roi_h = float(self.roi_h_var.get())
            if roi_enabled and (not (0.0 <= roi_x <= 1.0 and 0.0 <= roi_y <= 1.0) or roi_w <= 0.0 or roi_h <= 0.0 or roi_w > 1.0 or roi_h > 1.0):
                raise ValueError
        except ValueError:
            messagebox.showerror("Error", "ROI coordinates must be normalized values in [0, 1] with width and height > 0.")
            return

        classes_raw = self.classes_var.get().strip()
        if classes_raw == "*":
            allowed_classes = ["*"]
            all_classes = True
        else:
            allowed_classes = [c.strip() for c in classes_raw.split(",") if c.strip()] or list(DEFAULT_ALLOWED_CLASSES)
            all_classes = False

        # Create a timestamped output folder when automatic naming is selected
        parent_dir = os.path.dirname(os.path.abspath(__file__))
        output_base_dir = os.path.join(parent_dir, "output")
        out_spec = self.output_video_var.get().strip()
        created_output_dir = None
        if not out_spec or out_spec.lower() == DEFAULT_OUTPUT_VIDEO_PATH_MARKER:
            created_output_dir = os.path.join(output_base_dir, time.strftime("%d-%m-%Y-%H-%M-%S"))
            base_name = os.path.splitext(os.path.basename(video_path))[0]
            final_output_video_path = os.path.join(created_output_dir, f"{base_name}_tracked.mp4")
        else:
            final_output_video_path = out_spec if os.path.isabs(out_spec) else os.path.join(output_base_dir, out_spec)
            if not final_output_video_path.lower().endswith(".mp4"):
                final_output_video_path = os.path.splitext(final_output_video_path)[0] + ".mp4"

        engine_val, profile_val = self._selected_engine_profile()
        tracker_val = self.tracker_var.get()
        args = argparse.Namespace(
            input_video=video_path,
            model=self.model_var.get().strip() or DEFAULT_MODEL_PATH,
            output_video=os.path.abspath(final_output_video_path),
            allowed_classes=allowed_classes,
            confidence_threshold=conf,
            box_color=f"{r},{g},{b}",
            codec=self.codec_var.get().strip() or FFMPEG_VIDEO_CODEC,
            preset=self.preset_var.get().strip() or FFMPEG_PRESET,
            crf=crf,
            no_nvenc=not self.use_nvenc_var.get(),
            tracker=None if tracker_val == "auto" else tracker_val,
            engine=engine_val,
            v5_profile=profile_val,
            legacy_v45=profile_val == "legacy_v45",
            legacy_v40=profile_val == "legacy_v40",
            v5_tracklet_stitch=self.stitch_var.get(),
            v5_witness_gossip="true" if self.witness_gossip_var.get() else "false",
            v5_constellation_cut_rescue="true" if self.constellation_var.get() else "false",
            roi_enabled="true" if roi_enabled else "false",
            roi_x=roi_x,
            roi_y=roi_y,
            roi_width=roi_w,
            roi_height=roi_h,
            roi_show_overlay="true" if self.roi_show_overlay_var.get() else "false",
            roi_overlay_opacity=roi_opacity,
            watermark=self.watermark_enabled.get(),
        )

        if self.settings_win is not None and self.settings_win.winfo_exists():
            self.settings_win.destroy()
            self.settings_win = None
            self._v5_only_widgets = []

        # Lock editable controls and clear stale frames before starting the worker
        self._set_button_state(self.run_button, False)
        self._set_button_state(self.settings_button, False)
        if self.engine_combo is not None:
            self.engine_combo.config(state=tk.DISABLED)
        self._set_button_state(self.stop_button, True)
        self._set_run_badge("TRACKING", COL_ACCENT_TEXT, COL_ACCENT_SOFT, COL_BORDER_WARM)
        self.style.configure("Custom.Horizontal.TProgressbar", background=COL_ACCENT, lightcolor=COL_ACCENT, darkcolor=COL_ACCENT)
        self.tracker_running = True
        self._output_has_frame = False
        self.stop_event.clear()
        self.status_file_var.set(os.path.basename(video_path))
        self.input_dot.config(fg=COL_ACCENT)
        self.output_dot.config(fg=COL_WARN)
        self.output_info_var.set("Initializing…")
        if self.preview_enabled_var.get():
            self._clear_viewport("output", "Initializing model & encoder…\nOutput frames will appear once processing starts")
        else:
            self._clear_viewport("output", "Live preview disabled\nEnable it in Settings to view annotated frames")
        with self._progress_lock:
            self._latest_progress = None
            self._pending_finish = None
        self.progress.stop()
        self.progress.config(mode="indeterminate", maximum=100, value=0)
        self.progress.start(18)
        self.status_var.set("Starting…")
        self.pct_label.config(fg=COL_ACCENT_TEXT)
        self.pct_var.set("0%")

        while not self.raw_frame_queue.empty():
            self.raw_frame_queue.get_nowait()
        while not self.processed_frame_queue.empty():
            self.processed_frame_queue.get_nowait()

        self.video_playback_thread = threading.Thread(
            target=self._video_processing_loop,
            args=(
                args,
                created_output_dir,
                self.preview_enabled_var.get(),
                self.adaptive_hfdr_var.get(),
                self.adaptive_unsharp_var.get(),
                self.use_gpu_var.get(),
                all_classes,
            ),
            daemon=True,
        )
        self.video_playback_thread.start()

    def stop_tracker(self):
        if not self.tracker_running:
            return
        self.output_queue.put("[INFO] Stopping tracker...")
        self._set_button_state(self.stop_button, False)
        self._set_run_badge("STOPPING", COL_WARN, COL_WARN_SOFT, "#4a3812")
        self.output_dot.config(fg=COL_WARN)
        self.status_var.set("Stopping…")
        self.stop_event.set()

    # Cancel pending Tk timers and give the active worker a moment to exit cleanly
    def on_close(self):
        self._closing.set()
        for aid in (self._probe_after_id, *self._resize_after_ids.values()):
            if aid is not None:
                try:
                    self.root.after_cancel(aid)
                except Exception:
                    pass
        if self.tracker_running:
            self.stop_event.set()
            if self.video_playback_thread and self.video_playback_thread.is_alive():
                self.video_playback_thread.join(timeout=3.0)
        self.root.destroy()

    # Restore UI controls and update final status on the main thread
    def _on_run_finished(self, ok, cancelled, output_path, has_ffmpeg):
        with self._progress_lock:
            self._latest_progress = None
            self._pending_finish = None
        if str(self.progress.cget("mode")) == "indeterminate":
            self.progress.stop()
            self.progress.config(mode="determinate")
        if ok and not cancelled:
            self.style.configure("Custom.Horizontal.TProgressbar", background=COL_OK, lightcolor=COL_OK, darkcolor=COL_OK)
            self.progress.config(maximum=100, value=100)
            self.status_var.set("Completed")
            self.pct_label.config(fg=COL_OK)
            self.pct_var.set("100%")
            self._set_run_badge("COMPLETED", COL_OK, COL_OK_SOFT, "#1f412e")
            self.input_dot.config(fg=COL_OK)
            self.output_dot.config(fg=COL_OK)
            self.output_info_var.set(f"Saved · {os.path.basename(output_path)}")
        elif cancelled:
            self.progress.stop()
            self.progress.config(value=0)
            self.status_var.set("Cancelled")
            self.pct_var.set("")
            self._set_run_badge("CANCELLED", COL_TEXT_SEC, COL_INPUT, COL_BORDER)
            self.input_dot.config(fg=COL_OK if self._last_frames["input"] is not None else COL_TEXT_MUTED)
            self.output_dot.config(fg=COL_TEXT_MUTED)
            self.output_info_var.set("Cancelled")
            if not self._output_has_frame:
                self._clear_viewport("output")
        else:
            self.style.configure("Custom.Horizontal.TProgressbar", background=COL_ERR, lightcolor=COL_ERR, darkcolor=COL_ERR)
            self.progress.stop()
            self.status_var.set("Failed — see Console")
            self.pct_label.config(fg=COL_ERR)
            self.pct_var.set("ERR")
            self._set_run_badge("FAILED", COL_ERR, COL_DANGER_SOFT, "#4a2224")
            self.input_dot.config(fg=COL_OK if self._last_frames["input"] is not None else COL_TEXT_MUTED)
            self.output_dot.config(fg=COL_ERR)
            self.output_info_var.set("Failed")
            if not self._output_has_frame:
                self._clear_viewport("output", "Processing failed\nCheck the console below for details")
        self.tracker_running = False
        self._set_button_state(self.run_button, True)
        self._set_button_state(self.settings_button, True)
        if self.engine_combo is not None:
            self.engine_combo.config(state="readonly")
        self._set_button_state(self.stop_button, False)

        if ok and not cancelled and os.path.isfile(output_path):
            folder = os.path.abspath(os.path.dirname(output_path))
            msg = (
                f"Video processing complete. Do you want to open the output folder:\n{folder}?"
                if has_ffmpeg
                else f"ffmpeg not available. Silent video saved at: {output_path}\n\nDo you want to open the output folder:\n{folder}?"
            )
            if messagebox.askyesno("Open Folder", msg):
                try:
                    os.startfile(folder)
                except Exception as e:
                    self.output_queue.put(f"[WARNING] Could not open output folder: {e}")

    # Run the tracking pipeline on a background thread and push updates via thread-safe state
    def _video_processing_loop(self, args, created_output_dir, preview_enabled, adaptive_hfdr, adaptive_unsharp, use_gpu, all_classes):
        # Wait for startup probes so FFmpeg and NVENC availability flags are populated
        self._startup_done.wait()

        def on_progress(phase, current, total, detail, two_pass):
            with self._progress_lock:
                self._latest_progress = (phase, current, total, detail, two_pass)

        # Skip enqueuing preview frames if the UI hasn't consumed the previous pair yet
        def on_frame(raw_frame, annotated_frame):
            if not preview_enabled:
                return
            try:
                self.raw_frame_queue.put_nowait(raw_frame)
                self.processed_frame_queue.put_nowait(annotated_frame)
            except queue.Full:
                pass

        def want_preview():
            return preview_enabled and self.raw_frame_queue.empty() and self.processed_frame_queue.empty()

        ok = False
        try:
            ok = bool(run_pipeline(
                args=args,
                stop_event=self.stop_event,
                log_cb=self.output_queue.put,
                progress_cb=on_progress,
                frame_cb=on_frame if preview_enabled else None,
                want_preview=want_preview if preview_enabled else None,
                skip_startup_check=True,
                adaptive_hfdr=adaptive_hfdr,
                adaptive_unsharp=adaptive_unsharp,
                use_gpu=use_gpu,
                all_classes=all_classes,
            ))
        except Exception as e:
            self.output_queue.put(f"❌ [ERROR] {e}")
            ok = False

        cancelled = self.stop_event.is_set()
        if cancelled:
            self.output_queue.put("[INFO] Tracking cancelled. No files saved.")
        # Remove the empty timestamped folder if tracking was cancelled or failed
        if (cancelled or not ok) and created_output_dir:
            try:
                if os.path.isdir(created_output_dir) and not os.listdir(created_output_dir):
                    os.rmdir(created_output_dir)
            except Exception as e:
                self.output_queue.put(f"[WARNING] Cleanup error: {e}")

        # Hand completion back to poll_output_queue instead of touching Tk from a worker thread
        with self._progress_lock:
            self._pending_finish = (ok, cancelled, args.output_video, bool(ot_backend.FFMPEG_AVAILABLE))


if __name__ == "__main__":
    root = TkinterDnD.Tk()
    # Pass -d on the command line to expose the engine selector dropdown
    app = App(root, dev_mode="-d" in sys.argv[1:])
    root.mainloop()