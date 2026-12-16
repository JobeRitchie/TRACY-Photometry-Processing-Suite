"""The Data > Video tab: watch a recording's video and trace together, line the
two up, and export stretches of them as clips. The work is done in tracy_video.
"""

import importlib
import os
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np

import tracy_video as tv

SIGNALS = {'Z-score': ('zscore', 'Z-score'),
           'dF/F (motion corrected)': ('corrected', 'dF/F')}
ZOOMS = {'5 s': 5, '10 s': 10, '30 s': 30, '1 min': 60, '2 min': 120, '5 min': 300,
         'Whole recording': None}
NO_BOUTS, ALL_BOUTS = 'None', 'All behaviors'
GRAY = '#6b7785'

MANUAL_STEPS = """TRACY can install both tools itself with the Install button. To do it by hand instead:

VIDEO READER (needed to play videos)
1. Open a terminal (Windows: press Start and type "cmd").
2. Paste this line and press Enter:
{reader}

CLIP EXPORTER (ffmpeg, needed to save clips)
Option A, easiest: paste this line in the same terminal:
{ffmpeg}

Option B, the standard ffmpeg program:
  Windows: paste  winget install Gyan.FFmpeg
  Mac: paste  brew install ffmpeg
  Or download it from https://ffmpeg.org/download.html, unzip it, and
  use Locate ffmpeg to point TRACY at ffmpeg.exe in its "bin" folder.

When done, press Check Again. If a tool is still not found, restart TRACY."""


class VideoTab:
    def __init__(self, app, tab):
        self.app, self.root, self.tab = app, app.root, tab
        # TRACY runs as __main__, so importing it by name would load a second
        # copy that does not know the channel names the user has set.
        self.channel_label = sys.modules[type(app).__module__].channel_label
        self.px = app.ui_px
        self.reader = None
        self.align = None
        self.subject = None
        self.traces, self.bouts = [], []
        self.duration = (0.0, 1.0)        # recording time covered by video or trace
        self.now = 0.0
        self.center = 0.0                 # middle of the trace view
        self.selection = None
        self.clips = []
        self.matching = None              # frame waiting for its trace moment
        self.playing = None               # (wall clock, recording time) at start
        self.stop_at = None
        self._job = self._drag = self._overview = None
        self._photos = {}
        self._stale = True
        self.ffmpeg = None
        self._ffmpeg_checked = False
        self._build()

    # ── Layout ──────────────────────────────────────────────────────────────
    def _build(self):
        app, px = self.app, self.px
        source, settings, output, actions = app.make_layout_zones(
            self.tab, selection_title="Recording & Video",
            settings_title="Trace & Alignment", help_key='Video')

        self.subject_var = tk.StringVar()
        ttk.Label(source, text="Recording:").pack(anchor='w')
        self.subject_combo = ttk.Combobox(source, textvariable=self.subject_var,
                                          state='readonly', width=26)
        self.subject_combo.pack(fill='x')
        self.subject_combo.bind('<<ComboboxSelected>>', lambda e: self.load_subject())
        self.file_label = ttk.Label(source, text="", foreground=GRAY,
                                    wraplength=px(300), justify='left')
        self.file_label.pack(anchor='w', pady=(px(4), 0))
        row = ttk.Frame(source)
        row.pack(fill='x', pady=(px(4), 0))
        self._button(row, "Add Video...", self.choose_video).pack(side='left')
        self._button(row, "Add Folder...", self.choose_folder).pack(
            side='left', padx=px(4))
        self.remove_button = self._button(row, "Remove", self.remove_video)
        self.remove_button.pack(side='left')
        ttk.Label(source, text="Add Folder finds each recording's video by name.",
                  foreground=GRAY, wraplength=px(300)).pack(anchor='w', pady=(px(3), 0))

        # Trace
        settings.grid_columnconfigure(1, weight=1)
        ttk.Label(settings, text="Signal:").grid(row=0, column=0, sticky='w')
        self.signal_var = tk.StringVar(value='Z-score')
        self._combo(settings, self.signal_var, list(SIGNALS), self.load_traces).grid(
            row=0, column=1, sticky='ew', pady=1)
        ttk.Label(settings, text="Channels:").grid(row=1, column=0, sticky='nw')
        self.channel_frame = ttk.Frame(settings)
        self.channel_frame.grid(row=1, column=1, sticky='w')
        self.channel_vars = {}
        ttk.Label(settings, text="Mark bouts:").grid(row=2, column=0, sticky='w')
        self.bout_var = tk.StringVar(value=NO_BOUTS)
        self.bout_combo = self._combo(settings, self.bout_var, [NO_BOUTS],
                                      self.load_traces)
        self.bout_combo.grid(row=2, column=1, sticky='ew', pady=1)
        row = ttk.Frame(settings)
        row.grid(row=3, column=1, sticky='w')
        self._button(row, "< Previous Bout", lambda: self.jump_bout(-1)).pack(side='left')
        self._button(row, "Next Bout >", lambda: self.jump_bout(1)).pack(
            side='left', padx=px(4))

        # Alignment
        ttk.Separator(settings).grid(row=4, column=0, columnspan=2, sticky='ew',
                                     pady=px(8))
        ttk.Label(settings, text="Line up video and trace",
                  font=('Segoe UI', 9, 'bold')).grid(row=5, column=0, columnspan=2,
                                                     sticky='w')
        self.align_label = ttk.Label(settings, text="", foreground=GRAY,
                                     wraplength=px(300), justify='left')
        self.align_label.grid(row=6, column=0, columnspan=2, sticky='w', pady=(0, px(4)))
        row = ttk.Frame(settings)
        row.grid(row=7, column=0, columnspan=2, sticky='w')
        self.match_button = self._button(row, "Match a Moment", self.toggle_match)
        self.match_button.pack(side='left')
        self._button(row, "Reset", self.reset_alignment).pack(side='left', padx=px(4))
        form = ttk.Frame(settings)
        form.grid(row=8, column=0, columnspan=2, sticky='w', pady=(px(5), 0))
        self.offset_var, self.fps_var = tk.StringVar(), tk.StringVar()
        ttk.Label(form, text="Video started early by (s):").grid(row=0, column=0, sticky='w')
        offset = ttk.Spinbox(form, textvariable=self.offset_var, width=9, increment=0.05,
                             from_=-36000, to=36000, format='%.3f',
                             command=self.apply_alignment)
        offset.grid(row=0, column=1, padx=px(4))
        ttk.Label(form, text="Video frames per second:").grid(row=1, column=0, sticky='w')
        self.fps_entry = ttk.Entry(form, textvariable=self.fps_var, width=11)
        self.fps_entry.grid(row=1, column=1, padx=px(4), pady=1)
        for entry in (offset, self.fps_entry):
            entry.bind('<Return>', lambda e: self.apply_alignment())
            entry.bind('<FocusOut>', lambda e: self.apply_alignment())
        ttk.Label(settings, text="This moves the video in this tab only. Bouts and "
                  "analyses are not changed.", foreground=GRAY, wraplength=px(300),
                  justify='left').grid(row=9, column=0, columnspan=2, sticky='w',
                                       pady=(px(3), 0))

        # Clips
        ttk.Separator(settings).grid(row=10, column=0, columnspan=2, sticky='ew',
                                     pady=px(8))
        ttk.Label(settings, text="Clips to export",
                  font=('Segoe UI', 9, 'bold')).grid(row=11, column=0, columnspan=2,
                                                     sticky='w')
        self.clip_list = tk.Listbox(settings, height=4, exportselection=False)
        self.clip_list.grid(row=12, column=0, columnspan=2, sticky='ew')
        self.clip_list.bind('<<ListboxSelect>>', self._clip_picked)
        row = ttk.Frame(settings)
        row.grid(row=13, column=0, columnspan=2, sticky='w', pady=(px(3), 0))
        self._button(row, "Remove Clip", self.remove_clip).pack(side='left')
        ttk.Label(row, text="Optional: to export several at once.",
                  foreground=GRAY).pack(side='left', padx=px(4))

        self.export_button = ttk.Button(actions, text="Export Clip...",
                                        command=self.open_export)
        self.export_button.pack(side='left', fill='x', expand=True)
        self._button(actions, "Video Tools...", self.open_setup).pack(
            side='left', padx=(px(4), 0))

        # The player fills its pane instead of scrolling, so it takes the place
        # of the zone's scrolling viewport.
        host = output._scroll_canvas.master
        for child in host.winfo_children():
            if child.winfo_manager() == 'pack':
                child.pack_forget()
            elif child.winfo_manager() == 'grid':
                child.grid_forget()
        self.stage = ttk.Frame(host)
        self.stage.pack(fill='both', expand=True)
        self.player = ttk.Frame(self.stage)
        self.setup_card = ttk.Frame(self.stage)
        self._build_player(self.player)
        self.tab.bind('<Map>', self._shown)

    def _button(self, parent, text, command):
        return ttk.Button(parent, text=text, command=command, style='Compact.TButton')

    def _combo(self, parent, var, values, command, width=16):
        box = ttk.Combobox(parent, textvariable=var, values=values, state='readonly',
                           width=width)
        box.bind('<<ComboboxSelected>>', lambda e: command())
        return box

    def _build_player(self, p):
        px = self.px
        p.grid_columnconfigure(0, weight=1)
        p.grid_rowconfigure(0, weight=5, minsize=px(120))
        p.grid_rowconfigure(3, weight=3, minsize=px(90))
        # Small requested sizes: the canvases take the room there is and must
        # never push the window wider or taller themselves.
        self.video_canvas = tk.Canvas(p, width=px(200), height=px(120), bg='#15181c',
                                      highlightthickness=0, takefocus=True)
        self.video_canvas.grid(row=0, column=0, sticky='nsew')
        bar = ttk.Frame(p)
        bar.grid(row=1, column=0, sticky='ew', pady=px(4))
        for text, way in (("<", -1), (">", 1)):
            button = self._button(bar, text, lambda way=way: self.step(way))
            button.configure(width=3)
            button.pack(side='left')
            if way < 0:
                before_play = button
        self.play_button = self._button(bar, "Play", self.toggle_play)
        self.play_button.configure(width=7)
        self.play_button.pack(side='left', padx=px(3), after=before_play)
        ttk.Label(bar, text="Speed:").pack(side='left', padx=(px(10), px(3)))
        self.speed_var = tk.StringVar(value='1x')
        self._combo(bar, self.speed_var, tv.SPEEDS, self._restart_clock, 6).pack(side='left')
        ttk.Label(bar, text="Show:").pack(side='left', padx=(px(10), px(3)))
        self.zoom_var = tk.StringVar(value='30 s')
        self._combo(bar, self.zoom_var, list(ZOOMS), self._zoom_picked, 15).pack(side='left')
        self.zoom = 30.0
        # On a line of its own: beside the controls it is cut off in a small window.
        self.time_label = ttk.Label(p, text="")
        self.time_label.grid(row=2, column=0, sticky='w')

        self.trace_canvas = tk.Canvas(p, width=px(200), height=px(90), bg='white',
                                      highlightthickness=0, cursor='crosshair',
                                      takefocus=True)
        self.trace_canvas.grid(row=3, column=0, sticky='nsew')
        self.over_canvas = tk.Canvas(p, width=px(200), height=px(38), bg='white',
                                     highlightthickness=0, cursor='hand2')
        self.over_canvas.grid(row=4, column=0, sticky='ew', pady=(px(3), 0))

        clip = ttk.Frame(p)
        clip.grid(row=5, column=0, sticky='ew', pady=(px(4), 0))
        self.start_var, self.end_var = tk.StringVar(), tk.StringVar()
        set_start = self._button(clip, "Set Start", lambda: self.set_edge(0))
        set_start.configure(width=9)
        set_start.pack(side='left')
        self._edge_entry(clip, self.start_var)
        set_end = self._button(clip, "Set End", lambda: self.set_edge(1))
        set_end.configure(width=8)
        set_end.pack(side='left', padx=(px(8), 0))
        self._edge_entry(clip, self.end_var)
        self.clip_buttons = [
            self._button(clip, "Play Clip", self.play_clip),
            self._button(clip, "Add Clip", self.add_clip),
            self._button(clip, "Clear", self.clear_selection)]
        for b, width in zip(self.clip_buttons, (9, 9, 6)):
            b.configure(width=width)
        for b in self.clip_buttons:
            b.pack(side='left', padx=(px(6), 0))
        self.hint = ttk.Label(p, text="", foreground=GRAY, wraplength=px(700),
                              justify='left')
        self.hint.grid(row=6, column=0, sticky='w', pady=(px(3), 0))

        for canvas in (self.video_canvas, self.trace_canvas, self.over_canvas):
            canvas.bind('<Configure>', self._resized)
            canvas.bind('<space>', lambda e: self.toggle_play())
            canvas.bind('<Left>', lambda e: self.step(-1))
            canvas.bind('<Right>', lambda e: self.step(1))
            canvas.bind('<Shift-Left>', lambda e: self.seek(self.now - 1))
            canvas.bind('<Shift-Right>', lambda e: self.seek(self.now + 1))
            canvas.bind('i', lambda e: self.set_edge(0))
            canvas.bind('o', lambda e: self.set_edge(1))
            canvas.bind('<Escape>', lambda e: self._cancel_match())
        self.video_canvas.bind('<Button-1>', lambda e: (self.video_canvas.focus_set(),
                                                        self.toggle_play()))
        self.trace_canvas.bind('<Button-1>', self._trace_press)
        self.trace_canvas.bind('<B1-Motion>', self._trace_drag)
        self.trace_canvas.bind('<ButtonRelease-1>', self._trace_release)
        self.trace_canvas.bind('<MouseWheel>', self._trace_wheel)
        self.over_canvas.bind('<Button-1>', self._overview_go)
        self.over_canvas.bind('<B1-Motion>', self._overview_go)

    def _edge_entry(self, parent, var):
        entry = ttk.Entry(parent, textvariable=var, width=8)
        entry.pack(side='left', padx=(self.px(3), 0))
        entry.bind('<Return>', lambda e: self.edges_typed())
        entry.bind('<FocusOut>', lambda e: self.edges_typed())

    # ── Setup of the optional tools ─────────────────────────────────────────
    def check_ffmpeg(self, again=False):
        if again or not self._ffmpeg_checked:
            self.ffmpeg = tv.find_ffmpeg(self.app._load_ui_prefs().get('ffmpeg_path'))
            self._ffmpeg_checked = True
        return self.ffmpeg

    def _show_stage(self):
        """Player when videos can be read, otherwise the setup card."""
        ready = tv.load_cv2() is not None
        show, hide = ((self.player, self.setup_card) if ready
                      else (self.setup_card, self.player))
        hide.pack_forget()
        if not ready and not self.setup_card.winfo_children():
            self.build_setup(self.setup_card)
        show.pack(fill='both', expand=True)
        return ready

    def build_setup(self, parent, close=None):
        """Fill *parent* with the tool status and the buttons that fix it."""
        px = self.px
        for child in parent.winfo_children():
            child.destroy()
        box = ttk.Frame(parent, padding=px(20))
        box.pack(anchor='n', fill='both', expand=True)
        reader, ffmpeg = tv.load_cv2() is not None, bool(self.check_ffmpeg(again=True))
        ttk.Label(box, text="Video tools", font=('Segoe UI', 14, 'bold')).pack(anchor='w')
        ttk.Label(box, text=("Everything is installed." if reader and ffmpeg else
                             "The Video tab needs two free tools. This is a one-time "
                             "setup and takes about a minute."),
                  wraplength=px(520), justify='left').pack(anchor='w', pady=(px(2), px(10)))
        for ok, name, why in (
                (reader, "Video reader (OpenCV)", "plays videos in this tab"),
                (ffmpeg, "Clip exporter (ffmpeg)", "saves clips as MP4 or GIF")):
            line = ttk.Frame(box)
            line.pack(anchor='w', pady=px(2))
            ttk.Label(line, text="Installed" if ok else "Missing", width=10,
                      foreground='#1e7e45' if ok else '#b3421e',
                      font=('Segoe UI', 9, 'bold')).pack(side='left')
            ttk.Label(line, text=f"{name}: {why}").pack(side='left')
        row = ttk.Frame(box)
        row.pack(anchor='w', pady=px(12))
        rebuild = lambda: self._setup_changed(parent, close)
        install = ttk.Button(row, text="Install Missing Tools")
        install.configure(state='disabled' if reader and ffmpeg else 'normal',
                          command=lambda: self._install(install, log, rebuild))
        install.pack(side='left')
        ttk.Button(row, text="Locate ffmpeg...",
                   command=lambda: self._locate_ffmpeg(rebuild)).pack(side='left', padx=px(6))
        ttk.Button(row, text="Manual Steps", command=lambda: self._manual(log)).pack(side='left')
        ttk.Button(row, text="Check Again", command=rebuild).pack(side='left', padx=px(6))
        if close:
            ttk.Button(row, text="Close", command=close).pack(side='left')
        log = tk.Text(box, height=16, width=78, wrap='word', relief='flat',
                      font=('Segoe UI', 9), state='disabled')
        log.pack(fill='both', expand=True)
        if reader and ffmpeg:
            self._write(log, f"Clips are saved with:\n{self.ffmpeg}")

    @staticmethod
    def _write(log, text, replace=True):
        if not log.winfo_exists():
            return
        log.configure(state='normal')
        if replace:
            log.delete('1.0', 'end')
        log.insert('end', text)
        log.see('end')
        log.configure(state='disabled')

    def _manual(self, log):
        line = lambda *need: subprocess.list2cmdline(tv.install_command(*need))
        self._write(log, MANUAL_STEPS.format(reader=line(True, False),
                                             ffmpeg=line(False, True)))
        log.see('1.0')

    def _setup_changed(self, parent, close):
        importlib.invalidate_caches()
        self.build_setup(parent, close)
        if tv.load_cv2() is not None and not self.player.winfo_ismapped():
            self._stale = True
            self._shown()

    def _locate_ffmpeg(self, done):
        kinds = ([("ffmpeg", "ffmpeg.exe")] if os.name == 'nt' else []) + [("All files", "*")]
        path = filedialog.askopenfilename(parent=self.tab, title="Locate ffmpeg",
                                          filetypes=kinds)
        if not path:
            return
        if not tv.ffmpeg_works(path):
            messagebox.showerror("Locate ffmpeg", "That file is not a working ffmpeg. "
                                 "Choose ffmpeg.exe, usually in a folder named bin.",
                                 parent=self.tab)
            return
        self.app._save_ui_prefs({'ffmpeg_path': path})
        done()

    def _install(self, button, log, done):
        cmd = tv.install_command(tv.load_cv2() is None, not self.check_ffmpeg())
        if cmd is None:
            return done()
        button.configure(state='disabled', text="Installing...")
        self._write(log, "Downloading and installing. This needs an internet connection.\n\n")
        lines = queue.Queue()

        def run():
            try:
                proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                        text=True, errors='replace',
                                        creationflags=tv.SUBPROCESS_NO_WINDOW)
                for text in proc.stdout:
                    lines.put(text)
                lines.put(proc.wait())
            except OSError as e:
                lines.put(f"{e}\n")
                lines.put(1)

        def poll():
            while not lines.empty():
                item = lines.get()
                if isinstance(item, str):
                    self._write(log, item, replace=False)
                    continue
                if item == 0:
                    done()
                else:
                    self._write(log, "\nThe installation did not finish. Press Manual "
                                "Steps for another way.", replace=False)
                    if button.winfo_exists():
                        button.configure(state='normal', text="Install Missing Tools")
                return
            self.root.after(150, poll)

        threading.Thread(target=run, daemon=True).start()
        poll()

    def _dialog(self, title):
        win = tk.Toplevel(self.root)
        win.title(title)
        win.transient(self.root)
        return win

    def open_setup(self):
        win = self._dialog("Video Tools")
        self.build_setup(win, win.destroy)

    # ── Recordings and videos ───────────────────────────────────────────────
    def refresh_subjects(self):
        """Called by the app whenever the set of processed recordings changes."""
        self._stale = True
        if self.tab.winfo_ismapped():
            self._shown()

    def _shown(self, event=None):
        if event is not None and event.widget is not self.tab:
            return
        self._show_stage()
        if not self._stale:
            return
        self._stale = False
        names = sorted(self.app.processed_data)
        self.subject_combo.configure(values=names)
        if self.subject_var.get() not in names:
            linked = [s for s in names if self.record(s).get('path')]
            self.subject_var.set((linked or names or [''])[0])
        self.load_subject()

    def record(self, subject=None):
        """The stored video settings of a recording (empty when it has none)."""
        return (self.app.params.get('video_files') or {}).get(subject or self.subject, {})

    def _store(self, subject, **values):
        files = self.app.params.get('video_files')
        if not isinstance(files, dict):
            files = self.app.params['video_files'] = {}
        files.setdefault(subject, {}).update(values)

    def _save(self):
        if self.app.current_project:
            self.app.save_project_config(quiet=True)

    def choose_video(self):
        if not self.subject:
            messagebox.showinfo("Add Video", "Open a project and process a recording "
                                "first.", parent=self.tab)
            return
        patterns = ' '.join('*' + e for e in tv.VIDEO_EXTENSIONS)
        path = filedialog.askopenfilename(
            parent=self.tab, title=f"Video for {self.subject}",
            filetypes=[("Videos", patterns), ("All files", "*.*")])
        if path:
            self.app.params.setdefault('video_files', {})[self.subject] = {'path': path}
            self._save()
            self.load_subject()

    def choose_folder(self):
        subjects = sorted(self.app.processed_data)
        if not subjects:
            messagebox.showinfo("Add Folder", "Open a project and process a recording "
                                "first.", parent=self.tab)
            return
        folder = filedialog.askdirectory(parent=self.tab, title="Folder with the videos")
        if not folder:
            return
        files = tv.find_video_files(folder)
        missing = [s for s in subjects
                   if not os.path.exists(self.record(s).get('path') or '')]
        matched, ambiguous = tv.match_videos(subjects, files)
        added = {s: p for s, p in matched.items() if s in missing}
        for s, p in added.items():
            # A recording whose video merely moved keeps its alignment.
            old = self.record(s).get('path')
            if old and os.path.basename(old) != os.path.basename(p):
                self.app.params['video_files'].pop(s)
            self._store(s, path=p)
        if added:
            self._save()
        lines = [f"{len(files)} video(s) found, {len(added)} recording(s) matched."]
        unsure = sorted(s for s in ambiguous if s in missing)
        if unsure:
            lines.append("\nMore than one video fits these, so use Add Video for them:\n  "
                         + ", ".join(unsure[:15]) + (" ..." if len(unsure) > 15 else ""))
        left = len(missing) - len(added) - len(unsure)
        if left:
            lines.append(f"\n{left} recording(s) still have no video. A video is matched "
                         "when its file name contains the recording's name.")
        messagebox.showinfo("Add Folder", "\n".join(lines), parent=self.tab)
        if self.subject not in added and added and not self.record().get('path'):
            self.subject_var.set(sorted(added)[0])
        self.load_subject()

    def remove_video(self):
        if self.record().get('path') and messagebox.askyesno(
                "Remove Video", f"Unlink the video from {self.subject}? The video file "
                "itself is not deleted.", parent=self.tab):
            self.app.params['video_files'].pop(self.subject, None)
            self._save()
            self.load_subject()

    def load_subject(self):
        """Open the chosen recording's video and traces."""
        self.pause()
        self._cancel_match()
        if self.reader:
            self.reader.close()
            self.reader = None
        new = self.subject_var.get() or None
        if new != self.subject:
            self.selection, self.clips = None, []
            self.now = self.center = 0.0
        self.subject = new
        path = self.record().get('path') if new else None
        note = ("No recordings yet. Open a project or process your data first."
                if not new else "No video added for this recording.")
        if path:
            note = os.path.basename(path)
            if not os.path.exists(path):
                note += "\nThis file was moved or its drive is not connected. Add it again."
            else:
                try:
                    self.reader = tv.VideoReader(path)
                    note += (f"\n{self.reader.width} x {self.reader.height}, "
                             f"{self.reader.fps:.4g} fps, "
                             f"{tv.clock_text(self.reader.count / self.reader.fps)}")
                except Exception as e:
                    note += f"\n{e}"
        self.file_label.configure(text=note)
        self.remove_button.configure(state='normal' if path else 'disabled')
        self._load_channels()
        self._load_alignment()
        self.load_traces()
        self._show_selection()
        self._fill_clips()

    def _data(self):
        return self.app.processed_data.get(self.subject) or {}

    def _load_channels(self):
        for child in self.channel_frame.winfo_children():
            child.destroy()
        data, old = self._data(), {k: v.get() for k, v in self.channel_vars.items()}
        self.channel_vars = {}
        for i, name in enumerate(self.app._ordered_channel_names(data) if data else []):
            var = self.channel_vars[name] = tk.BooleanVar(value=old.get(name, True))
            ttk.Checkbutton(self.channel_frame, text=self.channel_label(name), variable=var,
                            command=self.load_traces).grid(row=i // 2, column=i % 2, sticky='w')
        names = list(data.get('bouts') or {})
        self.bout_combo.configure(
            values=[NO_BOUTS] + ([ALL_BOUTS] if len(names) > 1 else []) + names)
        if self.bout_var.get() not in (NO_BOUTS, ALL_BOUTS, *names):
            self.bout_var.set(NO_BOUTS)

    def _array(self, data, kind, channel):
        """The processed table that holds *channel*, as get_channel_signal picks it."""
        wl = self.app.resolve_channel_wavelength(data, channel)
        for key in (f'{kind}_{wl}', kind):
            arr = data.get(key)
            if isinstance(arr, np.ndarray) and arr.ndim == 2 and arr.shape[1] > 2 + channel:
                return arr
        return None

    def _row_times(self):
        data = self._data()
        beh, z = data.get('beh_synced'), self._array(data, 'zscore', 0) if data else None
        if beh is None or z is None or np.ndim(beh) != 2 or not len(beh):
            return None
        return tv.row_times(beh, z)

    def load_traces(self):
        data = self._data()
        kind, self.ylabel = SIGNALS[self.signal_var.get()]
        self.traces = []
        for i, (name, var) in enumerate(self.channel_vars.items()):
            arr = self._array(data, kind, i) if var.get() else None
            if arr is not None:
                self.traces.append(tv.Trace(self.channel_label(name), arr[:, 0] * 60.0,
                                            arr[:, 2 + i]))
        self.bouts = []
        bouts, pick = data.get('bouts') or {}, self.bout_var.get()
        names = list(bouts) if pick == ALL_BOUTS else [pick] if pick in bouts else []
        rows = self._row_times() if names else None
        if rows is not None:
            for name in names:
                entry = bouts[name] if isinstance(bouts[name], dict) else {}
                starts = list(entry.get('onset_frames') or [])
                ends = list(entry.get('end_frames') or [])
                spans = []
                for k, s in enumerate(starts):
                    e = ends[k] if k < len(ends) and ends[k] is not None else s
                    e = e if np.isfinite(e) and e >= s else s
                    if np.isfinite(s) and 0 <= s < len(rows):
                        spans.append((float(rows[int(s)]),
                                      float(rows[min(int(e), len(rows) - 1)])))
                self.bouts.append((name, spans))
        edges = [(tr.t[0], tr.t[-1]) for tr in self.traces if len(tr.t)]
        if self.reader and self.align:
            edges.append((self.align.time_of(0), self.align.time_of(self.reader.count)))
        self.duration = ((min(a for a, _b in edges), max(b for _a, b in edges))
                         if edges else (0.0, 1.0))
        font = self.px(12)
        self.painter = tv.TracePainter(self.traces, self.bouts, self.ylabel, font_px=font)
        self._overview = None
        self.seek(self.now, center=False)

    # ── Alignment ───────────────────────────────────────────────────────────
    def _load_alignment(self):
        rec, self.align = self.record(), None
        self.match_button.configure(state='normal' if self.reader else 'disabled')
        if not self.reader:
            self.offset_var.set('')
            self.fps_var.set('')
            self.align_label.configure(text="Add a video to line it up.")
            return
        fps, offset = float(rec.get('fps') or self.reader.fps), float(rec.get('offset') or 0)
        times, first, text = None, 0, ""
        data = self._data()
        if not rec.get('fps') and self.app._bout_timeline(self.subject) == 'video':
            times = self._row_times()
            if times is not None and tv.clock_fits_video(times, fps, self.reader.count):
                first = int((data.get('session_bound_frames') or [0])[0] or 0)
                text = "Matched frame by frame with the clock in the behavior file."
            else:
                times = None
                text = ("The behavior file does not have one row per video frame, so "
                        "the video is placed by its frame rate. ")
        self.align = tv.Alignment(fps, offset, times, first)
        if rec.get('matches'):
            text = ("Lined up by eye" + (" at two moments." if rec.get('fps') else "."))
        elif times is None:
            text += ("Assumes the video and photometry started together. Check it with "
                     "a moment you can see in both.")
            traces = self._array(data, 'zscore', 0)
            if traces is not None and len(traces):
                length, video = traces[-1, 0] * 60.0, self.reader.count / fps
                if video and abs(video - length) > 0.05 * max(video, length):
                    text += (f" Note: the video lasts {tv.clock_text(video)} but the "
                             f"recording {tv.clock_text(length)}.")
        self.align_label.configure(text=text)
        self.offset_var.set(f"{offset:.3f}")
        self.fps_var.set(f"{fps:.6g}")
        # A clocked video has no rate to set: every frame has its own time.
        self.fps_entry.configure(state='disabled' if self.align.clocked else 'normal')

    def _set_alignment(self, **values):
        self._store(self.subject, **values)
        self._save()
        self._load_alignment()
        self.load_traces()

    def apply_alignment(self):
        """Use the typed offset and frame rate."""
        if not self.align:
            return
        try:
            offset, fps = float(self.offset_var.get()), float(self.fps_var.get())
            if not (np.isfinite(offset) and 0 < fps <= 1000):
                raise ValueError
        except ValueError:
            self.offset_var.set(f"{self.align.offset:.3f}")
            self.fps_var.set(f"{self.align.fps:.6g}")
            return
        changed = {}
        if abs(offset - self.align.offset) > 6e-4:
            changed['offset'] = offset
        if f"{fps:.6g}" != f"{self.align.fps:.6g}":
            changed['fps'] = None if abs(fps - self.reader.fps) < 1e-4 else fps
        if changed:
            self._set_alignment(matches=[], **changed)

    def reset_alignment(self):
        if self.align:
            self._cancel_match()
            self._set_alignment(offset=0.0, fps=None, matches=[])

    def toggle_match(self):
        if self.matching is not None:
            self._cancel_match()
        elif self.align:
            self.pause()
            self.matching = self.align.frame_at(self.now)
            self.match_button.configure(text="Cancel Match")
            self._hint()

    def _cancel_match(self):
        if self.matching is not None:
            self.matching = None
            self.match_button.configure(text="Match a Moment")
            self._hint()

    def _finish_match(self, t):
        frame = self.matching
        self._cancel_match()
        point = [int(frame), float(t)]
        earlier = [m for m in self.record().get('matches') or []
                   if abs(m[1] - t) >= 60 and m[0] != frame]
        self.now = t
        if earlier and not self.align.clocked and messagebox.askyesno(
                "Match a Moment", "You already matched a moment at "
                f"{tv.clock_text(earlier[-1][1])}. Use both, so the video also stays in "
                "step in between?\n\nChoose No to keep only the new match.",
                parent=self.tab):
            try:
                fps, offset = tv.rate_from_matches(earlier[-1], point)
            except ValueError as e:
                messagebox.showerror("Match a Moment", str(e), parent=self.tab)
                return
            if abs(fps / self.align.fps - 1) > 0.02 and not messagebox.askyesno(
                    "Match a Moment", f"That means the video really runs at {fps:.4g} "
                    f"frames per second, not {self.align.fps:.4g}. Use it?",
                    parent=self.tab):
                return
            self._set_alignment(fps=fps, offset=offset, matches=[earlier[-1], point])
        else:
            self._set_alignment(offset=self.align.offset_matching(frame, t),
                                matches=[point])

    # ── Moving around ───────────────────────────────────────────────────────
    def view(self):
        """Recording times at the left and right edge of the trace."""
        if self.zoom is None:
            return self.duration
        return self.center - self.zoom / 2, self.center + self.zoom / 2

    def seek(self, t, center=True):
        lo, hi = self.duration
        self.now = float(min(max(t, lo), hi))
        if center or not self.view()[0] <= self.now <= self.view()[1]:
            self.center = self.now
        self._restart_clock()
        self.redraw()

    def step(self, frames):
        self.pause()
        if self.align:
            # Half a frame in, so rounding can never land on the neighbor.
            f = self.align.frame_at(self.now) + frames
            self.seek((self.align.time_of(f) + self.align.time_of(f + 1)) / 2, center=False)
        else:
            self.seek(self.now + frames / 30.0, center=False)

    def jump_bout(self, way):
        starts = sorted({a for _n, spans in self.bouts for a, _b in spans})
        ahead = [a for a in starts if (a - self.now) * way > 0.02]
        if ahead:
            self.seek(ahead[0] if way > 0 else ahead[-1])
        elif not starts:
            self._hint("Choose a behavior under Mark bouts to step through its bouts.")

    def toggle_play(self):
        if self.playing:
            self.pause()
        elif self.subject:
            self._cancel_match()
            if self.now >= self.duration[1] - 0.05:
                self.seek(self.duration[0])
            self.stop_at = None
            self._play()

    def _play(self):
        self.playing = (time.perf_counter(), self.now)
        self.play_button.configure(text="Pause")
        self._tick()

    def pause(self):
        self.playing = self.stop_at = None
        if self._job:
            self.root.after_cancel(self._job)
            self._job = None
        self.play_button.configure(text="Play")

    def _restart_clock(self):
        if self.playing:
            self.playing = (time.perf_counter(), self.now)

    def _tick(self):
        self._job = None
        if not self.playing:
            return
        if not self.player.winfo_ismapped():      # another tab was opened
            return self.pause()
        began = time.perf_counter()
        speed = float(self.speed_var.get().rstrip('x'))
        wall, start = self.playing
        end = self.duration[1] if self.stop_at is None else self.stop_at
        self.now = min(end, start + (began - wall) * speed)
        if self.zoom is not None:
            self.center = self.now
        self.redraw()
        if self.now >= end:
            return self.pause()
        spent = (time.perf_counter() - began) * 1000
        self._job = self.root.after(max(4, int(33 - spent)), self._tick)

    def _zoom_picked(self):
        self.zoom = ZOOMS[self.zoom_var.get()]
        self.center = self.now
        self.redraw()

    # ── Pointer ─────────────────────────────────────────────────────────────
    def _time_under(self, x):
        left, _t, right, _b = self.painter.plot_box(
            self.trace_canvas.winfo_width(), self.trace_canvas.winfo_height())
        t0, t1 = self.view()
        return t0 + (min(max(x, left), right) - left) / (right - left) * (t1 - t0)

    def _trace_press(self, e):
        self.trace_canvas.focus_set()
        if self.traces or self.reader:
            self.pause()
            self._drag = (e.x, self._time_under(e.x), False)

    def _trace_drag(self, e):
        if not self._drag or self.matching is not None:
            return
        x, t, moved = self._drag
        if moved or abs(e.x - x) > self.px(4):
            self._drag = (x, t, True)
            self.selection = tuple(sorted((t, self._time_under(e.x))))
            self._show_selection()

    def _trace_release(self, e):
        drag, self._drag = self._drag, None
        if not drag:
            return
        if self.matching is not None:
            self._finish_match(self._time_under(e.x))
        elif drag[2]:
            self.seek(self.selection[0], center=False)
        else:
            self.seek(drag[1], center=False)

    def _trace_wheel(self, e):
        """Zoom around the pointer."""
        if not self.traces and not self.reader:
            return 'break'
        whole = max(1.0, self.duration[1] - self.duration[0])
        t0, t1 = self.view()
        t, old = self._time_under(e.x), t1 - t0
        new = min(whole, max(1.0, old * (0.8 if e.delta > 0 else 1.25)))
        self.center = t - (t - (t0 + t1) / 2) * new / old
        self.zoom = new
        self.zoom_var.set(next((k for k, v in ZOOMS.items() if v == new), f"{new:.0f} s"))
        self.redraw()
        return 'break'

    def _overview_go(self, e):
        lo, hi = self.duration
        t = lo + min(1, max(0, e.x / max(1, self.over_canvas.winfo_width()))) * (hi - lo)
        if self.matching is not None:     # browse the trace, leave the video where it is
            self.center = t
            if self.zoom is None:
                self.zoom = 30.0
                self.zoom_var.set('30 s')
            self.redraw()
        else:
            self.pause()
            self.seek(t)

    # ── Drawing ─────────────────────────────────────────────────────────────
    def _resized(self, event):
        if event.widget is self.over_canvas:
            self._overview = None
        self.root.after_idle(self.redraw)

    def _put(self, canvas, image):
        from PIL import Image, ImageTk
        photo = ImageTk.PhotoImage(Image.fromarray(image), master=canvas)
        canvas.delete('all')
        canvas.create_image(canvas.winfo_width() // 2, canvas.winfo_height() // 2,
                            image=photo)
        self._photos[canvas] = photo          # Tk does not keep a reference

    def redraw(self):
        if not self.player.winfo_ismapped() or not hasattr(self, 'painter'):
            return
        self._draw_video()
        for canvas, draw in ((self.trace_canvas, self._draw_trace),
                             (self.over_canvas, self._draw_overview)):
            w, h = canvas.winfo_width(), canvas.winfo_height()
            if w > 60 and h > 12:
                if self.traces or self.reader:
                    self._put(canvas, draw(w, h))
                else:
                    canvas.delete('all')
        text = (f"{tv.clock_text(self.now, 2)} / {tv.clock_text(self.duration[1])}"
                if self.traces or self.reader else "")
        if self.align and text:
            text += f"    frame {self.align.frame_at(self.now)}"
        for tr in self.traces:
            v = tr.value_at(self.now)
            text += f"    {tr.label}: " + ("no data" if v is None else f"{v:.2f}")
        self.time_label.configure(text=text)

    def _draw_video(self):
        canvas = self.video_canvas
        w, h = canvas.winfo_width(), canvas.winfo_height()
        if w < 20 or h < 20:
            return
        frame, message = None, "Add a video to watch it with the trace."
        if self.reader:
            index = (self.matching if self.matching is not None
                     else self.align.frame_at(self.now))
            frame = self.reader.read(index)
            message = "The video does not cover this moment."
        if frame is None:
            canvas.delete('all')
            canvas.create_text(w // 2, h // 2, text=message if self.subject else
                               "Open a project to begin.", fill='#c8d0d8',
                               font=('Segoe UI', 11), width=int(w * .9))
            return
        scale = min(w / frame.shape[1], h / frame.shape[0])
        size = (max(1, int(frame.shape[1] * scale)), max(1, int(frame.shape[0] * scale)))
        cv2 = tv.load_cv2()
        self._put(canvas, cv2.resize(frame, size, interpolation=(
            cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)))

    def _draw_trace(self, w, h):
        img = np.empty((h, w, 3), np.uint8)
        # While matching, the playhead would suggest the old, wrong pairing.
        now = None if self.matching is not None else self.now
        return self.painter.draw(img, *self.view(), now=now, selection=self.selection)

    def _draw_overview(self, w, h):
        if self._overview is None or self._overview.shape[:2] != (h, w):
            base = np.empty((h, w, 3), np.uint8)
            self._overview = self.painter.draw(base, *self.duration, axes=False)
        img = self._overview.copy()
        lo, hi = self.duration
        col = lambda t: int(np.clip((t - lo) / max(1e-9, hi - lo) * w, 0, w - 2))
        a, b = col(self.view()[0]), col(self.view()[1])
        for part in (img[:, :a], img[:, b + 2:]):
            part[:] = (part * 0.6 + 88).astype(np.uint8)
        if self.selection:
            s, e = col(self.selection[0]), col(self.selection[1])
            img[-self.px(4):, s:max(e, s + 2)] = (60, 120, 210)
        img[:, col(self.now):col(self.now) + 2] = tv.THEMES['Light']['cursor']
        return img

    def _hint(self, text=None):
        color = GRAY
        if text is None and self.matching is not None:
            color = '#b3421e'
            text = ("The video is held on this picture. Now click the same moment on the "
                    "trace. Scroll to zoom, or use the strip below it to look elsewhere.")
        self.hint.configure(foreground=color, text=text or (
            "Click the trace to go there, drag across it to select a clip, scroll to zoom. "
            "Space plays, the arrow keys step one frame."))
        if self.traces or self.reader:
            self.redraw()

    # ── Selecting clips ─────────────────────────────────────────────────────
    def _show_selection(self):
        sel = self.selection
        self.start_var.set(tv.clock_text(sel[0], 2) if sel else '')
        self.end_var.set(tv.clock_text(sel[1], 2) if sel else '')
        for b in self.clip_buttons:
            b.configure(state='normal' if sel else 'disabled')
        self.export_button.configure(
            state='normal' if self.reader and (sel or self.clips) else 'disabled')
        self._hint(f"Selected {sel[1] - sel[0]:.2f} s. Press Export Clip to save it, or "
                   "Add Clip to collect several." if sel else None)

    def set_edge(self, which):
        """Put the start (0) or end (1) of the selection at the playhead."""
        if not (self.traces or self.reader):
            return
        a, b = self.selection or (self.now, self.now)
        a, b = (self.now, b) if which == 0 else (a, self.now)
        if b <= a:       # the other edge is on the wrong side: give it some room
            a, b = ((a, min(self.duration[1], a + 5)) if which == 0
                    else (max(self.duration[0], b - 5), b))
        if b > a:
            self.selection = (a, b)
            self._show_selection()

    def edges_typed(self):
        shown = (self.start_var.get(), self.end_var.get())
        if not all(shown) or (self.selection and shown == tuple(
                tv.clock_text(t, 2) for t in self.selection)):
            return
        try:
            a, b = (min(max(tv.parse_clock(t), self.duration[0]), self.duration[1])
                    for t in shown)
            if b <= a:
                raise ValueError
            self.selection = (a, b)
        except ValueError:
            pass
        self._show_selection()

    def clear_selection(self):
        self.selection = None
        self._show_selection()

    def play_clip(self):
        if self.selection:
            self.pause()
            self.seek(self.selection[0])
            self.stop_at = self.selection[1]
            self._play()

    def add_clip(self):
        if self.selection and self.selection not in self.clips:
            self.clips.append(self.selection)
            self._fill_clips()

    def remove_clip(self):
        for i in reversed(self.clip_list.curselection()):
            del self.clips[i]
        self._fill_clips()

    def _clip_picked(self, _event=None):
        picked = self.clip_list.curselection()
        if picked:
            self.pause()
            self.selection = self.clips[picked[0]]
            self._show_selection()
            self.seek(self.selection[0])

    def _fill_clips(self):
        self.clip_list.delete(0, 'end')
        for a, b in self.clips:
            self.clip_list.insert('end', f"{tv.clock_text(a, 1)} to {tv.clock_text(b, 1)}"
                                         f"  ({b - a:.1f} s)")
        n = len(self.clips)
        self.export_button.configure(
            text=f"Export {n} Clips..." if n > 1 else "Export Clip...",
            state='normal' if self.reader and (self.selection or n) else 'disabled')

    # ── Export ──────────────────────────────────────────────────────────────
    def open_export(self):
        clips = list(self.clips) or ([self.selection] if self.selection else [])
        if not (clips and self.reader):
            return
        self.pause()
        if not self.check_ffmpeg() and not self.check_ffmpeg(again=True):
            if messagebox.askyesno("Export Clip", "Saving clips needs the free tool ffmpeg, "
                                   "which was not found. Set it up now?", parent=self.tab):
                self.open_setup()
            return
        ExportDialog(self, clips)


class ExportDialog:
    """Choose how a clip looks, with a live preview, and save it."""

    FIELDS = [('layout', "Layout:", tv.LAYOUTS), ('motion', "Trace:", tv.MOTIONS),
              ('trace_size', "Trace size:", tv.TRACE_SIZES),
              ('theme', "Trace background:", list(tv.THEMES)),
              ('size', "Video size:", tv.SIZES), ('speed', "Playback speed:", tv.SPEEDS),
              ('file_type', "File type:", tv.FILE_TYPES)]

    def __init__(self, tab, clips):
        self.tab, self.clips, self.px = tab, clips, tab.px
        self.cancel = threading.Event()
        self.running = False
        # The preview reads frames of its own so the player keeps its place.
        self.reader = tv.VideoReader(tab.reader.path)
        self.win = win = tab._dialog("Export Clip" if len(clips) == 1
                                     else f"Export {len(clips)} Clips")
        px = self.px
        look = tv.clean_look(tab.app.params.get('video_export'))
        form = ttk.Frame(win, padding=px(12))
        form.pack(side='left', fill='y')
        self.vars = {}
        for r, (key, label, values) in enumerate(self.FIELDS):
            ttk.Label(form, text=label).grid(row=r, column=0, sticky='w', pady=px(2))
            var = self.vars[key] = tk.StringVar(value=look[key])
            box = ttk.Combobox(form, textvariable=var, values=values, state='readonly',
                               width=25)
            box.grid(row=r, column=1, sticky='ew', padx=(px(6), 0))
            box.bind('<<ComboboxSelected>>', lambda e: self.preview())
            if key == 'theme':
                self.theme_box = box
        r = len(self.FIELDS)
        ttk.Label(form, text="Seconds in view:").grid(row=r, column=0, sticky='w')
        self.vars['window'] = tk.StringVar(value=f"{look['window']:g}")
        self.window_entry = ttk.Entry(form, textvariable=self.vars['window'], width=8)
        self.window_entry.grid(row=r, column=1, sticky='w', padx=(px(6), 0), pady=px(2))
        self.window_entry.bind('<KeyRelease>', lambda e: self.preview())
        for key, label in (('show_time', "Show the time on the video"),
                           ('show_bouts', "Shade the marked bouts")):
            r += 1
            self.vars[key] = tk.BooleanVar(value=look[key])
            ttk.Checkbutton(form, text=label, variable=self.vars[key],
                            command=self.preview).grid(row=r, column=0, columnspan=2,
                                                       sticky='w')
        self.info = ttk.Label(form, text="", foreground=GRAY, wraplength=px(290),
                              justify='left')
        self.info.grid(row=r + 1, column=0, columnspan=2, sticky='w', pady=px(8))
        self.bar = ttk.Progressbar(form, maximum=1.0)
        self.bar.grid(row=r + 2, column=0, columnspan=2, sticky='ew')
        row = ttk.Frame(form)
        row.grid(row=r + 3, column=0, columnspan=2, sticky='e', pady=(px(10), 0))
        self.save_button = ttk.Button(row, text="Save...", command=self.save)
        self.save_button.pack(side='left')
        self.close_button = ttk.Button(row, text="Close", command=self.close)
        self.close_button.pack(side='left', padx=(px(6), 0))

        right = ttk.Frame(win, padding=(0, px(12), px(12), px(12)))
        right.pack(side='left', fill='both', expand=True)
        self.canvas = tk.Canvas(right, width=px(560), height=px(430), bg='#dfe4ea',
                                highlightthickness=0)
        self.canvas.pack(fill='both', expand=True)
        self.canvas.bind('<Configure>', lambda e: self.preview())
        self.at = tk.DoubleVar(value=0.5)
        ttk.Scale(right, from_=0, to=1, variable=self.at,
                  command=lambda _v: self.preview()).pack(fill='x', pady=(px(6), 0))
        ttk.Label(right, text="Preview: drag to look through the clip.",
                  foreground=GRAY).pack(anchor='w')
        win.protocol('WM_DELETE_WINDOW', self.close)
        win.grab_set()

    def look(self):
        return tv.clean_look({k: v.get() for k, v in self.vars.items()})

    def composer(self, clip):
        tab = self.tab
        return tv.Composer((self.reader.width, self.reader.height), tab.traces, tab.bouts,
                           tab.ylabel, *clip, self.look())

    def preview(self):
        look = self.look()
        self.window_entry.configure(
            state='normal' if look['motion'] == 'Scrolling window' else 'disabled')
        self.theme_box.configure(
            state='disabled' if look['layout'].startswith('Overlaid') else 'readonly')
        a, b = self.clips[0]
        comp = self.composer((a, b))
        now = a + self.at.get() * (b - a)
        picture = comp.render(self.reader.read(self.tab.align.frame_at(now)), now)
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
        scale = min(w / picture.shape[1], h / picture.shape[0], 1.0)
        if w > 20 and h > 20:
            cv2 = tv.load_cv2()
            size = (max(1, int(picture.shape[1] * scale)), max(1, int(picture.shape[0] * scale)))
            self.tab._put(self.canvas, cv2.resize(picture, size, interpolation=cv2.INTER_AREA))
        speed = float(look['speed'].rstrip('x'))
        total = sum(e - s for s, e in self.clips) / speed
        text = (f"{len(self.clips)} clip(s), {total:.1f} s in all, "
                f"{comp.size[0]} x {comp.size[1]} pixels.")
        if look['file_type'] == tv.FILE_TYPES[1] and (total > 20 or comp.size[0] > 900):
            text += (" GIF files this long or large get very big; a smaller video size "
                     "or an MP4 is better.")
        if not self.tab.traces:
            text += " No channel is ticked, so the trace will be empty."
        self.info.configure(text=text)

    def _targets(self, look):
        """Where each clip goes, or None when the user backs out."""
        ext = '.gif' if look['file_type'] == tv.FILE_TYPES[1] else '.mp4'
        safe = ''.join(c if c.isalnum() or c in '-_' else '_' for c in self.tab.subject)
        names = [f"{safe}_{a:.1f}-{b:.1f}s{ext}" for a, b in self.clips]
        if len(names) == 1:
            path = filedialog.asksaveasfilename(
                parent=self.win, title="Save clip", initialfile=names[0],
                defaultextension=ext, filetypes=[(look['file_type'], '*' + ext)])
            return [path] if path else None
        folder = filedialog.askdirectory(parent=self.win, title="Folder for the clips")
        if not folder:
            return None
        paths = []
        for name in names:
            stem, n, path = name[:-4], 2, os.path.join(folder, name)
            while os.path.exists(path) or path in paths:     # never replace a file unasked
                path = os.path.join(folder, f"{stem}_{n}{ext}")
                n += 1
            paths.append(path)
        return paths

    def save(self):
        look = self.look()
        paths = self._targets(look)
        if not paths:
            return
        self.tab.app.params['video_export'] = look
        jobs = [(path, self.composer(clip)) for path, clip in zip(paths, self.clips)]
        video, align, ffmpeg = self.reader.path, self.tab.align, self.tab.ffmpeg
        self.running = True
        self.cancel.clear()
        self.save_button.configure(state='disabled')
        self.close_button.configure(text="Cancel")
        events = queue.Queue()

        def run():
            try:
                for i, (path, comp) in enumerate(jobs):
                    tv.export_clip(ffmpeg, path, comp, video, align,
                                   lambda f, i=i: events.put((i + f) / len(jobs)),
                                   self.cancel.is_set)
                events.put('done')
            except tv.ExportCancelled:
                events.put('cancelled')
            except Exception as e:
                events.put(e)

        def poll():
            while not events.empty():
                item = events.get()
                if isinstance(item, float):
                    self.bar.configure(value=item)
                    self.info.configure(text=f"Saving... {item:.0%}")
                else:
                    return self._finished(item, paths)
            self.win.after(80, poll)

        threading.Thread(target=run, daemon=True).start()
        poll()

    def _finished(self, result, paths):
        self.running = False
        self.save_button.configure(state='normal')
        self.close_button.configure(text="Close")
        self.bar.configure(value=0)
        if result == 'done':
            self.tab.app.log_message(f"Saved {len(paths)} video clip(s) to "
                                     f"{os.path.dirname(paths[0])}")
            if messagebox.askyesno("Export Clip", f"Saved {len(paths)} clip(s) to\n"
                                   f"{os.path.dirname(paths[0])}\n\nOpen the folder?",
                                   parent=self.win):
                self._open_folder(os.path.dirname(os.path.abspath(paths[0])))
            self.preview()
        elif result == 'cancelled':
            self.info.configure(text="Cancelled. Clips already finished were kept.")
        else:
            self.info.configure(text="The clip was not saved.")
            messagebox.showerror("Export Clip", str(result), parent=self.win)

    @staticmethod
    def _open_folder(folder):
        if os.name == 'nt':
            os.startfile(folder)
        else:
            subprocess.Popen(['open' if sys.platform == 'darwin' else 'xdg-open', folder])

    def close(self):
        if self.running:
            self.cancel.set()          # _finished puts the buttons back
            return
        self.reader.close()
        self.tab._photos.pop(self.canvas, None)
        self.win.destroy()
