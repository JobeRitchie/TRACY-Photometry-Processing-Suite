"""Video playback, alignment and clip export behind TRACY's Data > Video tab.

Everything here is free of Tk and of the main GUI so it can be tested alone;
the tab itself lives in tracy_video_tab.py.

Two optional packages are involved and neither is needed by the rest of TRACY:
OpenCV reads video frames, ffmpeg writes clips. Both are looked up when asked
for rather than imported at the top, so TRACY starts without them and picks
them up as soon as the tab's setup button has installed them.

Times are "recording time": seconds since the first row of the raw photometry
file, which is what column 0 of every processed array holds (in minutes).
"""

import importlib
import os
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np

SUBPROCESS_NO_WINDOW = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0

VIDEO_EXTENSIONS = ('.mp4', '.avi', '.mkv', '.mov', '.m4v', '.wmv', '.mpg', '.mpeg')


# ── Optional dependencies ───────────────────────────────────────────────────

def load_cv2():
    """The OpenCV module, or None when it is not installed."""
    try:
        return importlib.import_module('cv2')
    except Exception:      # a broken build raises more than ImportError
        return None


def ffmpeg_works(path):
    """Whether *path* is an ffmpeg that runs."""
    if not path:
        return False
    try:
        out = subprocess.run([path, '-version'], capture_output=True, timeout=20,
                             creationflags=SUBPROCESS_NO_WINDOW)
    except (OSError, subprocess.SubprocessError):
        return False
    return out.returncode == 0 and out.stdout.lower().startswith(b'ffmpeg')


def find_ffmpeg(saved=None):
    """Path of a working ffmpeg: the user's choice, then PATH, then the copy
    that the imageio-ffmpeg package carries. None when there is none."""
    def bundled():
        try:
            return importlib.import_module('imageio_ffmpeg').get_ffmpeg_exe()
        except Exception:
            return None
    for candidate in (lambda: saved, lambda: shutil.which('ffmpeg'), bundled):
        path = candidate()
        if ffmpeg_works(path):
            return path
    return None


def install_command(need_reader, need_ffmpeg):
    """pip command that installs what is missing, or None.

    numpy is pinned to the installed version: recent OpenCV builds ask for a
    newer numpy, and upgrading it under a running TRACY would break pandas and
    scipy. With the pin, pip picks an OpenCV that fits instead.
    """
    packages = []
    if need_reader:
        packages += ['opencv-python-headless', f'numpy=={np.__version__}']
    if need_ffmpeg:
        packages.append('imageio-ffmpeg')
    if not packages:
        return None
    python = sys.executable
    if os.path.basename(python).lower() == 'pythonw.exe':
        console = os.path.join(os.path.dirname(python), 'python.exe')
        python = console if os.path.exists(console) else python
    return [python, '-m', 'pip', 'install', '--disable-pip-version-check', *packages]


# ── Reading frames ──────────────────────────────────────────────────────────

class VideoReader:
    """Frame-by-number access to a video file, as RGB arrays."""

    # Decoding forward this many frames beats a seek, which restarts at the
    # previous keyframe.
    MAX_FORWARD = 45

    def __init__(self, path):
        self.cv2 = load_cv2()
        if self.cv2 is None:
            raise RuntimeError("The video reader (OpenCV) is not installed.")
        self.path = path
        self.cap = self.cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise OSError(f"This video could not be opened:\n{path}")
        self.width = int(self.cap.get(self.cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(self.cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(self.cap.get(self.cv2.CAP_PROP_FPS) or 0)
        self.fps = fps if np.isfinite(fps) and 0 < fps <= 1000 else 30.0
        self.count = max(0, int(self.cap.get(self.cv2.CAP_PROP_FRAME_COUNT)))
        self._pos = -1           # number of the frame held in _frame
        self._frame = None

    def read(self, index):
        """Frame *index*, or None outside the video."""
        index = int(index)
        if index < 0 or (self.count and index >= self.count):
            return None
        if index == self._pos:
            return self._frame
        ahead = index - self._pos
        if not 0 < ahead <= self.MAX_FORWARD:
            self.cap.set(self.cv2.CAP_PROP_POS_FRAMES, index)
            ahead = 1
        for _ in range(ahead - 1):
            self.cap.grab()
        ok, frame = self.cap.read()
        self._pos = index
        self._frame = (self.cv2.cvtColor(frame, self.cv2.COLOR_BGR2RGB)
                       if ok and frame is not None else None)
        return self._frame

    def close(self):
        self.cap.release()


# ── Alignment ───────────────────────────────────────────────────────────────

class Alignment:
    """Converts between video frames and recording time.

    Without a per-frame clock the two run at constant rates: frame ``f`` is
    ``f / fps - offset`` seconds into the recording, where *offset* is how long
    the video had been running when the photometry started.

    With *frame_times* (recording time of every video frame, from a behavior
    file that logged one row per frame) the frames are placed one by one, so
    dropped frames and drift need no correction, and *offset* only fine-tunes.
    """

    def __init__(self, fps, offset=0.0, frame_times=None, first_frame=0):
        self.fps = float(fps)
        self.offset = float(offset)
        self.times = None
        if frame_times is not None:
            times = np.asarray(frame_times, dtype=float)
            frames = np.arange(len(times), dtype=float) + first_frame
            ok = np.isfinite(times)
            times, frames = times[ok], frames[ok]
            if len(times) > 2 and times[-1] > times[0]:
                # Interpolating back from time needs strictly rising times.
                rising = np.r_[True, np.diff(np.maximum.accumulate(times)) > 0]
                self.times, self.frames = times[rising], frames[rising]
                span = self.times[-1] - self.times[0]
                self._rate = (self.frames[-1] - self.frames[0]) / span

    @property
    def clocked(self):
        return self.times is not None

    def time_of(self, frame):
        """Recording time at which *frame* was taken."""
        frame = float(frame)
        if not self.clocked:
            return frame / self.fps - self.offset
        if frame < self.frames[0]:
            t = self.times[0] + (frame - self.frames[0]) / self._rate
        elif frame > self.frames[-1]:
            t = self.times[-1] + (frame - self.frames[-1]) / self._rate
        else:
            t = float(np.interp(frame, self.frames, self.times))
        return t - self.offset

    def frame_at(self, t):
        """Number of the video frame on screen at recording time *t*.

        The small allowance keeps frame_at(time_of(f)) == f through rounding.
        """
        t = float(t) + self.offset
        if not self.clocked:
            f = t * self.fps
        elif t < self.times[0]:
            f = self.frames[0] + (t - self.times[0]) * self._rate
        elif t > self.times[-1]:
            f = self.frames[-1] + (t - self.times[-1]) * self._rate
        else:
            f = float(np.interp(t, self.times, self.frames))
        return int(np.floor(f + 1e-3))

    def offset_matching(self, frame, t):
        """The offset that puts *frame* at recording time *t*."""
        return self.offset + self.time_of(frame) - float(t)


def rate_from_matches(first, second):
    """``(fps, offset)`` of the constant-rate video through two (frame, time) matches."""
    (f1, t1), (f2, t2) = sorted((first, second), key=lambda m: m[1])
    if t2 <= t1 or f2 <= f1:
        raise ValueError("The two matches contradict each other: the later moment in "
                         "the video must also be later in the trace.")
    fps = (f2 - f1) / (t2 - t1)
    return fps, f1 / fps - t1


def row_times(beh, zscore):
    """Recording time (s) of every row of a subject's behavior table.

    Both arrays carry the acquisition clock in column 1, and the z-score table
    pairs it with elapsed minutes in column 0, which links one to the other.
    """
    z = np.asarray(zscore, dtype=float)
    clock, elapsed = z[:, 1], z[:, 0] * 60.0
    ok = np.isfinite(clock) & np.isfinite(elapsed)
    clock, elapsed = clock[ok], elapsed[ok]
    if len(clock) < 2 or clock[-1] <= clock[0]:
        return None
    rising = np.r_[True, np.diff(np.maximum.accumulate(clock)) > 0]
    clock, elapsed = clock[rising], elapsed[rising]
    slope = (elapsed[-1] - elapsed[0]) / (clock[-1] - clock[0])
    stamps = np.asarray(beh, dtype=float)[:, 1]
    out = np.interp(stamps, clock, elapsed)
    before, after = stamps < clock[0], stamps > clock[-1]
    out[before] = elapsed[0] + (stamps[before] - clock[0]) * slope
    out[after] = elapsed[-1] + (stamps[after] - clock[-1]) * slope
    out[~np.isfinite(stamps)] = np.nan
    return out


def clock_fits_video(times, fps, count):
    """Whether a behavior file's rows can be this video's frames.

    Either there is a row for (nearly) every frame, or the rows tick at the
    video's rate and simply stop earlier, as they do when the recording was
    trimmed.
    """
    times = np.asarray(times, dtype=float)
    if len(times) < 3 or not count:
        return False
    if abs(len(times) - count) <= 0.02 * count:
        return True
    steps = np.diff(times[np.isfinite(times)])
    steps = steps[steps > 0]
    if not len(steps) or len(times) > 1.02 * count:
        return False
    return abs(1.0 / np.median(steps) - fps) <= 0.05 * fps


# ── Finding videos by subject name ──────────────────────────────────────────

def _tokens(name):
    return [t for t in re.split(r'[^0-9a-z]+', str(name).lower()) if t]


def match_videos(subjects, paths):
    """Pair subjects with video files by name.

    A file belongs to a subject when every part of the subject's name appears
    as a whole part of the file name, so DG1 never claims DG10's video. The
    most specific subject wins a file, and a subject left with several equally
    good files is reported rather than guessed.

    Returns ``(matched, ambiguous)``: dicts of subject -> path and
    subject -> list of paths.
    """
    options = {}
    for path in paths:
        stem = _tokens(os.path.splitext(os.path.basename(path))[0])
        fits = [s for s in subjects if _tokens(s) and set(_tokens(s)) <= set(stem)]
        if not fits:
            continue
        most = max(len(_tokens(s)) for s in fits)
        for s in fits:
            if len(_tokens(s)) == most:
                options.setdefault(s, []).append((len(stem) - most, path))
    matched, ambiguous = {}, {}
    for s, found in options.items():
        fewest = min(extra for extra, _p in found)
        best = [p for extra, p in found if extra == fewest]
        if len(best) == 1:
            matched[s] = best[0]
        else:
            ambiguous[s] = sorted(best)
    return matched, ambiguous


def find_video_files(folder):
    """Every video below *folder*."""
    return sorted(os.path.join(root, f) for root, _dirs, files in os.walk(folder)
                  for f in files if f.lower().endswith(VIDEO_EXTENSIONS))


# ── Drawing the trace ───────────────────────────────────────────────────────

THEMES = {
    'Light': dict(bg=(255, 255, 255), text=(44, 62, 80), grid=(226, 232, 238),
                  cursor=(200, 40, 40)),
    'Dark': dict(bg=(24, 28, 34), text=(225, 230, 235), grid=(58, 64, 72),
                 cursor=(255, 214, 0)),
}
TRACE_COLORS = [(31, 119, 180), (214, 96, 24), (34, 139, 84), (148, 88, 180)]
# Lighter versions that hold up on a dark panel or on top of the video.
TRACE_COLORS_DARK = [(92, 200, 255), (255, 170, 80), (120, 225, 140), (215, 165, 250)]
BOUT_COLORS = [(255, 190, 60), (90, 190, 170), (235, 120, 150), (130, 150, 235),
               (170, 200, 80), (190, 140, 110)]


class Trace:
    """One plotted channel: recording times (s) and values."""

    def __init__(self, label, times, values):
        times, values = np.asarray(times, dtype=float), np.asarray(values, dtype=float)
        ok = np.isfinite(times)
        self.label, self.t, self.y = str(label), times[ok], values[ok]

    def value_at(self, t):
        """Value of the sample nearest *t*, or None where nothing was recorded."""
        if not len(self.t) or t < self.t[0] - 0.5 or t > self.t[-1] + 0.5:
            return None
        i = min(int(np.searchsorted(self.t, t)), len(self.t) - 1)
        if i and abs(self.t[i - 1] - t) <= abs(self.t[i] - t):
            i -= 1
        v = float(self.y[i])
        return v if np.isfinite(v) else None


def y_range(traces, t0=None, t1=None):
    """Y limits that show the traces between *t0* and *t1* with a little air."""
    parts = []
    for tr in traces:
        y = tr.y
        if t0 is not None:
            y = y[(tr.t >= t0) & (tr.t <= t1)]
        parts.append(y[np.isfinite(y)])
    y = np.concatenate(parts) if parts else np.array([])
    if not len(y):
        return -1.0, 1.0
    # Over a whole session a single spike should not flatten everything else.
    lo, hi = (np.percentile(y, (0.02, 99.98)) if len(y) > 5000
              else (y.min(), y.max()))
    pad = 0.08 * (hi - lo) or 0.5
    return float(lo - pad), float(hi + pad)


def tick_values(lo, hi, about):
    """Round tick positions, roughly *about* of them."""
    span = hi - lo
    if not np.isfinite(span) or span <= 0:
        return np.array([lo])
    raw = span / max(1, about)
    power = 10.0 ** np.floor(np.log10(raw))
    step = next(m * power for m in (1, 2, 5, 10) if m * power >= raw * 0.999)
    ticks = np.arange(np.ceil(lo / step - 1e-9) * step, hi + step * 1e-6, step)
    if len(ticks) < 2 <= about:          # one number does not make a scale
        return tick_values(lo, hi, about * 2)
    return np.where(np.abs(ticks) < step * 1e-6, 0.0, ticks)


def time_ticks(lo, hi, about):
    """Tick positions on round clock times, for m:ss labels."""
    span = max(1e-6, hi - lo)
    if span / max(1, about) < 1:
        return tick_values(lo, hi, about)
    steps = (1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200)
    step = next((s for s in steps if span / s <= about), steps[-1])
    return np.arange(np.ceil(lo / step - 1e-9) * step, hi + 1e-6, step)


def clock_text(t, decimals=0):
    """Seconds as m:ss (h:mm:ss past an hour)."""
    t = round(float(t), decimals)
    sign, t = ('-' if t < 0 else ''), abs(t)
    whole = int(t)
    h, m, s = whole // 3600, whole // 60 % 60, whole % 60
    tail = f"{t - whole:.{decimals}f}"[1:] if decimals else ''
    return (f"{sign}{h}:{m:02d}:{s:02d}{tail}" if h else f"{sign}{m}:{s:02d}{tail}")


def parse_clock(text):
    """Seconds from "75.5", "1:15.5" or "0:01:15.5"."""
    text = str(text).strip()
    sign = -1.0 if text.startswith('-') else 1.0
    parts = [float(p) for p in text.lstrip('+-').split(':')]
    if len(parts) > 3 or any(not np.isfinite(p) or p < 0 for p in parts):
        raise ValueError(text)
    total = 0.0
    for p in parts:
        total = total * 60 + p
    return sign * total


class TracePainter:
    """Draws traces straight onto an RGB image.

    Matplotlib takes tens of milliseconds a frame, too slow both for live
    playback and for exporting thousands of frames, and having one painter for
    the tab, the preview and the export keeps them looking alike.
    """

    _fonts = {}
    _text = {}

    def __init__(self, traces, bouts=(), ylabel='', theme='Light', font_px=13,
                 ylim=None, clock=True):
        self.cv2 = load_cv2()
        self.traces = list(traces)
        self.bouts = list(bouts)             # (name, [(start, end), ...])
        self.ylabel, self.font_px = ylabel, max(7, int(round(font_px)))
        self.theme = THEMES[theme]
        self.colors = TRACE_COLORS if theme == 'Light' else TRACE_COLORS_DARK
        self.ylim = ylim or y_range(self.traces)
        self.clock = clock                   # m:ss ticks rather than seconds

    # text -------------------------------------------------------------------
    @classmethod
    def _text_mask(cls, text, px, vertical=False):
        key = (text, px, vertical)
        mask = cls._text.get(key)
        if mask is None:
            from PIL import Image, ImageDraw, ImageFont
            font = cls._fonts.get(px)
            if font is None:
                from matplotlib import font_manager
                font = cls._fonts[px] = ImageFont.truetype(
                    font_manager.findfont('DejaVu Sans'), px)
            right = font.getbbox(text)[2]
            img = Image.new('L', (max(1, int(right) + 1), int(px * 1.3)))
            ImageDraw.Draw(img).text((0, 0), text, font=font, fill=255)
            mask = np.asarray(img, dtype=np.float32)[..., None] / 255.0
            if vertical:
                mask = np.rot90(mask)
            if len(cls._text) > 3000:        # every distinct tick label ends up here
                cls._text.clear()
            cls._text[key] = mask
        return mask

    def text(self, img, text, x, y, color=None, ax=0.0, ay=0.0, px=None,
             vertical=False):
        """Draw *text* with the point (ax, ay) of its box at (x, y)."""
        mask = self._text_mask(text, px or self.font_px, vertical)
        h, w = mask.shape[:2]
        x, y = int(round(x - ax * w)), int(round(y - ay * h))
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(img.shape[1], x + w), min(img.shape[0], y + h)
        if x1 <= x0 or y1 <= y0:
            return
        m = mask[y0 - y:y1 - y, x0 - x:x1 - x]
        part = img[y0:y1, x0:x1]
        part[:] = (part * (1 - m) + np.float32(color or self.theme['text']) * m
                   ).astype(np.uint8)

    # geometry ---------------------------------------------------------------
    def plot_box(self, w, h, axes=True):
        """Left, top, right, bottom of the plotting area in a w x h panel."""
        f = self.font_px
        if not axes:
            return 0, 2, w, max(4, h - 2)
        left = int(f * (4.9 if self.ylabel else 3.4))
        top = int(f * (2.0 if self._has_legend() else 0.8))
        return left, top, max(left + 10, w - f), max(top + 10, h - int(f * 1.9))

    def _has_legend(self):
        return len(self.traces) > 1 or bool(self.bouts)

    @staticmethod
    def _segments(tr, t0, t1, width):
        """Visible samples as (t, y), thinned to the extremes of each pixel."""
        a = max(0, int(np.searchsorted(tr.t, t0)) - 1)
        b = min(len(tr.t), int(np.searchsorted(tr.t, t1, side='right')) + 1)
        t, y = tr.t[a:b], tr.y[a:b]
        if len(t) > 4 * width > 0:
            step = int(np.ceil(len(t) / (2 * width)))
            starts = np.arange(0, len(t), step)
            lo, hi = np.fmin.reduceat(y, starts), np.fmax.reduceat(y, starts)
            t = np.repeat(t[starts], 2)
            y = np.column_stack([lo, hi]).ravel()
        return t, y

    # drawing ----------------------------------------------------------------
    def draw(self, img, t0, t1, now=None, axes=True, reveal=False, selection=None,
             origin=0.0, fill=True):
        """Paint the window *t0*..*t1* over the whole of *img*, in place.

        *now* is the playhead, *reveal* hides what lies after it, *selection*
        is a (start, end) to highlight and *origin* the time labeled zero.
        With *fill* off the image is kept as the backdrop.
        """
        cv2, th, f = self.cv2, self.theme, self.font_px
        h, w = img.shape[:2]
        if fill:
            img[:] = th['bg']
        left, top, right, bottom = self.plot_box(w, h, axes)
        pw, ph = right - left, bottom - top
        span = max(1e-9, t1 - t0)
        lo, hi = self.ylim
        plot = img[top:bottom, left:right]
        thick = max(1, int(round(f / 11)))
        stop = now if reveal and now is not None else t1

        def X(t):
            return (np.asarray(t, dtype=float) - t0) / span * pw

        def Y(y):
            return ph - (np.asarray(y, dtype=float) - lo) / max(1e-12, hi - lo) * ph

        def tint(a, b, color, alpha):
            a, b = int(np.clip(X(a), 0, pw)), int(np.clip(X(b), 0, pw))
            if b <= a:
                b = min(pw, a + thick)
            part = plot[:, a:b]
            part[:] = (part * (1 - alpha) + np.float32(color) * alpha).astype(np.uint8)

        if axes:
            for v in tick_values(lo, hi, max(4, ph / (f * 3.2))):
                y = int(round(float(Y(v))))
                if 0 <= y < ph:
                    plot[y, :] = (plot[y, :] * 0.35 + np.float32(th['grid']) * 0.65
                                  ).astype(np.uint8)
                    self.text(img, f"{v:g}", left - f * 0.4, top + y, ax=1, ay=0.5)
            pick = time_ticks if self.clock else tick_values
            for v in pick(t0 - origin, t1 - origin, max(2, pw / (f * 7))):
                label = (clock_text(v, 0 if span > 8 else 1) if self.clock
                         else f"{v:g} s")
                self.text(img, label, left + float(X(v + origin)), bottom + f * 0.4,
                          ax=0.5)
            if self.ylabel:
                self.text(img, self.ylabel, f * 0.3, (top + bottom) / 2, ay=0.5,
                          vertical=True)

        for i, (_name, spans) in enumerate(self.bouts):
            for a, b in spans:
                if b >= t0 and a <= stop:
                    tint(a, min(b, stop), BOUT_COLORS[i % len(BOUT_COLORS)], 0.38)
        if selection:
            tint(selection[0], selection[1], (90, 150, 230), 0.22)
            for edge in selection:
                if t0 <= edge <= t1:
                    x = int(np.clip(X(edge), 0, pw - 1))
                    plot[:, x:x + thick] = (60, 120, 210)

        for i, tr in enumerate(self.traces):
            t, y = self._segments(tr, t0, stop, pw)
            if reveal:
                t, y = t[t <= stop], y[t <= stop]
            color = tuple(int(c) for c in self.colors[i % len(self.colors)])
            good = np.isfinite(y)
            edges = np.flatnonzero(np.diff(np.r_[0, good.astype(int), 0]))
            for a, b in zip(edges[::2], edges[1::2]):
                if b - a < 2:
                    continue
                # 1/16 pixel coordinates keep a scrolling line from jittering.
                pts = np.column_stack([np.clip(X(t[a:b]), -1e4, 1e5),
                                       np.clip(Y(y[a:b]), -ph, 2 * ph)])
                cv2.polylines(plot, [np.round(pts * 16).astype(np.int32)], False,
                              color, thick, cv2.LINE_AA, 4)

        if now is not None and t0 <= now <= t1:
            x = int(np.clip(X(now), 0, pw - 1))
            plot[:, x:x + thick + 1] = th['cursor']

        if axes and self._has_legend():
            x, y = left, int(f * 0.35)
            items = [(tr.label, self.colors[i % len(self.colors)])
                     for i, tr in enumerate(self.traces)]
            items += [(name, BOUT_COLORS[i % len(BOUT_COLORS)])
                      for i, (name, _s) in enumerate(self.bouts)]
            for label, color in items:
                wide = self._text_mask(label, f).shape[1]
                if x + wide + f * 2 > w:
                    break
                img[y + int(f * .3):y + int(f * .9), x:x + f] = color
                self.text(img, label, x + f * 1.4, y)
                x += int(wide + f * 2.6)
        return img


# ── Composing a clip frame ──────────────────────────────────────────────────

LAYOUTS = ['Trace below video', 'Trace above video', 'Trace beside video',
           'Overlaid on video (bottom)', 'Overlaid on video (top)']
MOTIONS = ['Moving marker', 'Draws in as it plays', 'Scrolling window']
SIZES = ['Same as video', '480p', '720p', '1080p']
TRACE_SIZES = ['Small', 'Medium', 'Large']
SPEEDS = ['0.25x', '0.5x', '1x', '2x', '4x', '8x']
FILE_TYPES = ['MP4 video', 'GIF animation']

DEFAULT_LOOK = {
    'layout': LAYOUTS[0], 'motion': MOTIONS[0], 'size': '720p',
    'trace_size': 'Medium', 'theme': 'Light', 'speed': '1x',
    'file_type': FILE_TYPES[0], 'window': 10.0, 'show_time': True,
    'show_bouts': True,
}
LOOK_CHOICES = {'layout': LAYOUTS, 'motion': MOTIONS, 'size': SIZES,
                'trace_size': TRACE_SIZES, 'theme': list(THEMES), 'speed': SPEEDS,
                'file_type': FILE_TYPES}


def clean_look(saved):
    """*saved* export settings with anything missing or unknown set to default."""
    look = dict(DEFAULT_LOOK)
    for key, value in (saved or {}).items():
        if key in LOOK_CHOICES:
            if value in LOOK_CHOICES[key]:
                look[key] = value
        elif key in ('show_time', 'show_bouts'):
            look[key] = bool(value)
        elif key == 'window':
            try:
                value = float(value)
            except (TypeError, ValueError):
                continue
            if np.isfinite(value):
                look[key] = min(3600.0, max(0.5, value))
    return look


def _even(n):
    """H.264 only takes even frame sizes."""
    return max(2, int(round(n / 2.0)) * 2)


class Composer:
    """Builds the finished picture of a clip for any moment in it."""

    def __init__(self, video_size, traces, bouts, ylabel, start, end, look):
        self.cv2 = load_cv2()
        self.look, self.start, self.end = look, float(start), float(end)
        vw, vh = video_size
        target = {'480p': 480, '720p': 720, '1080p': 1080}.get(look['size'], vh)
        self.vh, self.vw = _even(target), _even(vw * target / vh)
        pick = TRACE_SIZES.index(look['trace_size'])
        self.overlay = look['layout'].startswith('Overlaid')
        self.beside = 'beside' in look['layout']
        self.on_top = 'top' in look['layout'] or 'above' in look['layout']
        if self.beside:
            self.tw, self.th = _even(self.vw * (0.6, 0.9, 1.3)[pick]), self.vh
            self.size = (self.vw + self.tw, self.vh)
        else:
            self.tw, self.th = self.vw, _even(self.vh * (0.24, 0.36, 0.5)[pick])
            self.size = (self.vw, self.vh + (0 if self.overlay else self.th))
        # A scrolling window also shows a little before and after the clip.
        seen = (self.window(self.start)[0], self.window(self.end)[1])
        self.painter = TracePainter(
            traces, bouts if look['show_bouts'] else (), ylabel,
            'Dark' if self.overlay else look['theme'],
            font_px=max(9, self.vh / 38.0),
            ylim=y_range(traces, *seen), clock=False)

    def window(self, now):
        if self.look['motion'] == 'Scrolling window':
            half = self.look['window'] / 2.0
            return now - half, now + half
        return self.start, self.end

    def render(self, frame, now):
        """The picture at recording time *now*; *frame* None leaves the video black."""
        cv2 = self.cv2
        if frame is None:
            video = np.zeros((self.vh, self.vw, 3), np.uint8)
        else:
            video = cv2.resize(frame, (self.vw, self.vh), interpolation=(
                cv2.INTER_AREA if frame.shape[0] > self.vh else cv2.INTER_LINEAR))
        if self.look['show_time']:
            px = max(10, int(self.vh / 26))
            text = f"{now - self.start:.1f} s"
            if self.look['speed'] != '1x':
                text += f"   ({self.look['speed']} speed)"
            # Opposite end from an overlaid trace, so neither covers the other.
            y = self.vh - px * 1.8 if self.overlay and self.on_top else px * 0.5
            self.painter.text(video, text, px * 0.6 + 1, y + 1, (0, 0, 0), px=px)
            self.painter.text(video, text, px * 0.6, y, (255, 255, 255), px=px)
        t0, t1 = self.window(now)
        args = dict(now=now, reveal=self.look['motion'] == 'Draws in as it plays',
                    origin=self.start)
        if self.overlay:
            top = 0 if self.on_top else self.vh - self.th
            band = video[top:top + self.th]
            band[:] = (band * 0.42).astype(np.uint8)
            self.painter.draw(band, t0, t1, fill=False, **args)
            return video
        panel = np.empty((self.th, self.tw, 3), np.uint8)
        self.painter.draw(panel, t0, t1, **args)
        if self.beside:
            return np.hstack([video, panel])
        return np.vstack([panel, video] if self.on_top else [video, panel])


# ── Writing clips ───────────────────────────────────────────────────────────

class ExportCancelled(Exception):
    pass


def output_rate(fps, file_type):
    """Frame rate of the exported file.

    A slow camera's frames are repeated so the marker still moves smoothly;
    GIF viewers cannot show more than about 15 to 20 frames a second.
    """
    if file_type == FILE_TYPES[1]:
        return min(15.0, max(10.0, fps))
    if fps < 15:
        return float(fps * np.ceil(15.0 / fps))
    return min(60.0, fps)


def _mp4_codec(ffmpeg):
    """ffmpeg arguments for the best MP4 codec this build has."""
    out = subprocess.run([ffmpeg, '-hide_banner', '-encoders'], capture_output=True,
                         timeout=30, creationflags=SUBPROCESS_NO_WINDOW)
    if b'libx264' in out.stdout:
        return ['-c:v', 'libx264', '-preset', 'medium', '-crf', '18']
    return ['-c:v', 'mpeg4', '-q:v', '3']


def export_clip(ffmpeg, out_path, composer, video_path, alignment,
                progress=None, cancelled=None):
    """Write one clip. Returns the number of frames written.

    *progress* is called with a 0..1 fraction. When *cancelled* returns true
    the partial file is removed and ExportCancelled is raised. The file only
    appears under its own name once it is complete.
    """
    look = composer.look
    speed = float(look['speed'].rstrip('x'))
    rate = output_rate(alignment.fps, look['file_type'])
    total = max(1, int(round((composer.end - composer.start) / speed * rate)))
    w, h = composer.size
    cmd = [ffmpeg, '-y', '-hide_banner', '-loglevel', 'error',
           '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}',
           '-r', f'{rate:.6f}', '-i', '-', '-an']
    gif = look['file_type'] == FILE_TYPES[1]
    if gif:
        cmd += ['-vf', 'split[a][b];[a]palettegen=stats_mode=diff[p];'
                       '[b][p]paletteuse=dither=bayer:bayer_scale=4', '-loop', '0']
    else:
        # yuv420p and a leading index: what PowerPoint, browsers and phones play.
        cmd += _mp4_codec(ffmpeg) + ['-pix_fmt', 'yuv420p', '-movflags', '+faststart']
    part = out_path + ('.part.gif' if gif else '.part.mp4')
    cmd.append(part)
    reader = VideoReader(video_path)
    proc = None
    # ffmpeg's messages go to a file: an unread pipe would fill and hang it.
    with tempfile.TemporaryFile() as log:
        try:
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=log, stderr=log,
                                    creationflags=SUBPROCESS_NO_WINDOW)
            broken = False
            for i in range(total):
                if cancelled and cancelled():
                    raise ExportCancelled()
                now = composer.start + i * speed / rate
                picture = composer.render(reader.read(alignment.frame_at(now)), now)
                try:
                    proc.stdin.write(picture.tobytes())
                except OSError:
                    broken = True        # ffmpeg quit early; its message says why
                    break
                if progress and (i % 5 == 0 or i == total - 1):
                    progress((i + 1) / total)
            try:
                proc.stdin.close()
            except OSError:
                broken = True
            if proc.wait() != 0 or broken:
                log.seek(0)
                message = log.read().decode('utf-8', 'replace').strip()
                raise RuntimeError(message[-800:] or "ffmpeg could not write the clip.")
            os.replace(part, out_path)
        finally:
            reader.close()
            if proc is not None and proc.poll() is None:
                proc.kill()
                proc.wait()
            if os.path.exists(part):
                try:
                    os.remove(part)
                except OSError:
                    pass
    return total
