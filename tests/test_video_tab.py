"""Data > Video: alignment, video matching by name, and exported clips."""

import os
import sys

import numpy as np
import pytest

import tracy_video as tv

FPS = 20.0


# ── Alignment ────────────────────────────────────────────────────────────────

@pytest.mark.parametrize('align', [
    tv.Alignment(29.97), tv.Alignment(6.0, offset=3.7),
    tv.Alignment(20.0, frame_times=np.arange(500) / 20.0 + 1.5),
    tv.Alignment(20.0, 0.4, np.arange(500) / 19.0 + 1.5, first_frame=100),
])
def test_frame_and_time_round_trip(align):
    for f in (0, 1, 7, 100, 333, 599, 5000):
        assert align.frame_at(align.time_of(f)) == f


def test_offset_is_how_early_the_video_started():
    a = tv.Alignment(30.0, offset=2.0)
    assert a.time_of(60) == pytest.approx(0.0)
    assert a.frame_at(10.0) == 360


def test_clock_follows_a_gap_in_the_frames():
    """Frames dropped for 5 s: a constant rate would be 5 s off afterwards."""
    t = np.r_[np.arange(100) / 20.0, 10.0 + np.arange(100) / 20.0]
    a = tv.Alignment(20.0, frame_times=t)
    assert a.time_of(100) == pytest.approx(10.0)
    assert a.frame_at(12.0) == 140


@pytest.mark.parametrize('align', [
    tv.Alignment(30.0, 1.0), tv.Alignment(20.0, 0.5, np.arange(900) / 20.0)])
def test_matching_a_moment_puts_the_frame_there(align):
    offset = align.offset_matching(300, 12.5)
    times = align.times if align.clocked else None
    moved = tv.Alignment(align.fps, offset, times)
    assert moved.time_of(300) == pytest.approx(12.5)


def test_two_matches_recover_rate_and_offset():
    truth = tv.Alignment(29.4, offset=4.0)
    points = [(f, truth.time_of(f)) for f in (9000, 600)]
    fps, offset = tv.rate_from_matches(*points)
    assert (fps, offset) == (pytest.approx(29.4), pytest.approx(4.0))
    with pytest.raises(ValueError):
        tv.rate_from_matches((100, 50.0), (200, 10.0))


def test_row_times_map_the_behavior_clock_to_recording_time():
    """Rows before the first kept sample (the precut) extend the same clock."""
    clock = 5e6 + np.arange(0, 60000, 50.0)                 # ms
    z = np.column_stack([(clock - 5e6) / 60000 + 2 / 60, clock, np.zeros(len(clock))])
    beh = np.column_stack([np.arange(4), [5e6 - 2000, 5e6, 5e6 + 30000, np.nan]])
    out = tv.row_times(beh, z)
    assert out[:3] == pytest.approx([0.0, 2.0, 32.0])
    assert np.isnan(out[3])


def test_behavior_clock_is_only_used_when_it_is_the_videos():
    t = np.arange(1000) / 20.0
    assert tv.clock_fits_video(t, 30.0, 1000)         # a row per frame, mislabeled rate
    assert tv.clock_fits_video(t, 20.0, 5000)         # tracking trimmed early
    assert not tv.clock_fits_video(t, 30.0, 5000)
    assert not tv.clock_fits_video(t, 20.0, 500)


# ── Matching files to recordings ─────────────────────────────────────────────

def test_videos_match_whole_name_parts_only():
    subjects = ['DG1', 'DG10', 'DG05_Cond', 'DG05', 'M7']
    files = ['v/DG10.mp4', 'v/cam1-dg05-cond_2025.avi', 'v/M7_a.mp4', 'v/M7_b.mp4',
             'v/notes.mp4']
    matched, unsure = tv.match_videos(subjects, files)
    assert matched == {'DG10': files[0], 'DG05_Cond': files[1]}
    assert unsure == {'M7': files[2:4]}


def test_exact_name_beats_a_longer_one():
    matched, unsure = tv.match_videos(['A1'], ['x/A1_labeled.mp4', 'x/A1.mp4'])
    assert matched == {'A1': 'x/A1.mp4'} and not unsure


# ── Small helpers ────────────────────────────────────────────────────────────

def test_clock_text_and_back():
    assert tv.clock_text(59.999, 1) == '1:00.0'
    assert tv.clock_text(3675) == '1:01:15'
    for t in (0.0, 75.25, 3675.5, -4.5):
        assert tv.parse_clock(tv.clock_text(t, 2)) == pytest.approx(t)
    for bad in ('', 'abc', '1:2:3:4', '1:-5', 'nan'):
        with pytest.raises(ValueError):
            tv.parse_clock(bad)


@pytest.mark.parametrize('lo, hi', [(-4.9, 4.9), (0.01, 0.09), (-30, 2), (101, 104)])
def test_an_axis_always_gets_a_scale(lo, hi):
    ticks = tv.tick_values(lo, hi, 4)
    assert 2 <= len(ticks) <= 9 and lo <= ticks[0] and ticks[-1] <= hi


def test_saved_look_survives_junk():
    look = tv.clean_look({'layout': 'gone', 'speed': '2x', 'window': 'nan', 'extra': 1})
    assert look == {**tv.DEFAULT_LOOK, 'speed': '2x'}


def test_install_never_moves_numpy():
    cmd = tv.install_command(True, True)
    assert f'numpy=={np.__version__}' in cmd and 'imageio-ffmpeg' in cmd
    assert tv.install_command(False, False) is None


def test_value_at_reads_the_nearest_sample():
    tr = tv.Trace('a', [0, 1, 2], [5.0, 6.0, np.nan])
    assert (tr.value_at(0.4), tr.value_at(0.6), tr.value_at(2), tr.value_at(9)) == (
        5.0, 6.0, None, None)


# ── Frames and clips (need OpenCV, and ffmpeg for export) ────────────────────

def _shade(index):
    """Frame numbers are written as brightness, in steps coding cannot blur."""
    return 20 + (index % 12) * 18


@pytest.fixture(scope='module')
def video(tmp_path_factory):
    cv2 = pytest.importorskip('cv2')
    path = str(tmp_path_factory.mktemp('video') / 'S1.avi')
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'MJPG'), FPS, (160, 120))
    for i in range(200):
        out.write(np.full((120, 160, 3), _shade(i), np.uint8))
    out.release()
    return path


def _trace():
    t = np.arange(0, 10, 0.05)
    return tv.Trace('G0', t, np.sin(t))


def test_reader_returns_the_frame_asked_for(video):
    r = tv.VideoReader(video)
    assert (r.count, r.fps) == (200, FPS)
    for i in (0, 5, 6, 150, 3, 199, 60):
        assert abs(int(r.read(i)[60, 80, 0]) - _shade(i)) < 6, i
    assert r.read(-1) is None and r.read(200) is None
    r.close()


@pytest.mark.parametrize('layout', tv.LAYOUTS)
@pytest.mark.parametrize('motion', tv.MOTIONS)
def test_every_layout_renders_at_its_announced_size(video, layout, motion):
    look = tv.clean_look({'layout': layout, 'motion': motion, 'size': '480p'})
    comp = tv.Composer((161, 121), [_trace()], [('b', [(3.0, 4.0)])], 'Z', 2, 6, look)
    img = comp.render(np.full((121, 161, 3), 200, np.uint8), 3.5)
    assert img.shape == (comp.size[1], comp.size[0], 3)
    assert comp.size[0] % 2 == comp.size[1] % 2 == 0
    comp.render(None, 2.0)


def test_drawing_in_hides_the_future():
    look = tv.clean_look({'motion': 'Draws in as it plays', 'show_time': False})
    comp = tv.Composer((320, 240), [_trace()], [], 'Z', 0, 10, look)
    blue = lambda t: int((comp.render(None, t)[comp.vh:] == tv.TRACE_COLORS[0]
                          ).all(axis=2).sum())
    assert blue(0.0) < blue(5.0) < blue(10.0)


@pytest.mark.parametrize('speed, frames', [('1x', 60), ('2x', 30), ('0.5x', 120)])
def test_exported_clip_shows_the_aligned_frames(video, tmp_path, speed, frames):
    ffmpeg = tv.find_ffmpeg()
    if not ffmpeg:
        pytest.skip('no ffmpeg')
    look = tv.clean_look({'size': 'Same as video', 'speed': speed, 'show_time': False})
    comp = tv.Composer((160, 120), [_trace()], [], 'Z', 2.0, 5.0, look)
    align = tv.Alignment(FPS, offset=1.0)          # 2 s of recording is frame 60
    out = str(tmp_path / 'clip.mp4')
    seen = []
    assert tv.export_clip(ffmpeg, out, comp, video, align, seen.append) == frames
    assert seen[-1] == 1.0
    r = tv.VideoReader(out)
    assert (r.width, r.height) == comp.size and r.count == frames
    factor = float(speed[:-1])
    for i in (0, 7, frames - 1):
        want = _shade(60 + int(i * factor + 1e-6))
        assert abs(int(r.read(i)[60, 80, 0]) - want) < 8, i
    r.close()
    assert os.listdir(tmp_path) == ['clip.mp4']


def test_cancel_and_failure_leave_no_file_behind(video, tmp_path):
    ffmpeg = tv.find_ffmpeg()
    if not ffmpeg:
        pytest.skip('no ffmpeg')
    comp = tv.Composer((160, 120), [_trace()], [], 'Z', 2, 5, tv.clean_look({}))
    out = tmp_path / 'clip.mp4'
    out.write_bytes(b'earlier export')
    with pytest.raises(tv.ExportCancelled):
        tv.export_clip(ffmpeg, str(out), comp, video, tv.Alignment(FPS),
                       cancelled=lambda: True)
    assert out.read_bytes() == b'earlier export'
    assert os.listdir(tmp_path) == ['clip.mp4']
    with pytest.raises(RuntimeError):
        tv.export_clip(ffmpeg, str(tmp_path / 'no' / 'x.mp4'), comp, video,
                       tv.Alignment(FPS))


def test_engine_imports_without_the_optional_tools(monkeypatch):
    monkeypatch.setitem(sys.modules, 'cv2', None)
    assert tv.load_cv2() is None
    with pytest.raises(RuntimeError, match='not installed'):
        tv.VideoReader('x.mp4')
