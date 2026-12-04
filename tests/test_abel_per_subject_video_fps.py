"""Each ABEL position file sets its own subject's video frame rate.

One project can mix cameras (a reported cohort had 6, 15 and 30 fps videos).
Frame numbers used to be converted with the single project-wide 'Boutframes
video FPS', so with it at 30 a 6 fps track was squeezed into the first fifth of
the session and its velocity came out 5x too high. The rate now comes from the
ABEL file's timestamp column and drives the track, the boutframes and the
session bounds of that subject only.
"""
import numpy as np
import pandas as pd
import pytest

import fp_analysis_gui as G

PHOTO_FPS = 20.0


def _app():
    app = object.__new__(G.FPAnalysisGUI)
    app.log_message = lambda *a, **k: None
    app.params = {
        'boutframes_video_fps': 30,
        'boutframe_fps_scaling': 'on',
        'boutframe_start_correction': 'off',
        'boutframe_manual_shift': 0,
        'subject_video_fps': {},
    }
    app.per_subject_boutframe_shifts = {}
    app.processed_data = {}
    app.detected_photometry_fps = PHOTO_FPS
    return app


def _abel_csv(tmp_path, name, fps, seconds):
    n = int(round(fps * seconds))
    f = np.arange(n)
    t = f / fps
    # Constant-speed circle, so speed is the same at any frame rate.
    df = pd.DataFrame({'frame': f, 'timestamp': np.round(t, 6),
                       'X': 300 + 100 * np.cos(t / 5), 'Y': 200 + 100 * np.sin(t / 5)})
    path = tmp_path / f"{name}ABELposition.csv"
    df.to_csv(path, index=False)
    return str(path)


@pytest.mark.parametrize("fps", [6.0, 15.0, 30.0])
def test_file_rate_is_recovered(tmp_path, fps):
    frames, _, _, file_fps = _app()._read_abel_position_file(
        _abel_csv(tmp_path, 's', fps, 600))
    assert file_fps == pytest.approx(fps, rel=1e-6)
    assert len(frames) == int(fps * 600)


def test_boutframes_use_each_subjects_own_rate():
    app = _app()
    for s in ('s6', 's30', 'plain'):
        app.processed_data[s] = {'photometry_fps': PHOTO_FPS, 'bout_timeline': 'photometry'}
    app._set_subject_video_fps('s6', 6.0)
    app._set_subject_video_fps('s30', 30.0)
    # Frame 600 is 100 s into a 6 fps video and 20 s into a 30 fps one.
    assert app._transform_boutframe_values([600], 's6')[0] == 2000
    assert app._transform_boutframe_values([600], 's30')[0] == 400
    # No ABEL file: the project-wide setting still applies.
    assert app._transform_boutframe_values([600], 'plain')[0] == 400
    back = app._inverse_transform_boutframe_values(np.array([2000]), 's6')
    assert back[0] == 600


def test_six_fps_track_spans_the_whole_session(tmp_path):
    """The reported bug: with the project at 30 fps a 6 fps track covered 1/5."""
    app = _app()
    sid = 's6'
    frames, x, y, file_fps = app._read_abel_position_file(_abel_csv(tmp_path, sid, 6.0, 600))
    app._set_subject_video_fps(sid, file_fps)
    app.processed_data[sid] = {'photometry_fps': PHOTO_FPS, 'bout_timeline': 'photometry',
                               'n_led_states': 1}
    n = int(PHOTO_FPS * 600)
    z = np.column_stack([np.arange(n) / PHOTO_FPS / 60.0, np.arange(n) / PHOTO_FPS,
                         np.zeros(n)])
    beh, has = app.synchronize_abel_position(sid, z, frames, x, y, file_fps=file_fps)
    assert has
    covered_s = np.isfinite(beh[:, 2]).sum() / PHOTO_FPS
    assert covered_s == pytest.approx(600, abs=1)


def test_forgetting_a_rate_falls_back_to_the_project_setting():
    app = _app()
    app._set_subject_video_fps('DR14', 6.0)
    assert app._video_fps('dr14') == 6.0          # IDs match case-insensitively
    app._set_subject_video_fps('DR14', None)
    assert app._video_fps('DR14') == 30.0
    app._set_subject_video_fps('DR14', float('nan'))
    assert app._video_fps('DR14') == 30.0


def test_session_bounds_count_in_the_subjects_own_frames():
    app = _app()
    app._set_subject_video_fps('s6', 6.0)
    # 600 s of photometry is 3600 frames of a 6 fps video, 18000 of a 30 fps one.
    assert app._recording_total_frames('s6', 600.0) == 3601
    assert app._recording_total_frames('other', 600.0) == 18001
