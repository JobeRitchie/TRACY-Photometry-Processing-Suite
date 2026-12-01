"""Changing the pre/post window re-cuts stored bouts without reprocessing.

Re-extraction rebuilds both stores from the synced signal already in memory:
scored bouts from the boutframes file and zone-entry bouts from the stored entry
frames.  Before, only scored bouts were re-cut, so zone-entry traces stayed on
the old window, and a position-only project could not re-extract at all.
"""
import numpy as np
import pytest

import fp_analysis_gui as G

FS = 20.0
ENTRY_KEY, DISPLAY = 'open_arm_entry', 'Open Arm Entry'


def _app(pre=2.0, post=3.0):
    app = object.__new__(G.FPAnalysisGUI)
    app.params = {'preboutseconds': pre, 'postboutseconds': post,
                  'baseline_seconds': 0.0, 'baseline_correct_bouts': False}
    app.log_message = lambda *a, **k: None
    app._get_zone_entry_type_map = lambda: {'open': (ENTRY_KEY, DISPLAY)}
    rng = np.random.default_rng(0)
    beh = np.zeros((2000, 8))
    beh[:, 6:8] = rng.normal(size=(2000, 2))
    app.processed_data = {'S1': {
        'beh_synced': beh, 'photometry_fps': FS, 'num_photometry_channels': 2,
        'entry_frames': {ENTRY_KEY: [400, 900, 1500]},
    }}
    calls = []

    def fake_extract_bouts(sid, beh_synced, bf):
        pre, post, _ = app.bout_window_samples(sid)
        calls.append((sid, bf, pre, post))
        return {'Rear': {'G0': [np.zeros(pre + post)], '_prebout': pre}}
    app.extract_bouts = fake_extract_bouts
    return app, calls


def _entry_len(app):
    return len(app.processed_data['S1']['entry_bouts'][ENTRY_KEY][DISPLAY]['Ch0'][0])


def test_new_window_reaches_both_bout_stores():
    app, calls = _app(pre=2.0, post=3.0)
    assert app._reextract_subject_bouts('S1', 'bf.xlsx') == ['bouts', 'entry_bouts']
    assert _entry_len(app) == int(5.0 * FS)

    app.params.update(preboutseconds=4.0, postboutseconds=6.0)
    app._reextract_subject_bouts('S1', 'bf.xlsx')

    assert calls[-1] == ('S1', 'bf.xlsx', 80, 120)
    entry = app.processed_data['S1']['entry_bouts'][ENTRY_KEY][DISPLAY]
    assert _entry_len(app) == int(10.0 * FS)
    assert (entry['_prebout'], entry['_postbout']) == (80, 120)
    assert len(entry['Ch0']) == 3 and len(entry['Ch1']) == 3


def test_entry_trace_is_the_stored_signal_at_the_new_window():
    app, _ = _app(pre=1.5, post=2.5)
    app._reextract_subject_bouts('S1', None)
    trace = app.processed_data['S1']['entry_bouts'][ENTRY_KEY][DISPLAY]['Ch1'][1]
    beh = app.processed_data['S1']['beh_synced']
    np.testing.assert_array_equal(trace, beh[900 - 30:900 + 50, 7])


def test_position_only_subject_reextracts_without_boutframes():
    app, calls = _app()
    assert app._reextract_subject_bouts('S1', None) == ['entry_bouts']
    assert calls == []


def test_scored_bouts_without_boutframes_refuse_rather_than_mix_windows():
    app, _ = _app()
    app.processed_data['S1']['bouts'] = {'Rear': {'G0': [np.zeros(10)]}}
    before = app.processed_data['S1'].get('entry_bouts')
    with pytest.raises(FileNotFoundError):
        app._reextract_subject_bouts('S1', None)
    assert app.processed_data['S1'].get('entry_bouts') is before


def test_no_entries_and_no_boutframes_is_an_error():
    app, _ = _app()
    app.processed_data['S1']['entry_frames'] = {ENTRY_KEY: []}
    with pytest.raises(FileNotFoundError):
        app._reextract_subject_bouts('S1', None)


def test_window_change_detection():
    app, _ = _app(pre=2.0, post=3.0)
    before = {k: app.params[k] for k in ('preboutseconds', 'postboutseconds',
                                         'baseline_seconds', 'baseline_correct_bouts')}
    app.params['preboutseconds'] = 2      # int vs float, same value
    assert not app._bout_window_changed(before)
    app.params['postboutseconds'] = 5.0
    assert app._bout_window_changed(before)
