"""Behavior-tab metric definitions: what counts as a visit, an entry, a decision.

Time, entries and decisions all read one cleaned zone sequence, so they cannot
disagree; arm entries are counted on the open/closed category; untracked frames
neither split a visit nor dilute a percentage.
"""
import numpy as np

import fp_analysis_gui as G

ZONES = {
    'center':          dict(x_min=30, x_max=46, y_min=30, y_max=46, category='center'),
    'open_proximal':   dict(x_min=30, x_max=46, y_min=46, y_max=60, category='open_proximal'),
    'open_distal':     dict(x_min=30, x_max=46, y_min=60, y_max=76, category='open_distal'),
    'closed_arm':      dict(x_min=46, x_max=76, y_min=30, y_max=46, category='closed'),
}
FPS = 10.0


def _app(maze='EPM_Complex'):
    app = object.__new__(G.FPAnalysisGUI)
    app.log_message = lambda *a, **k: None
    app.zones = dict(ZONES)
    app.params = {'maze_type': maze, 'maze_width_cm': 76,
                  'metrics_min_entry_duration': 0.5, 'metrics_min_refractory_sec': 1.0,
                  'velocity_outlier_threshold': 5}
    return app


def _seq(*parts):
    out = []
    for zone, n in parts:
        out += [zone] * n
    return out


def _metrics(app, zones):
    zones = app._clean_zone_sequence(zones, int(0.5 * FPS))
    n = len(zones)
    return app._calculate_session_metrics(zones, np.full(n, 38.0), np.full(n, 38.0),
                                          np.ones(n), FPS, 25, n / FPS)


def test_flicker_shorter_than_the_minimum_visit_is_absorbed():
    clean = G.FPAnalysisGUI._clean_zone_sequence(
        _seq(('closed_arm', 20), ('center', 2), ('closed_arm', 20)), 5)
    assert clean == ['closed_arm'] * 42


def test_tracking_gap_inside_one_zone_does_not_split_the_visit():
    clean = G.FPAnalysisGUI._clean_zone_sequence(
        _seq(('center', 20), ('unknown', 30), ('center', 20)), 5)
    assert clean == ['center'] * 70
    # A gap the animal came out of somewhere else stays unknown.
    kept = G.FPAnalysisGUI._clean_zone_sequence(
        _seq(('center', 20), ('unknown', 30), ('closed_arm', 20)), 5)
    assert kept.count('unknown') == 30


def test_a_step_from_proximal_to_distal_is_one_arm_entry():
    app = _app()
    m = _metrics(app, _seq(('center', 20), ('open_proximal', 20), ('open_distal', 20),
                           ('open_proximal', 20), ('center', 20), ('closed_arm', 20)))
    assert m['Open_Arm_Entries'] == 1
    assert m['Closed_Arm_Entries'] == 1


def test_flicker_into_the_center_is_not_an_avoid_decision():
    app = _app()
    m = _metrics(app, _seq(('closed_arm', 30), ('center', 2), ('closed_arm', 30),
                           ('center', 20), ('closed_arm', 30),
                           ('center', 20), ('open_proximal', 30)))
    assert m['Avoid_Decisions'] == 1
    assert m['Explore_Decisions'] == 1


def test_percent_open_is_of_tracked_time():
    app = _app()
    m = _metrics(app, _seq(('center', 25), ('open_proximal', 25), ('unknown', 50)))
    assert m['Percent_Time_Open'] == 50.0
    assert m['Percent_Tracked'] == 50.0
    assert m['Analyzed_Duration_sec'] == 10.0


def _latency(app, zones, seconds=None):
    zones = app._clean_zone_sequence(zones, int(0.5 * FPS))
    if seconds is None:
        seconds = np.arange(len(zones)) / FPS
    return app._open_arm_latency_metrics(zones, seconds)


def test_open_arm_latency_is_the_first_entry_into_either_arm():
    app = _app()
    app.zones['open_other'] = dict(x_min=30, x_max=46, y_min=0, y_max=30, category='open')
    for first, second in (('open_other', 'open_proximal'), ('open_proximal', 'open_other')):
        m = _latency(app, _seq(('closed_arm', 30), ('center', 20), (first, 20),
                               ('center', 20), (second, 20)))
        assert m == {'Latency_to_Open_Arm_sec': 5.0, 'Started_in_Open_Arm': 0}


def test_open_arm_latency_ignores_visits_too_short_to_count():
    m = _latency(_app(), _seq(('center', 20), ('open_proximal', 2), ('center', 20),
                              ('open_proximal', 20)))
    assert m['Latency_to_Open_Arm_sec'] == 4.2


def test_open_arm_latency_is_blank_without_an_entry():
    m = _latency(_app(), _seq(('closed_arm', 30), ('center', 20)))
    assert np.isnan(m['Latency_to_Open_Arm_sec'])


def test_starting_on_the_open_arm_is_flagged_and_not_an_entry():
    # Stepping along the arm is not an entry either.
    m = _latency(_app(), _seq(('open_proximal', 20), ('open_distal', 20), ('center', 20),
                              ('open_proximal', 20)))
    assert m == {'Latency_to_Open_Arm_sec': 6.0, 'Started_in_Open_Arm': 1}


def test_open_arm_latency_reads_the_clock_not_the_row_count():
    zones = _seq(('center', 20), ('open_proximal', 20))
    m = _latency(_app(), zones, 100.0 + np.arange(40) / 5.0)
    assert m['Latency_to_Open_Arm_sec'] == 4.0


def test_open_arm_latency_is_only_for_the_plus_maze():
    assert _latency(_app('OFT'), _seq(('center', 20))) == {}
