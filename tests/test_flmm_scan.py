"""The FLMM scan: exact fits, honest p-values, and a readout that says where."""
import numpy as np
import pytest

import fp_analysis_gui as G
import tracy_flmm_scan as S
import tracy_flmm_scan_ui as U
from tests.test_flmm_multi_behavior_cache import CHOICE, _app

SETUP = {'behaviors': ['Sniff', 'Rear'], 'channels': ['G0', 'G1'], 'dropped': {},
         'compare': ['Group'], 'use_exclusions': True, 'time_range': None}


def _scan_app(factors=None, **setup):
    app = _app(CHOICE, L=40)
    app.exclusions = {}
    table = factors or {s: {'Group': s.rstrip('0123456789')} for s in app.processed_data}
    app.get_subject_factors = lambda ids=None: {s: dict(table.get(s, {})) for s in ids}
    app._flmm_scan_setup_dialog = lambda: {**SETUP, **setup}
    return app


@pytest.fixture(scope='module')
def scanned():
    pytest.importorskip('statsmodels')
    app = _scan_app()
    app.plot_flmm_scan()
    return app, app.shown[-1]


def _rec(store, q, b, ch='G0'):
    return next(r for r in store['records']
                if (r['question'], r['behavior'], r['channel']) == (q, b, ch))


def _reml(y, X, c, tau2, sig2):
    V = sig2 * np.eye(len(y)) + tau2 * (c[:, None] == c[None])
    Vi = np.linalg.inv(V)
    M = X.T @ Vi @ X
    r = y - X @ np.linalg.solve(M, X.T @ Vi @ y)
    return np.linalg.slogdet(V)[1] + np.linalg.slogdet(M)[1] + r @ Vi @ r


@pytest.mark.parametrize('ref', ['zero', 'across_bouts', 'between_groups', 'interaction'])
def test_fit_is_the_reml_optimum_with_ragged_bouts(ref):
    """No variance pair near the solution, nor a direct search, beats it."""
    from scipy.optimize import minimize
    rng = np.random.default_rng(3)
    c = np.repeat(np.arange(8), [2, 3, 4, 5, 6, 3, 2, 4])
    order = np.concatenate([np.arange(1, k + 1) for k in (2, 3, 4, 5, 6, 3, 2, 4)])
    g = np.where(c < 4, 'A', 'B').astype(object)
    Z = rng.normal(0, 1, (len(c), 5)) + rng.normal(0, 0.8, 8)[c][:, None]
    Z[3, 2:] = np.nan
    X, k, _ = S.design_matrix(ref, len(c), g, order)
    fit = S.fit_timecourse(Z, X, c, k)
    for t in range(5):
        m = np.isfinite(Z[:, t])
        y, Xt, ct = Z[m, t], X[m], c[m]
        mine = _reml(y, Xt, ct, fit['tau2'][t], fit['sig2'][t])
        best = min(minimize(lambda v: _reml(y, Xt, ct, np.exp(v[0]), np.exp(v[1])),
                            x0, method='Nelder-Mead',
                            options={'xatol': 1e-7, 'fatol': 1e-10, 'maxiter': 4000}).fun
                   for x0 in ([0, 0], [-4, 0]))
        assert mine <= best + 1e-5
        V = (fit['sig2'][t] * np.eye(m.sum()) + fit['tau2'][t] * (ct[:, None] == ct[None]))
        cov = np.linalg.inv(Xt.T @ np.linalg.inv(V) @ Xt)
        np.testing.assert_allclose(fit['cov_all'][t], cov, rtol=1e-6)
        np.testing.assert_allclose(fit['betas_all'][:, t],
                                   cov @ Xt.T @ np.linalg.inv(V) @ y, rtol=1e-6, atol=1e-9)


def test_false_positive_rate_with_animals_that_differ():
    """Animals vary in how two behaviors differ, but not on average."""
    rng = np.random.default_rng(0)
    c = np.repeat(np.arange(6), 20)
    cond = np.tile(np.repeat(['a', 'b'], 10), 6).astype(object)
    hits = 0
    for _ in range(200):
        Z = np.cumsum(rng.normal(0, 0.3, (120, 20)), axis=1)
        Z += (rng.normal(0, 1, 6)[c] * (cond == 'b'))[:, None]
        hits += S.analyze('contrast', Z, c, cond, np.ones(120))[1]['p'] < 0.05
    assert hits / 200 <= 0.09


def test_scan_finds_the_planted_group_effect_and_only_that(scanned):
    _app_, store = scanned
    for ch in ('G0', 'G1'):
        hit = _rec(store, 'between_groups', 'Sniff', ch)
        assert hit['tier'] == 'effect' and hit['peak'] == pytest.approx(1.5, abs=0.3)
        assert _rec(store, 'between_groups', 'Rear', ch)['tier'] == 'none'
        assert _rec(store, 'across_bouts', 'Rear', ch)['tier'] != 'effect'
    hit = _rec(store, 'between_groups', 'Sniff')
    assert (hit['ref'], hit['other']) == ('CTRL', 'KO')         # treated - control
    assert U.finding_text(hit) == "Sniff: KO higher than CTRL"
    assert "Sniff: KO higher than CTRL" in "\n".join(store['make_lines']('Between groups'))


def test_scan_covers_every_question(scanned):
    app, store = scanned
    n = {q: sum(r['question'] == q for r in store['records']) for q in U.QUESTIONS}
    assert n == {'zero': 4, 'across_bouts': 4, 'between_groups': 4, 'interaction': 4,
                 'zero_level': 8, 'bouts_level': 8, 'contrast': 2, 'channels': 2}
    assert len(app._flmm_scan_jobs(['x'], ['G0'], {'F': ['a', 'b', 'c']})) == 2 + 6 + 6


def test_fdr_is_applied_within_each_question(scanned):
    _a, store = scanned
    for q in U.QUESTIONS:
        fam = [r for r in store['records'] if r['question'] == q and r['status'] == 'ok']
        np.testing.assert_allclose([r['q'] for r in fam],
                                   G.FPAnalysisGUI._bh_fdr([r['p'] for r in fam]))


def test_drill_down_shows_the_same_numbers_as_the_scan(scanned):
    app, store = scanned
    for q in ('between_groups', 'interaction', 'across_bouts'):
        r = _rec(store, q, 'Sniff')
        p = app._flmm_scan_panel(store, r)
        np.testing.assert_allclose(p['beta'], r['beta'])
        np.testing.assert_array_equal(p['sig_simultaneous'], r['sig'])
        for term in p['terms']:
            if term['tested']:
                np.testing.assert_allclose(term['beta'], r['beta'])


def test_worker_count_does_not_change_results(scanned):
    app, store = scanned
    jobs = app._flmm_scan_jobs(['Sniff', 'Rear'], ['G0'], {'Group': ['CTRL', 'KO']})

    def collect(job):
        return app._flmm_scan_collect(job, store['cfg'])[0]
    one, many = (S.run_scan(jobs, collect, workers=w) for w in (1, 4))
    assert [r['p'] for r in one] == [r['p'] for r in many]


def test_comparisons_without_enough_animals_say_so():
    app = _scan_app()
    for s in list(app.processed_data):
        if s not in ('KO0', 'KO1', 'CTRL0', 'CTRL1'):
            del app.processed_data[s]['bouts']['Sniff']
    app.plot_flmm_scan()
    r = _rec(app.shown[-1], 'between_groups', 'Sniff')
    assert r['status'] == 'skipped' and r['reason'] == "fewer than 3 animals in a group"
    assert "Not testable (fewer than 3 animals in a group)" in "\n".join(
        app.shown[-1]['make_lines']('Overview'))


def test_windows_split_where_the_sign_flips():
    w = S.signed_windows([0, 1, 1, 1, 1, 0], np.array([0, 2, 2, -2, -2, 0.]), np.arange(6.))
    assert w == [(1.0, 2.0, 1), (3.0, 4.0, -1)]


def test_exports_and_figures(scanned, tmp_path):
    app, store = scanned
    sheets = app._flmm_scan_frames(store)
    assert len(sheets['All_comparisons']) == len(store['records'])
    assert sheets['All_comparisons']['Evidence'].iloc[0] == 'effect'
    # The fixture's two channels are identical, so that one question has no fit.
    assert set(sheets['Time_courses']['Question']) == {
        v[0] for q, v in U.QUESTIONS.items() if q != 'channels'}
    out = tmp_path / 'scan.pdf'
    assert app._write_flmm_report_pdf(str(out), store) == len(store['order'])
    assert out.stat().st_size > 10000


@pytest.mark.parametrize('reference', ['zero', 'across_bouts', 'between_groups', 'interaction'])
def test_single_analysis_agrees_with_the_scan(scanned, reference):
    """One question asked on its own gives the curve, band and windows the scan did."""
    _a, store = scanned
    app = _app({**CHOICE, 'reference': reference}, L=40)
    app.plot_timecourse_flmm()
    for b in ('Sniff', 'Rear'):
        p, r = app.shown[-1]['panels'][f'{b} · G0'], _rec(store, reference, b)
        np.testing.assert_allclose(p['beta'], r['beta'])
        np.testing.assert_allclose(p['se'], r['se'])
        assert p['c_star'] == pytest.approx(r['c_star'])
        np.testing.assert_array_equal(p['sig_simultaneous'], r['sig'])


def test_behavior_contrast_agrees_with_the_scan(scanned):
    _a, store = scanned
    app = _app({**CHOICE, 'reference': 'behavior_contrast', 'ref_behavior': 'Sniff',
                'comp_behavior': 'Rear', 'channels': ['G0']}, L=40)
    app.plot_timecourse_flmm()
    r = next(r for r in store['records'] if r['question'] == 'contrast'
             and r['channel'] == 'G0' and r['ref'] == 'Sniff')
    p = app.shown[-1]['panels']['G0']
    np.testing.assert_allclose(p['beta'], r['beta'])
    assert p['c_star'] == pytest.approx(r['c_star'])


def test_factor_false_positive_rate_with_many_levels():
    """As many behaviors as animals: the correction must not inflate or collapse."""
    rng = np.random.default_rng(5)
    app = _app(CHOICE)
    subj = np.repeat([f's{i}' for i in range(6)], 18).astype(object)
    beh = np.tile(np.repeat(list('abcdef'), 3), 6).astype(object)
    hits = []
    for _ in range(60):
        Z = np.cumsum(rng.normal(0, 0.3, (108, 20)), axis=1)
        for i in range(6):
            for b in 'abcdef':
                Z[(subj == f's{i}') & (beh == b)] += rng.normal(0, 1)
        fit = app._fit_factor_timecourse(Z, subj, beh, ref_level='a')
        rec = app._flmm_pairwise_pmatrix(fit, list('abcdef'), 'a')['records']
        hits += [v['p_raw'] < 0.05 for v in rec.values()]
    assert 0.005 < np.mean(hits) < 0.08


def test_fewer_than_three_animals_falls_back_and_says_so():
    app = _app({**CHOICE, 'reference': 'zero', 'behaviors': ['Sniff'], 'channels': ['G0']},
               L=40)
    app.selected_series = lambda *a: ['KO']
    for s in ('KO2', 'KO3', 'KO4'):
        del app.processed_data[s]
    app.plot_timecourse_flmm()
    p = app.shown[-1]['panels']['G0']
    assert 'fewer than 3 animals' in p['backend'] and np.isfinite(p['beta']).all()


# ------------------------------------------------------- factors and exclusions


def _crossed():
    """Virus x Treatment: only GRAB animals respond, and only treated GRAB
    animals' response to Sniff falls across bouts.  Mut animals carry a huge artifact."""
    app = _scan_app()
    rng = np.random.default_rng(2)
    table, store = {}, {}
    for virus in ('GRAB', 'Mut'):
        for drink in ('fentanyl', 'water'):
            for a in range(6):
                s = f'{virus}{drink}{a}'
                table[s] = {'Virus': virus, 'Drinking': drink, 'Sex': 'MF'[a % 2]}
                off = rng.normal(0, 0.2)
                slope = -0.3 if (virus, drink) == ('GRAB', 'fentanyl') else 0.0
                base = 1.0 if virus == 'GRAB' else 50.0
                sniff = [base + off + slope * (k - 3.5) + rng.normal(0, 0.1, 40)
                         for k in range(1, 7)]
                rear = [off + rng.normal(0, 0.1, 40) for _ in range(6)]
                store[s] = {'bouts': {'Sniff': {'G0': sniff}, 'Rear': {'G0': rear}}}
    app.processed_data = store
    app.get_subject_factors = lambda ids=None: {s: dict(table[s]) for s in ids}
    app._flmm_scan_setup_dialog = lambda: {
        **SETUP, 'channels': ['G0'], 'dropped': {'Virus': ['Mut']},
        'compare': ['Virus', 'Drinking', 'Sex']}
    return app


@pytest.fixture(scope='module')
def crossed():
    app = _crossed()
    app.plot_flmm_scan()
    return app, app.shown[-1]


def _level(store, q, beh, factor, level=None):
    return next(r for r in store['records'] if (r['question'], r['behavior'], r['factor'],
                                                r['level']) == (q, beh, factor, level))


def test_left_out_level_never_reaches_a_model(crossed):
    _a, store = crossed
    ok = [r for r in store['records'] if r['status'] == 'ok']
    assert max(r['n_animals'] for r in ok) == 12
    assert all(abs(r['peak']) < 5 for r in ok)              # the Mut artifact is 50
    assert not any(r['factor'] == 'Virus' for r in ok)      # one level left: no comparison
    assert "left out: Virus Mut" in "\n".join(store['make_lines']('Overview'))


def test_bout_effect_in_one_level_is_reported_as_such(crossed):
    _a, store = crossed
    assert _level(store, 'bouts_level', 'Sniff', 'Drinking', 'fentanyl')['tier'] == 'effect'
    assert _level(store, 'bouts_level', 'Sniff', 'Drinking', 'water')['tier'] != 'effect'
    diff = _level(store, 'interaction', 'Sniff', 'Drinking')
    assert diff['tier'] == 'effect' and (diff['ref'], diff['other']) == ('water', 'fentanyl')
    text = "\n".join(store['make_lines']('By Drinking'))
    assert "change across bouts: fentanyl (down) only; levels DIFFER" in text
    assert list(store['views'])[:3] == ['Overview', 'By Drinking', 'By Sex']


def test_one_level_significant_alone_is_not_called_a_difference():
    rec = lambda q, tier, **k: {'question': q, 'behavior': 'b', 'channel': 'c', 'factor': 'F',
                                'status': 'ok', 'tier': tier, 'q': .3, 'peak': 1., **k}
    recs = [rec('zero_level', 'effect', level='x'), rec('zero_level', 'none', level='y'),
            rec('between_groups', 'none', level=None, ref='x', other='y')]
    (_w, _b, _c, say, verdict), = U.FLMMScanMixin._flmm_scan_patterns(recs, 'F', ['x', 'y'])
    assert say == "x (up) only" and verdict == "no difference between levels shown"


def test_each_factor_is_its_own_fdr_family(crossed):
    _a, store = crossed
    for f in ('Drinking', 'Sex'):
        fam = [r for r in store['records'] if r['factor'] == f
               and r['question'] == 'interaction' and r['status'] == 'ok']
        np.testing.assert_allclose([r['q'] for r in fam],
                                   G.FPAnalysisGUI._bh_fdr([r['p'] for r in fam]))


def test_project_exclusions_apply_without_the_bout_tab_toggle():
    app = _crossed()
    app.use_exclusions_bout.v = False
    app.exclusions = {'GRABwater0': ['G0'], 'GRABfentanyl1': ['G0']}
    app.plot_flmm_scan()
    r = _rec(app.shown[-1], 'zero', 'Sniff')
    assert r['n_animals'] == 10
    assert "10 recordings, 2 excluded" in "\n".join(app.shown[-1]['make_lines']('Overview'))


def test_level_drill_down_uses_only_that_level(crossed):
    app, store = crossed
    r = _level(store, 'bouts_level', 'Sniff', 'Drinking', 'fentanyl')
    p = app._flmm_scan_panel(store, r)
    assert set(p['subjects']) == {f'GRABfentanyl{a}' for a in range(6)}
    np.testing.assert_allclose(p['beta'], r['beta'])
    app._build_flmm_order_figure(p)


def test_setup_dialog_filters_counts_and_remembers(tk_root):
    """Untick Mut, run: the summary counts follow and the choice is kept."""
    app = _crossed()
    app.root = tk_root
    app.ui_px = lambda v: v
    app.params.pop('flmm_scan_setup', None)
    seen = {}

    def walk(w):
        yield w
        for ch in w.winfo_children():
            yield from walk(ch)

    def drive():
        d = next(w for w in tk_root.winfo_children() if w.winfo_class() == 'Toplevel'
                 and w.title() == "Scan all comparisons")
        text = lambda: " ".join(str(w.cget('text')) for w in walk(d)
                                if w.winfo_class() in ('TLabel', 'TCheckbutton'))
        button = lambda t: next(w for w in walk(d) if w.winfo_class() in
                                ('TButton', 'TCheckbutton') and str(w.cget('text')) == t)
        seen['before'] = text()
        button('Mut (12)').invoke()
        seen['after'] = text()
        button('Run scan').invoke()
    tk_root.after(200, drive)
    setup = G.FPAnalysisGUI._flmm_scan_setup_dialog(app)
    assert '24 of 24 recordings' in seen['before']
    assert '12 of 24 recordings (left out: Virus Mut)' in seen['after']
    assert setup['dropped']['Virus'] == ['Mut'] and setup['use_exclusions'] is True
    assert app.params['flmm_scan_setup']['dropped'] == {'Virus': ['Mut']}


def test_slope_carried_by_a_few_animals_is_not_judged_on_all_of_them():
    """CAB NSF Freeze: most mice froze once and two froze 7 and 9 times, so two
    mice set the slope.  Shuffled groups were 'significant' 57% of the time."""
    counts = [1] * 9 + [2, 2, 2, 3, 4, 4, 7, 9]
    rng = np.random.default_rng(11)
    hits = []
    for _ in range(80):
        group = rng.permutation([0] * 9 + [1] * 8)
        Z, codes, g, order = [], [], [], []
        for a, n in enumerate(counts):
            level, slope = rng.normal(0, 0.3), rng.normal(0, 0.15)
            for k in range(1, n + 1):
                noise = np.convolve(rng.normal(0, 1, 48), np.ones(9) / 3, 'valid')
                Z.append(level + slope * k + noise)
                codes.append(a), g.append(int(group[a])), order.append(k)
        _f, t = S.analyze('interaction', np.array(Z), np.array(codes),
                          np.array(g, object), np.array(order, float))
        hits.append(t['p'] < 0.05)
    assert np.mean(hits) < 0.12
