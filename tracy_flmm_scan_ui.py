"""Readout of the FLMM "scan everything" run: overview map, ranked findings,
drill-down to any comparison's time course, and exports.

Mixed into ``FPAnalysisGUI``; the numerical work is in ``tracy_flmm_scan``.
"""

import itertools
import re
import sys
import textwrap
import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np

import tracy_flmm_scan as engine

# question key -> (view title, what it asks)
QUESTIONS = {
    'zero': ("Response vs baseline", "Does the signal differ from 0 around the behavior?"),
    'across_bouts': ("Across bouts", "Does the response change with repeated bouts?"),
    'between_groups': ("Between groups", "Does the response differ between groups?"),
    'interaction': ("Group × bout", "Does the change across bouts differ between groups?"),
    'zero_level': ("Response in each level",
                   "In which levels does the signal differ from 0?"),
    'bouts_level': ("Across bouts in each level",
                    "In which levels does the response change with repeated bouts?"),
    'contrast': ("Between behaviors", "Do two behaviors have different responses?"),
    'channels': ("Between channels", "Does one behavior's response differ between channels?"),
}
UP, DOWN = '#C0392B', '#2166AC'
GROUP_QUESTIONS = ('between_groups', 'interaction')
LEVEL_QUESTIONS = ('zero_level', 'bouts_level')
UNASSIGNED = "(unassigned)"
_NONE, _NA, _PAIRS = '#EEEEEE', '#FFFFFF', '#6B5B95'
_LIGHT = {UP: '#F3C6BF', DOWN: '#C3D9EC', _PAIRS: '#D9D3E6'}


def finding_text(r):
    """One comparison's result in plain words (direction taken at its peak)."""
    up = r['peak'] > 0
    q, b = r['question'], r['behavior']
    if q == 'zero':
        return f"{b}: signal {'above' if up else 'below'} baseline"
    if q == 'across_bouts':
        return f"{b}: signal {'rises' if up else 'falls'} with each bout"
    if q == 'zero_level':
        return f"{b}: signal {'above' if up else 'below'} baseline in {r['level']}"
    if q == 'bouts_level':
        return f"{b}: signal {'rises' if up else 'falls'} with each bout in {r['level']}"
    hi, lo = (r['other'], r['ref']) if up else (r['ref'], r['other'])
    if q == 'contrast':
        return f"{hi} higher than {lo}"
    if q == 'interaction':
        return f"{b}: bout-to-bout change more positive in {hi} than {lo}"
    return f"{b}: {hi} higher than {lo}"


def windows_text(r):
    """Significant stretches in seconds; the sign is shown only if it flips."""
    both = len({s for *_x, s in r['windows']}) > 1
    return ", ".join(f"{a:.1f} to {b:.1f} s" + ((" (+)" if s > 0 else " (−)") if both else "")
                     for a, b, s in r['windows'])


def when_text(r):
    """The window holding the peak, and how many others there are."""
    near = [w for w in r['windows'] if w[0] <= r['peak_t'] <= w[1]] or r['windows'][:1]
    if not near:
        return ""
    more = len(r['windows']) - 1
    return f"{near[0][0]:.1f} to {near[0][1]:.1f} s" + (f"  (+{more} more)" if more else "")


def in_view(r, view):
    """Does a record belong to a view: None (all), a question, or ('factor', name)."""
    if isinstance(view, tuple):
        return r.get('factor') == view[1]
    return view is None or r['question'] == view


def _short(t, n=26):
    return t if len(t) <= n else t[:n - 1] + "…"


class FLMMScanMixin:
    """Scan-everything FLMM analysis for the Bout Analysis tab."""

    def _flmm_host(self):
        """The module the app class was defined in.  Launched as a script that is
        ``__main__``; importing it by name would load a second copy with its own
        channel labels and exception classes."""
        return sys.modules[FLMMScanMixin.__subclasses__()[0].__module__]

    # ------------------------------------------------------------- running

    def _flmm_scan_factors(self, subjects):
        """``{factor: {subject: level}}`` for every factor with an assignment.

        Animal is the random effect, never a comparison."""
        table = self.get_subject_factors(subjects)
        names = [f for f in dict.fromkeys(k for s in subjects for k in table.get(s, {}))
                 if f != 'Animal']
        first = [f for f in (self.params.get('factor_definitions') or []) if f in names]
        names = first + [f for f in names if f not in first]
        return {f: {s: str(table[s][f]) if table.get(s, {}).get(f) else UNASSIGNED
                    for s in subjects} for f in names}

    def _flmm_scan_levels(self, factor, assigned):
        """A factor's levels in the Factors tab's order, unassigned last."""
        order = [str(v) for v in
                 (self.params.get('factor_level_order') or {}).get(factor) or []]
        have = set(assigned.values())
        out = [v for v in order if v in have]
        out += sorted(have - set(out) - {UNASSIGNED})
        return out + ([UNASSIGNED] if UNASSIGNED in have else [])

    def _flmm_scan_plan(self, setup):
        """Apply a setup's level filter: ``(subjects kept, {factor: (subject->level,
        levels present)} to compare)``."""
        every = [s for s, d in self.processed_data.items() if d.get('bouts')]
        factors = self._flmm_scan_factors(every)
        keep = [s for s in every
                if all(factors[f][s] not in gone
                       for f, gone in setup['dropped'].items() if f in factors)]
        compare = {}
        for f in setup['compare']:
            at = {s: factors[f][s] for s in keep if factors.get(f, {}).get(s, UNASSIGNED)
                  != UNASSIGNED}
            levels = self._flmm_scan_levels(f, at)
            if len(levels) > 1:
                compare[f] = (at, levels)
        return keep, compare

    def _flmm_scan_jobs(self, behaviors, channels, compare):
        """Every comparison as engine jobs.  ``compare`` is ``{factor: levels}``."""
        jobs = []

        def add(question, behavior, channel, ref=None, other=None, factor=None, level=None):
            jobs.append({'question': question, 'behavior': behavior, 'channel': channel,
                         'ref': ref, 'other': other, 'factor': factor, 'level': level})

        def control(name):
            return bool(re.search(r'ctrl|control|\bwt\b|wild|sham|veh|saline|water|naive',
                                  str(name), re.I))
        for beh in behaviors:
            for ch in channels:
                for f, levels in compare.items():
                    for lv in levels:
                        add('zero_level', beh, ch, factor=f, level=lv)
                        add('bouts_level', beh, ch, factor=f, level=lv)
                    for a, b in itertools.combinations(levels, 2):
                        if control(b) and not control(a):
                            a, b = b, a             # effects read as treated - control
                        add('between_groups', beh, ch, a, b, f)
                        add('interaction', beh, ch, a, b, f)
                add('zero', beh, ch)
                add('across_bouts', beh, ch)
            for c1, c2 in itertools.combinations(channels, 2):
                add('channels', beh, f"{c2} vs {c1}", c1, c2)
        for ch in channels:
            for a, b in itertools.combinations(behaviors, 2):
                add('contrast', f"{b} vs {a}", ch, a, b)
        return jobs

    def _flmm_scan_collect(self, job, cfg):
        """Bouts of one comparison: ``(engine inputs, subject per bout)`` or None."""
        q, ch = job['question'], job['channel']
        kw = {'max_bouts': cfg['max_bouts']}
        subjects = cfg['subjects']
        level_of = cfg['levels'].get(job.get('factor'), {})
        if q in GROUP_QUESTIONS:
            subjects = [s for s in subjects if level_of.get(s) in (job['ref'], job['other'])]
        elif q in LEVEL_QUESTIONS:
            subjects = [s for s in subjects if level_of.get(s) == job['level']]
        if cfg['use_exclusions'] and q != 'channels':
            subjects = self.get_included_subjects_for_channel(subjects, ch)
        if q == 'channels':
            got = self._collect_flmm_across_channels(
                subjects, job['behavior'], [job['ref'], job['other']],
                use_exclusions=cfg['use_exclusions'], **kw)
            if got is None:
                return None
            Z, subj, groups, L = got
            orders = np.ones(len(Z))
        else:
            if q == 'contrast':
                got = self._collect_flmm_contrast(
                    subjects, [job['ref']], [job['other']], ch, job['ref'],
                    job['other'], **kw)
            else:
                got = self._collect_flmm_traces(subjects, job['behavior'], ch,
                                                level_of, **kw)
            if got is None:
                return None
            Z, subj, groups, orders, L = got
        pre = min(self.params['preboutframes'], L - 1)
        time = (np.arange(L) - pre) / self.get_fps()
        if cfg['time_range'] is not None:
            keep = ((time >= cfg['time_range'][0] - 1e-9)
                    & (time <= cfg['time_range'][1] + 1e-9))
            if keep.sum() < 3:
                return None
            Z, time = Z[:, keep], time[keep]
        codes = self.cluster_codes(subj, log=lambda *_: None)[0]
        return (Z, codes, groups, orders, time, job['ref']), subj

    def plot_flmm_scan(self):
        """Plot ▾ → Time-Course Statistics → Scan all comparisons."""
        if not any(d.get('bouts') for d in self.processed_data.values()):
            messagebox.showerror("No bouts", "Load a project with extracted bouts first.")
            return
        setup = self._flmm_scan_setup_dialog()
        if setup:
            self._run_flmm_scan(setup)

    def _run_flmm_scan(self, setup):
        _ProgressCancelled = self._flmm_host()._ProgressCancelled
        behaviors, channels = setup['behaviors'], setup['channels']
        subjects, compare = self._flmm_scan_plan(setup)
        cfg = {'subjects': subjects, 'levels': {f: at for f, (at, _lv) in compare.items()},
               'max_bouts': self._get_max_bouts_limit(self.bout_max_bouts_var.get()),
               'use_exclusions': setup['use_exclusions'],
               'time_range': setup['time_range']}
        cfg['scope'] = self._flmm_scan_scope(setup)
        jobs = self._flmm_scan_jobs(behaviors, channels,
                                    {f: lv for f, (_at, lv) in compare.items()})
        who = f"{len(subjects)} recordings"
        holder = {}

        def worker(q):
            q.put(('status', f"Testing {len(jobs)} comparisons on "
                             f"{engine.worker_count()} threads"))

            def collect(job):
                got = self._flmm_scan_collect(job, cfg)
                return None if got is None else got[0]

            def progress(done, total):
                if q.cancel_event.is_set():
                    raise _ProgressCancelled()
                q.put(('progress', done / total))
                q.put(('detail', f"{done} of {total} done"))
            holder['records'] = engine.run_scan(jobs, collect, progress,
                                                q.cancel_event.is_set)

        def on_done():
            recs = holder['records']
            if not any(r['status'] == 'ok' for r in recs):
                why = sorted({r['reason'] for r in recs})
                messagebox.showwarning("Nothing to test", "No comparison could be tested: "
                                       + "; ".join(why) + ".")
                return
            store = self._build_flmm_scan_store(recs, cfg, behaviors, channels,
                                                {f: lv for f, (_at, lv) in compare.items()})
            self._flmm_remember(store, 'scan', who)
            self._show_pairwise_panels(store)
        self._run_with_progress("Scan all comparisons", worker, on_done_fn=on_done,
                                cancelable=True,
                                subtitle=f"{len(behaviors)} behaviors · "
                                         f"{len(channels)} channel(s)")

    def _flmm_scan_scope(self, setup):
        """What the scan covers, as readable lines: filters, exclusions, counts."""
        keep, compare = self._flmm_scan_plan(setup)
        total = sum(bool(d.get('bouts')) for d in self.processed_data.values())
        gone = [f"{f} {', '.join(lv)}" for f, lv in setup['dropped'].items() if lv]
        lines = [f"{len(keep)} of {total} recordings"
                 + (f" (left out: {'; '.join(gone)})" if gone else "")]
        for ch in setup['channels']:
            use = (self.get_included_subjects_for_channel(keep, ch)
                   if setup['use_exclusions'] else keep)
            text = f"{self._flmm_host().channel_label(ch)}: {len(use)} recordings"
            if setup['use_exclusions']:
                text += f", {len(keep) - len(use)} excluded"
            for f, (at, levels) in compare.items():
                text += f"; {f} " + ", ".join(
                    f"{lv} {sum(at.get(s) == lv for s in use)}" for lv in levels)
            lines.append(text)
        if not setup['use_exclusions']:
            lines.append("Project exclusions were NOT applied")
        limit = str(self.bout_max_bouts_var.get()).strip()
        if self._get_max_bouts_limit(limit) is not None:
            lines.append(f"Max bouts/subject: {limit}")
        return lines

    def _flmm_scan_setup_dialog(self):
        """Choose behaviors, channels, which factor levels take part and which
        factors to compare.  Returns the setup dict or None.

        Level and factor choices are kept in the project's parameters, so a
        control-virus group has to be left out only once."""
        every = [s for s, d in self.processed_data.items() if d.get('bouts')]
        behaviors = sorted({b for s in every for b in self.processed_data[s]['bouts']})
        channels = self._all_channel_names()
        factors = self._flmm_scan_factors(every)
        saved = self.params.get('flmm_scan_setup') or {}
        dlg = tk.Toplevel(self.root)
        dlg.title("Scan all comparisons")
        dlg.transient(self.root)
        dlg.grab_set()
        dlg.resizable(False, False)
        result = {'value': None}
        bold, small = ('Segoe UI', 9, 'bold'), ('Segoe UI', 8)

        def ticks(parent, names, on, per_row, label=str):
            made = {}
            for i, n in enumerate(names):
                v = made[n] = tk.BooleanVar(dlg, value=on(n))
                ttk.Checkbutton(parent, text=label(n), variable=v,
                                command=lambda: _refresh()).grid(
                    row=i // per_row, column=i % per_row, sticky='w', padx=(0, 14), pady=1)
            return made

        ttk.Label(dlg, text="Factors", font=bold).pack(anchor='w', padx=12, pady=(12, 0))
        ttk.Label(dlg, text="Untick a level to leave those animals out of everything. Tick "
                            "\"Compare\" to test each level and the differences between them.",
                  foreground='gray', font=small, wraplength=self.ui_px(520),
                  justify='left').pack(anchor='w', padx=12)
        table = ttk.Frame(dlg)
        table.pack(fill='x', padx=22, pady=(4, 0))
        include, compare, boxes = {}, {}, {}
        for row, (f, at) in enumerate(factors.items()):
            ttk.Label(table, text=f, font=bold).grid(row=row, column=0, sticky='nw',
                                                     padx=(0, 12), pady=2)
            compare[f] = tk.BooleanVar(dlg, value=f not in saved.get('no_compare', []))
            boxes[f] = ttk.Checkbutton(table, text="Compare", variable=compare[f],
                                       command=lambda: _refresh())
            boxes[f].grid(row=row, column=1, sticky='nw', padx=(0, 18), pady=1)
            cell = ttk.Frame(table)
            cell.grid(row=row, column=2, sticky='w', pady=1)
            gone = (saved.get('dropped') or {}).get(f, [])
            include[f] = ticks(
                cell, self._flmm_scan_levels(f, at), lambda lv, gone=gone: lv not in gone, 4,
                lambda lv, at=at: f"{lv} ({sum(v == lv for v in at.values())})")
        if not factors:
            ttk.Label(table, text="No factors are assigned yet. Add them on the Factors tab "
                                  "to compare groups.", foreground='gray').grid()

        for title, names, per_row in (("Behaviors", behaviors, 3), ("Channels", channels, 4)):
            ttk.Separator(dlg, orient='horizontal').pack(fill='x', padx=12, pady=8)
            ttk.Label(dlg, text=title, font=bold).pack(anchor='w', padx=12)
            body = ttk.Frame(dlg)
            body.pack(fill='x', padx=22)
            made = ticks(body, names, lambda _n: True, per_row,
                         self._flmm_host().channel_label if title == "Channels" else str)
            if title == "Behaviors":
                beh_vars = made
                row = ttk.Frame(dlg)
                row.pack(fill='x', padx=22, pady=(2, 0))

                def _all(state):
                    for v in beh_vars.values():
                        v.set(state)
                    _refresh()
                for text, state in (("All", True), ("None", False)):
                    ttk.Button(row, text=text, width=6, command=lambda st=state: _all(st)
                               ).pack(side='left', padx=(0, 4))
            else:
                chan_vars = made

        ttk.Separator(dlg, orient='horizontal').pack(fill='x', padx=12, pady=8)
        n_ex = sum(1 for s in every for ch in channels
                   if self.is_subject_channel_excluded(s, ch))
        excl = tk.BooleanVar(dlg, value=True)
        ttk.Checkbutton(dlg, text=f"Apply the project's exclusions ({n_ex} on the "
                                  f"Exclusions tab)", variable=excl,
                        command=lambda: _refresh()).pack(anchor='w', padx=12)
        fps = max(1e-9, float(self.get_fps()))
        wf = ttk.Frame(dlg)
        wf.pack(anchor='w', padx=12, pady=(4, 0))
        ttk.Label(wf, text="Time range (s from bout onset):").pack(side='left')
        t0 = tk.StringVar(dlg, value=f"{-self.params.get('preboutframes', 0) / fps:g}")
        t1 = tk.StringVar(dlg, value=f"{self.params.get('postboutframes', 0) / fps:g}")
        ttk.Entry(wf, textvariable=t0, width=6).pack(side='left', padx=(6, 2))
        ttk.Label(wf, text="to").pack(side='left')
        ttk.Entry(wf, textvariable=t1, width=6).pack(side='left', padx=(2, 0))
        ttk.Separator(dlg, orient='horizontal').pack(fill='x', padx=12, pady=8)
        summary = ttk.Label(dlg, justify='left', wraplength=self.ui_px(540))
        summary.pack(anchor='w', padx=12)
        ttk.Label(dlg, text="Runs in Python: a functional mixed model (FUI) with a random "
                            "intercept per animal.", foreground='gray', font=small).pack(
            anchor='w', padx=12, pady=(6, 0))
        btns = ttk.Frame(dlg)
        btns.pack(fill='x', padx=12, pady=10)

        def _setup():
            return {'behaviors': [b for b in behaviors if beh_vars[b].get()],
                    'channels': [ch for ch in channels if chan_vars[ch].get()],
                    'dropped': {f: [lv for lv, v in vs.items() if not v.get()]
                                for f, vs in include.items()},
                    'compare': [f for f, v in compare.items() if v.get()],
                    'use_exclusions': excl.get(), 'time_range': None}

        def _refresh():
            st = _setup()
            for f, vs in include.items():
                usable = sum(v.get() for lv, v in vs.items() if lv != UNASSIGNED) > 1
                boxes[f].configure(state='normal' if usable else 'disabled')
            _keep, comp = self._flmm_scan_plan(st)
            n = len(self._flmm_scan_jobs(st['behaviors'], st['channels'],
                                         {f: lv for f, (_a, lv) in comp.items()}))
            summary.configure(text="\n".join(
                self._flmm_scan_scope(st)
                + [f"{n} comparisons, FDR-corrected within each question and factor"]))
            run.configure(state='normal' if n and _keep else 'disabled')

        def _run():
            st = _setup()
            try:
                lo, hi = float(t0.get()), float(t1.get())
            except ValueError:
                lo, hi = 0.0, 0.0
            if hi <= lo:
                messagebox.showerror("Time range", "Enter two numbers, the start before "
                                     "the end.", parent=dlg)
                return
            st['time_range'] = (lo, hi)
            self.params['flmm_scan_setup'] = {
                'dropped': {f: lv for f, lv in st['dropped'].items() if lv},
                'no_compare': [f for f, v in compare.items() if not v.get()]}
            result['value'] = st
            dlg.destroy()
        run = ttk.Button(btns, text="Run scan", command=_run)
        run.pack(side='right', padx=(4, 0))
        ttk.Button(btns, text="Cancel", command=dlg.destroy).pack(side='right')
        _refresh()
        dlg.update_idletasks()
        self.root.wait_window(dlg)
        return result['value']

    def _build_flmm_scan_store(self, records, cfg, behaviors, channels, compare=None):
        views = {"Overview": None, **{f"By {f}": ('factor', f) for f in compare or {}}}
        for q, (title, _ask) in QUESTIONS.items():
            if q not in LEVEL_QUESTIONS and any(
                    r['question'] == q and r['status'] == 'ok' for r in records):
                views[title] = q

        def make_fig(view):
            if views[view] is None:
                return self._build_flmm_scan_overview(records, behaviors, channels)
            if isinstance(views[view], tuple):
                f = views[view][1]
                return self._build_flmm_scan_by_factor(records, behaviors, channels, f,
                                                       compare[f])
            return self._build_flmm_scan_map(records, views[view])
        return {'kind': 'scan', 'order': list(views), 'views': views, 'panels': {},
                'records': records, 'cfg': cfg, 'compare': compare, 'behavior': "all comparisons",
                'facet_channels': list(channels), 'selector_label': "View:",
                'make_fig': make_fig,
                'make_lines': lambda v: self._flmm_scan_lines(records, views[v], cfg.get('scope'),
                                                              compare)}

    # ------------------------------------------------------------- readout

    @staticmethod
    def _flmm_scan_findings(records, question=None):
        """Testable comparisons with p < 0.05, strongest evidence first."""
        hits = [r for r in records if r.get('tier') in ('effect', 'suggestive')
                and in_view(r, question)]
        # Differences between groups lead: they are what most designs ask about.
        return sorted(hits, key=lambda r: (r['tier'] != 'effect',
                                           r['question'] not in GROUP_QUESTIONS,
                                           r['q'], r['p'],
                                           -np.max(np.abs(r['beta'] / r['se']))))

    @staticmethod
    def _flmm_scan_headline(records):
        tiers = [r['tier'] for r in records if r['status'] == 'ok']
        n, s = tiers.count('effect'), tiers.count('suggestive')
        head = (f"{n} of {len(tiers)} comparisons show an effect" if n
                else f"No effects found in {len(tiers)} comparisons")
        return head + (f"; {s} more suggestive" if s else "")

    @staticmethod
    def _flmm_scan_patterns(records, factor, levels):
        """Plain statements of which levels show a response or a bout effect, and
        whether the levels were shown to differ (one level reaching significance
        and another not is no evidence of a difference on its own)."""
        at = {}
        for r in records:
            if r.get('factor') == factor and r['status'] == 'ok':
                at.setdefault((r['question'], r['behavior'], r['channel']), []).append(r)
        out = []
        for lq, gq, what in (('zero_level', 'between_groups', "response"),
                             ('bouts_level', 'interaction', "change across bouts")):
            for (q, beh, ch), recs in at.items():
                if q != lq:
                    continue
                yes = [r for r in recs if r['tier'] == 'effect']
                diffs = at.get((gq, beh, ch), [])
                best = min(diffs, key=lambda r: r['q'], default=None)
                tier = best['tier'] if best else 'none'
                if not yes and tier == 'none':
                    continue
                if yes:
                    say = ", ".join(f"{r['level']} ({'up' if r['peak'] > 0 else 'down'})"
                                    for r in yes)
                    say += " only" if len(yes) < len(recs) else " (every level)"
                else:
                    say = "no level on its own"
                verdict = {'effect': "levels DIFFER", 'suggestive': "levels may differ",
                           'none': "no difference between levels shown"}[tier]
                if best and tier != 'none':
                    verdict += f" ({best['other']} vs {best['ref']}, q={best['q']:.2g})"
                out.append((tier == 'none', what, beh, ch, say, verdict))
        return [x[1:] for x in sorted(out, key=lambda x: x[0])]

    def _flmm_scan_lines(self, records, question=None, scope=None, compare=None):
        channel_label = self._flmm_host().channel_label
        shown = [r for r in records if in_view(r, question)]
        lines = ["FLMM SCAN: WHERE ARE THE EFFECTS?", "=" * 74,
                 self._flmm_scan_headline(records), ""]
        if scope:
            lines += ["ANALYZED"] + [f"  {x}" for x in scope] + [""]
        for f, levels in (compare or {}).items():
            if question not in (None, ('factor', f)):
                continue
            found = self._flmm_scan_patterns(records, f, levels)
            lines.append(f"BY {f.upper()} ({' / '.join(levels)})")
            lines += [f"  {beh} [{channel_label(ch)}] {what}: {say}; {verdict}"
                      for what, beh, ch, say, verdict in found] or [
                      "  No level shows an effect and no levels differ."]
            lines.append("")
        for q, f in dict.fromkeys((r['question'], r.get('factor')) for r in sorted(
                shown, key=lambda r: (r.get('factor') is None, str(r.get('factor')),
                                      list(QUESTIONS).index(r['question'])))):
            fam = [r for r in shown if (r['question'], r.get('factor')) == (q, f)]
            n_ok = sum(r['status'] == 'ok' for r in fam)
            hits = self._flmm_scan_findings(fam)
            n = sum(r['tier'] == 'effect' for r in hits)
            lines += [f"{(f + ': ' if f else '') + QUESTIONS[q][0]}".upper()
                      + f": {QUESTIONS[q][1]}",
                      f"  {n} effect(s), {len(hits) - n} suggestive, {n_ok} tested"
                      + (f", {len(fam) - n_ok} not testable" if n_ok < len(fam) else "")]
            unit = ("z per bout" if q in ('across_bouts', 'interaction', 'bouts_level')
                    else "z")
            for r in hits:
                ch = r['channel'] if q == 'channels' else channel_label(r['channel'])
                lines += [f"  {'●' if r['tier'] == 'effect' else '○'} {finding_text(r)} [{ch}]",
                          f"      {windows_text(r)}; peak {r['peak']:+.2g} {unit} at "
                          f"{r['peak_t']:+.1f} s; p={r['p']:.2g}, q={r['q']:.2g}; "
                          f"{r['n_animals']} animals, {r['n_bouts']} bouts"]
            skipped = {}
            for r in fam:
                if r['status'] != 'ok':
                    skipped.setdefault(r['reason'], []).append(
                        r['behavior'] + (f" in {r['level']}" if r.get('level') else "")
                        + f" [{r['channel']}]")
            for why, names in skipped.items():
                lines.append(f"  Not testable ({why}): " + ", ".join(names[:6])
                             + (f" and {len(names) - 6} more" if len(names) > 6 else ""))
            lines.append("")
        return lines + [
            "HOW TO READ THIS", "-" * 74,
            "● effect     : q < 0.05, holds after correcting for every comparison",
            "               asked under the same question, and factor if any (BH FDR).",
            "○ suggestive : p < 0.05 on its own, but not after that correction.",
            "Each p is already corrected for testing the whole time window.",
            "No effect found does not show that there is none.",
            "An effect in one level but not another is only a difference between",
            "levels if the difference itself is an effect.", "",
            "Engine: Python (NumPy/SciPy), no R. Functional mixed model by Fast",
            "Univariate Inference (FUI), the approach of the R package fastFMM.",
            "Model: random intercept per animal, fit at every timepoint by REML.",
            "Standard errors come from the spread between animals, and the threshold",
            "allows for how few animals there are. The single Python analyses use the",
            "same method; the pairwise matrix and factor model fit all behaviors",
            "together, so their windows can differ slightly."]

    # ------------------------------------------------------------- figures

    def _build_flmm_scan_overview(self, records, behaviors, channels):
        """Behaviors x questions grid: color is direction, shade is evidence."""
        from matplotlib.figure import Figure
        from matplotlib.patches import Patch, Rectangle
        channel_label = self._flmm_host().channel_label
        cells = {}              # (question, group pair, channel) -> behavior -> records
        for r in records:
            q = r['question']
            if q in LEVEL_QUESTIONS:
                continue
            pair = ((r['factor'], r['ref'], r['other']) if q in GROUP_QUESTIONS else None)
            col = cells.setdefault((q, pair, r['channel']), {})
            for b in ((r['ref'], r['other']) if q == 'contrast' else (r['behavior'],)):
                col.setdefault(b, []).append(r)
        asked, chans = list(QUESTIONS), list(channels)
        facs = list(dict.fromkeys(k[1][0] for k in cells if k[1]))
        cols = sorted(cells, key=lambda k: (
            facs.index(k[1][0]) if k[1] else len(facs), asked.index(k[0]), str(k[1]), chans.index(k[2]) if k[2] in chans else 0))
        x, xs, spans = 0.0, [], []
        for q, pair, _ch in cols:
            if not spans or spans[-1][0] != (q, pair):
                x += 0.3 if spans else 0.0
                spans.append([(q, pair), x, x])
            xs.append(x)
            x += 1
            spans[-1][2] = x
        nr = len(behaviors)
        fig = Figure(figsize=(max(7.5, 2.6 + 0.85 * x), 2.6 + 0.36 * nr), dpi=100)
        ax = fig.add_subplot(111)
        for cx, key in zip(xs, cols):
            for row, beh in enumerate(behaviors):
                ok = [r for r in cells[key].get(beh, []) if r['status'] == 'ok']
                color, text, ink = _NONE, "", '#222222'
                if not ok:
                    color, text, ink = _NA, "n/a", '#999999'
                elif key[0] == 'contrast':
                    k = sum(r['tier'] == 'effect' for r in ok)
                    text = f"{k}/{len(ok)}"
                    if k:
                        color, ink = _PAIRS, 'white'
                    elif any(r['tier'] == 'suggestive' for r in ok):
                        color = _LIGHT[_PAIRS]
                elif ok[0]['tier'] != 'none':
                    up = ok[0]['peak'] > 0
                    base = UP if up else DOWN
                    text = f"{'▲' if up else '▼'} {abs(ok[0]['peak']):.2g}"
                    if ok[0]['tier'] == 'effect':
                        color, ink = base, 'white'
                    else:
                        color = _LIGHT[base]
                ax.add_patch(Rectangle((cx, row), 0.96, 0.92, facecolor=color,
                                       edgecolor='#CCCCCC', lw=0.6))
                ax.text(cx + 0.48, row + 0.47, text, ha='center', va='center',
                        fontsize=8, color=ink)
        for (q, pair), a, b in spans:
            parts = [QUESTIONS[q][0]]
            if pair:
                parts = [f"{_short(str(pair[0]), 16)}: "
                         + ("response" if q == 'between_groups' else "change per bout"),
                         f"{_short(str(pair[2]), 14)} vs {_short(str(pair[1]), 14)}"]
            ax.text((a + b) / 2, -0.15,
                    "\n".join(textwrap.fill(p, max(11, int(11 * (b - a)))) for p in parts),
                    ha='center', va='bottom', fontsize=8, fontweight='bold')
        ax.set_xlim(-0.05, x)
        ax.set_ylim(nr, 0)
        ax.set_xticks([v + 0.48 for v in xs])
        ax.set_xticklabels([ch.replace(" vs ", "\nvs ") if q == 'channels'
                            else channel_label(ch) for q, _p, ch in cols], fontsize=8)
        ax.set_yticks(np.arange(nr) + 0.46)
        ax.set_yticklabels([_short(b) for b in behaviors], fontsize=9)
        ax.tick_params(length=0)
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        handles = [Patch(color=UP, label="higher / rising"),
                   Patch(color=DOWN, label="lower / falling"),
                   Patch(color=_LIGHT[UP], label="pale: suggestive"),
                   Patch(color=_NONE, label="no effect found")]
        if any(c[0] == 'contrast' for c in cols):
            handles.append(Patch(color=_PAIRS, label="n of other behaviors it differs from"))
        fig.legend(handles=handles, loc='lower center', ncol=3, fontsize=8, frameon=False)
        fig.suptitle(self._flmm_scan_headline(records), fontsize=11, fontweight='bold')
        fig.tight_layout(rect=(0, 0.5 / fig.get_figheight(), 1, 1))
        return fig

    def _build_flmm_scan_by_factor(self, records, behaviors, channels, factor, levels):
        """Each level's own effect beside the difference between levels, for the
        response (top) and its change across bouts (bottom)."""
        from matplotlib.figure import Figure
        from matplotlib.patches import Patch, Rectangle
        channel_label = self._flmm_host().channel_label
        at = {(r['question'], r['behavior'], r['channel'],
               r['level'] if r['level'] is not None else (r['ref'], r['other'])): r
              for r in records if r.get('factor') == factor}
        pairs = list(dict.fromkeys(k[3] for k in at if isinstance(k[3], tuple)))
        cols = [(ch, key) for ch in channels for key in (*levels, *pairs)]
        per, nr = len(levels) + len(pairs), len(behaviors)

        def xpos(i):
            ch, k = divmod(i, per)
            return i + 0.5 * ch + (0.15 if k >= len(levels) else 0.0)
        width = xpos(len(cols) - 1) + 1
        fig = Figure(figsize=(max(7.5, 2.8 + 0.95 * width), 2.2 + 2 * (0.9 + 0.34 * nr)),
                     dpi=100)
        for ax, (lq, gq, title) in zip(fig.subplots(2, 1), (
                ('zero_level', 'between_groups', "Response (z vs baseline)"),
                ('bouts_level', 'interaction', "Change with each bout (z per bout)"))):
            for i, (ch, key) in enumerate(cols):
                diff = isinstance(key, tuple)
                for row, beh in enumerate(behaviors):
                    r = at.get((gq if diff else lq, beh, ch, key))
                    color, text, ink = _NONE, "", '#222222'
                    if r is None or r['status'] != 'ok':
                        color, text, ink = _NA, "n/a", '#999999'
                    elif r['tier'] != 'none':
                        up = r['peak'] > 0
                        base = UP if up else DOWN
                        text = f"{'▲' if up else '▼'} {abs(r['peak']):.2g}"
                        strong = r['tier'] == 'effect'
                        color, ink = (base, 'white') if strong else (_LIGHT[base], ink)
                    ax.add_patch(Rectangle((xpos(i), row), 0.96, 0.92, facecolor=color,
                                           edgecolor='#555555' if diff else '#CCCCCC',
                                           lw=1.2 if diff else 0.6))
                    ax.text(xpos(i) + 0.48, row + 0.47, text, ha='center', va='center',
                            fontsize=8, color=ink)
            for c, ch in enumerate(channels):
                ax.text((xpos(c * per) + xpos((c + 1) * per - 1) + 1) / 2, -0.15,
                        channel_label(ch), ha='center', va='bottom', fontsize=9,
                        fontweight='bold')
            ax.set_xlim(-0.05, width + 0.05)
            ax.set_ylim(nr, 0)
            ax.set_xticks([xpos(i) + 0.48 for i in range(len(cols))])
            ax.set_xticklabels([f"{_short(k[1], 11)}\n− {_short(k[0], 11)}"
                                if isinstance(k, tuple) else _short(k, 11)
                                for _c, k in cols], fontsize=8)
            for lab, (_c, k) in zip(ax.get_xticklabels(), cols):
                lab.set_fontweight('bold' if isinstance(k, tuple) else 'normal')
            ax.set_yticks(np.arange(nr) + 0.46)
            ax.set_yticklabels([_short(b) for b in behaviors], fontsize=9)
            ax.set_title(title, loc='left', fontsize=10, pad=20)
            ax.tick_params(length=0)
            ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(False)
        fig.legend(handles=[Patch(color=UP, label="higher / rising"),
                            Patch(color=DOWN, label="lower / falling"),
                            Patch(color=_LIGHT[UP], label="pale: suggestive"),
                            Patch(color=_NONE, label="no effect found"),
                            Patch(facecolor='white', edgecolor='#555555', lw=1.2,
                                  label="outlined: difference between levels")],
                   loc='lower center', ncol=5, fontsize=8, frameon=False)
        fig.suptitle(f"By {factor}: which levels show an effect, and do they differ?",
                     fontsize=11, fontweight='bold')
        fig.tight_layout(rect=(0, 0.4 / fig.get_figheight(), 1, 1))
        return fig

    def _build_flmm_scan_map(self, records, question):
        """When each comparison is significant: one time strip per comparison."""
        from matplotlib.figure import Figure
        from matplotlib.patches import Patch
        channel_label = self._flmm_host().channel_label
        grouped = question in GROUP_QUESTIONS
        fam = [r for r in records if r['question'] == question and r['status'] == 'ok']
        title = QUESTIONS[question][1]
        if question == 'contrast' and len({r['behavior'] for r in fam}) > 15:
            shown = {r['behavior'] for r in fam if r['tier'] != 'none'}
            hidden = len({r['behavior'] for r in fam} - shown)
            if shown and hidden:
                fam = [r for r in fam if r['behavior'] in shown]
                title += f"\n{hidden} pairs with no difference found are not drawn"
        facets = list(dict.fromkeys(
            ((r['ref'], r['other'], r['factor']) if grouped else None, r['channel'])
            for r in fam))
        rows = list(dict.fromkeys(r['behavior'] for r in fam))
        ncol = min(3, len(facets))
        nrow = -(-len(facets) // ncol)
        fig = Figure(figsize=(max(7.0, 2.2 + 3.4 * ncol),
                              1.5 + nrow * (0.7 + 0.27 * len(rows))), dpi=100)
        axes = fig.subplots(nrow, ncol, sharey=True, squeeze=False).ravel()
        for ax in axes[len(facets):]:
            ax.axis('off')
        for ax, (pair, ch) in zip(axes, facets):
            for r in fam:
                if r['channel'] != ch or (
                        grouped and (r['ref'], r['other'], r['factor']) != pair):
                    continue
                y, t = rows.index(r['behavior']) - 0.36, r['time']
                step = float(t[1] - t[0])
                ax.broken_barh([(t[0], t[-1] - t[0] + step)], (y, 0.72), color=_NONE)
                for a, b, s in r['windows']:
                    col = UP if s > 0 else DOWN
                    ax.broken_barh([(a, b - a + step)], (y, 0.72),
                                   color=col if r['tier'] == 'effect' else _LIGHT[col])
            ax.axvline(0, color='#333333', lw=1, ls='--')
            ax.set_title((ch if question == 'channels' else channel_label(ch))
                         + (f": {pair[1]} vs {pair[0]}" if grouped else ""), fontsize=9)
            ax.set_yticks(range(len(rows)))
            ax.set_yticklabels([_short(b, 38) for b in rows], fontsize=8)
            ax.set_ylim(len(rows) - 0.5, -0.5)
            ax.set_xlabel("Time from bout onset (s)", fontsize=8)
            ax.grid(False)
        fig.legend(handles=[Patch(color=UP, label="significant, higher"),
                            Patch(color=DOWN, label="significant, lower"),
                            Patch(color=_LIGHT[UP], label="pale: suggestive"),
                            Patch(color=_NONE, label="not significant")],
                   loc='lower center', ncol=4, fontsize=8, frameon=False)
        fig.suptitle(title, fontsize=10, fontweight='bold')
        fig.tight_layout(rect=(0, 0.4 / fig.get_figheight(), 1, 1))
        return fig

    # ------------------------------------------------------------- viewer

    def _show_flmm_scan(self, store):
        """Headline, ranked findings table and figure in the Bout Analysis pane."""
        channel_label = self._flmm_host().channel_label
        for w in self.bout_histogram_frame.winfo_children():
            w.destroy()
        records = store['records']
        top = ttk.Frame(self.bout_histogram_frame)
        top.pack(fill='x', padx=6, pady=(6, 2))
        start = store.get('last_key') if store.get('last_key') in store['order'] else "Overview"
        var = tk.StringVar(self.root, value=start)
        combo = ttk.Combobox(top, values=store['order'], textvariable=var,
                             state='readonly', width=22)
        combo.pack(side='right')
        ttk.Label(top, text=store['selector_label']).pack(side='right', padx=(12, 4))
        ttk.Label(top, text=self._flmm_scan_headline(records),
                  font=('Segoe UI', 11, 'bold')).pack(side='left')

        box = ttk.Frame(self.bout_histogram_frame)
        box.pack(fill='x', padx=6)
        spec = (('finding', "Finding", 300, True), ('channel', "Channel", 80, False),
                ('when', "When (from onset)", 170, True), ('peak', "Peak", 60, False),
                ('q', "q", 60, False), ('tier', "Evidence", 100, False))
        tree = ttk.Treeview(box, columns=[s[0] for s in spec], show='headings', height=3)
        for key, label, width, stretch in spec:
            tree.heading(key, text=label, anchor='w')
            tree.column(key, width=self.ui_px(width), stretch=stretch, anchor='w')
        bar = ttk.Scrollbar(box, orient='vertical', command=tree.yview)
        tree.configure(yscrollcommand=bar.set)
        bar.pack(side='right', fill='y')
        tree.pack(side='left', fill='x', expand=True)
        tree.tag_configure('suggestive', foreground='#777777')
        foot = ttk.Frame(self.bout_histogram_frame)
        foot.pack(fill='x', padx=6, pady=(3, 4))
        holder = ttk.Frame(self.bout_histogram_frame)
        holder.pack(fill='both', expand=True)
        rows = {}

        def _selected():
            sel = tree.selection()
            return rows.get(sel[0]) if sel else None

        def _open(*_):
            r = _selected()
            if r is not None:
                self._show_flmm_scan_detail(store, r)
        button = ttk.Button(foot, text="Show time course", command=_open, state='disabled')
        button.pack(side='left')
        ttk.Label(foot, text="Select or double-click a finding to see its traces and bands.",
                  foreground='gray', font=('Segoe UI', 8)).pack(side='left', padx=8)
        tree.bind("<Double-1>", _open)
        tree.bind("<<TreeviewSelect>>", lambda _e: button.configure(
            state='normal' if _selected() is not None else 'disabled'))

        def _draw(*_):
            view = store['last_key'] = var.get()
            tree.delete(*tree.get_children())
            rows.clear()
            hits = self._flmm_scan_findings(records, store['views'][view])
            for r in hits:
                iid = tree.insert('', 'end', tags=(r['tier'],), values=(
                    finding_text(r),
                    r['channel'] if r['question'] == 'channels'
                    else channel_label(r['channel']),
                    when_text(r),
                    # "A higher than B" already carries the sign.
                    f"{r['peak']:+.2g}" if r['ref'] is None else f"{abs(r['peak']):.2g}",
                    "<0.001" if r['q'] < 0.001 else f"{r['q']:.2g}", r['tier']))
                rows[iid] = r
            if not hits:
                tree.insert('', 'end', values=("Nothing reached p < 0.05 here.",) + ("",) * 5)
            tree.configure(height=max(2, min(8, len(hits))))
            for w in holder.winfo_children():
                w.destroy()
            self.root.update_idletasks()
            fig = store['make_fig'](view)
            self.current_bout_canvas = self._embed_plot_canvas(fig, holder)
            self.current_bout_figure = fig
            self.bout_histogram_frame.update_idletasks()
            self.bout_histogram_canvas.configure(
                scrollregion=self.bout_histogram_canvas.bbox("all"))
            self._display_bout_stats(store['make_lines'](view))
        combo.bind("<<ComboboxSelected>>", _draw)
        self.bout_histogram_canvas.after(10, _draw)

    def _flmm_scan_panel(self, store, r):
        """Refit one comparison (well under a second) as a standard FLMM panel."""
        got = self._flmm_scan_collect(r, store['cfg'])
        if got is None:
            return None
        (Z, codes, groups, orders, time, ref), subj = got
        fit, tested = engine.analyze(r['question'], Z, codes, groups, orders, ref)
        model = engine.MODEL.get(r['question'], r['question'])

        def bands(t):
            lo, hi, slo, shi, spt, ssim = self._flmm_assemble_bands(
                t['beta'], t['se'], t['c_star'], t['c_point'])
            return {'beta': t['beta'], 'se': t['se'], 'ci_lo': lo, 'ci_hi': hi,
                    'sci_lo': slo, 'sci_hi': shi, 'sig_pointwise': spt,
                    'sig_simultaneous': ssim, 'c_star': t['c_star']}
        present = [r['ref'], r['other']] if r['ref'] is not None else []
        if not present:
            groups = np.full(len(Z), None, dtype=object)
        terms = [dict(bands(engine.test_term(fit, c)), key=key, label=label,
                      contrast=np.asarray(c, float), tested=is_tested)
                 for key, label, c, is_tested in self._flmm_term_spec(
                     model, present, fit['order_center'] or 0.0)]
        return {'channel': r['channel'], 'time': time, 'reference': model,
                'behavior': r['behavior'] + (f" ({r['level']})" if r.get('level') else ""),
                'pointwise_only': False, 'Z': Z,
                'groups': groups, 'groups_present': present,
                'n_subjects': fit['n_subjects'], 'subjects': subj, 'orders': orders,
                'terms': terms, 'order_center': fit['order_center'], **bands(tested),
                'backend': self._FLMM_BACKEND}

    def _show_flmm_scan_detail(self, store, r):
        p = self._flmm_scan_panel(store, r)
        if p is None:
            messagebox.showwarning("Not available", "The bouts behind this finding are no "
                                   "longer loaded. Rerun the scan.")
            return
        one = self._build_flmm_timecourse_store({r['channel']: p}, [r['channel']])
        self._embed_plot_window(one['make_fig'](r['channel']),
                                f"{finding_text(r)} [{r['channel']}]")

    # ------------------------------------------------------------- export

    def _flmm_scan_frames(self, store):
        """Workbook sheets: README, every comparison, and their time courses."""
        import pandas as pd
        rows, curves = [], []
        for r in store['records']:
            ok = r['status'] == 'ok'
            lead = {'Question': QUESTIONS[r['question']][0], 'Comparison': r['behavior'],
                    'Channel': r['channel'], 'Reference': r['ref'],
                    'Compared_to': r['other'], 'Factor': r.get('factor'),
                    'Level': r.get('level')}

            def get(key):
                return r[key] if ok else np.nan
            rows.append({
                **lead, 'Evidence': r['tier'] if ok else 'not testable',
                'Finding': finding_text(r) if ok and r['tier'] != 'none' else '',
                'Windows': windows_text(r) if ok else '',
                'Peak': get('peak'), 'Peak_time_s': get('peak_t'), 'p': get('p'),
                'q_FDR': get('q'), 'Animals': get('n_animals'), 'Bouts': get('n_bouts'),
                'Not_testable_because': '' if ok else r['reason']})
            if ok:
                curves.append(pd.DataFrame({
                    **lead, 'Time_s': r['time'], 'beta': r['beta'], 'SE': r['se'],
                    'simCI_lo': r['beta'] - r['c_star'] * r['se'],
                    'simCI_hi': r['beta'] + r['c_star'] * r['se'],
                    'significant': np.asarray(r['sig']).astype(int)}))
        table = pd.DataFrame(rows)
        rank = table['Evidence'].map(
            {'effect': 0, 'suggestive': 1, 'none': 2, 'not testable': 3})
        table = (table.assign(_rank=rank).sort_values(['_rank', 'q_FDR'], kind='stable')
                 .drop(columns='_rank'))
        return {'README': pd.DataFrame(
                    {'FLMM scan': self._flmm_scan_lines(
                        store['records'], None, store['cfg'].get('scope'),
                        store.get('compare'))}),
                'All_comparisons': table,
                'Time_courses': pd.concat(curves, ignore_index=True)}
