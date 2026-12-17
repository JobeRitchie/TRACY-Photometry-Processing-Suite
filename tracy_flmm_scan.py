"""FLMM engine: mixed-model time courses and their whole-window tests.

Used by every Python FLMM analysis, one at a time or as the scan.  The model is
always the same (random intercept per animal, one variance ratio), so its REML
likelihood has a closed form in everything except that ratio.  The ratio is
searched for all timepoints at once with array arithmetic, which is far faster
than an iterative optimizer per timepoint and cannot stop short of the optimum.

No Tk and no TRACY imports: callers run this from worker threads.
"""

import os
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

# Variance ratio (between-animal / within-animal variance) search range.
_LOG_RATIO = np.linspace(np.log(1e-6), np.log(1e5), 52)
_GOLD = (np.sqrt(5.0) - 1.0) / 2.0


def design_matrix(reference, n, groups=None, orders=None, ref_level=None):
    """Fixed-effect design and the tested column, constant over timepoints.

    Returns ``(X, coef_idx, order_center)``.
    """
    cols, idx, center = [np.ones(n)], 0, None
    if reference in ('across_bouts', 'interaction'):
        orders = np.asarray(orders, float)
        center = float(np.nanmean(orders))
    if reference == 'across_bouts':
        cols.append(orders - center)
        idx = 1
    elif reference in ('between_groups', 'interaction'):
        labels = sorted({g for g in groups if g is not None})
        ref = ref_level if ref_level in labels else labels[0]
        gd = np.array([0.0 if g == ref else 1.0 for g in groups])
        cols.append(gd)
        idx = 1
        if reference == 'interaction':
            oc = orders - center
            cols += [oc, gd * oc]
            idx = 3
    return np.column_stack(cols), idx, center


class _Block:
    """Sufficient statistics of the bouts present at one set of timepoints."""

    def __init__(self, Y, X, codes):
        self.Y, self.X = Y, X
        self.n, self.p = X.shape
        self.ids, inv = np.unique(codes, return_inverse=True)
        S = len(self.ids)
        self.ni = np.bincount(inv, minlength=S).astype(float)
        self.ind = np.zeros((S, self.n))
        self.ind[inv, np.arange(self.n)] = 1.0
        self.inv = inv
        self.Sx = self.ind @ X                      # S x p
        self.Sy = self.ind @ Y                      # S x T
        self.XX, self.XY = X.T @ X, X.T @ Y
        self.YY = np.einsum('it,it->t', Y, Y)

    def crit_at(self, ratio):
        """REML criterion at one ratio shared by every timepoint (cheap grid step)."""
        c = ratio / (1.0 + self.ni * ratio)
        M = self.XX - (self.Sx * c[:, None]).T @ self.Sx
        v = self.XY - (self.Sx * c[:, None]).T @ self.Sy
        rss = self.YY - c @ (self.Sy ** 2) - np.einsum('jt,jt->t', np.linalg.solve(M, v), v)
        return ((self.n - self.p) * np.log(np.maximum(rss, 1e-300))
                + np.log1p(self.ni * ratio).sum() + np.linalg.slogdet(M)[1])

    def solve(self, ratio):
        """GLS at one variance ratio per timepoint: (beta T x p, M T x p x p, rss, crit)."""
        c = ratio[None, :] / (1.0 + self.ni[:, None] * ratio[None, :])   # S x T
        M = self.XX[None] - np.einsum('st,sj,sk->tjk', c, self.Sx, self.Sx,
                                      optimize=True)
        v = (self.XY - np.einsum('st,sj,st->jt', c, self.Sx, self.Sy,
                                 optimize=True)).T
        beta = np.linalg.solve(M, v[..., None])[..., 0]
        rss = self.YY - np.einsum('st,st,st->t', c, self.Sy, self.Sy) \
            - np.einsum('tj,tj->t', beta, v)
        rss = np.maximum(rss, 1e-300)
        crit = ((self.n - self.p) * np.log(rss)
                + np.log1p(self.ni[:, None] * ratio[None, :]).sum(axis=0)
                + np.linalg.slogdet(M)[1])
        return beta, M, rss, crit, c


def fit_timecourse(Z, X, codes, coef_idx=0):
    """Random-intercept REML fit at every timepoint (column) of ``Z``.

    Returns beta and se of the tested coefficient; betas_all (p x L) and cov_all
    (L x p x p) for all of them; tau2, sig2 and eta (marginal residuals); and
    contrib, each animal's contribution to every coefficient (p x animals x L).
    """
    Z = np.asarray(Z, float)
    n, L = Z.shape
    p = X.shape[1]
    codes = np.asarray(codes)
    animals = np.unique(codes)
    S = len(animals)
    out = {'betas_all': np.full((p, L), np.nan), 'cov_all': np.full((L, p, p), np.nan),
           'eta': np.full((n, L), np.nan), 'tau2': np.zeros(L),
           'sig2': np.full(L, np.nan), 'contrib': np.zeros((p, S, L)),
           'X': X, 'subj_codes': codes, 'coef_idx': coef_idx, 'n_subjects': S}

    finite = np.isfinite(Z)
    if finite.all():
        blocks = [(np.ones(n, bool), np.arange(L))]
    else:                       # one block per distinct set of available bouts
        pats, which = np.unique(finite.T, axis=0, return_inverse=True)
        which = np.ravel(which)
        blocks = [(pats[k], np.where(which == k)[0]) for k in range(len(pats))]

    for rows, ts in blocks:
        if rows.sum() < p + 1:
            continue
        Xb, cb = X[rows], codes[rows]
        if np.linalg.matrix_rank(Xb) < p:
            continue
        b = _Block(Z[np.ix_(rows, ts)], Xb, cb)
        T = len(ts)
        ratio = np.zeros(T)
        if len(b.ids) >= 2 and b.ni.max() > 1:
            crit0 = b.crit_at(0.0)
            grid = np.stack([b.crit_at(np.exp(g)) for g in _LOG_RATIO])
            j = np.argmin(grid, axis=0)
            lo = _LOG_RATIO[np.maximum(j - 1, 0)]
            hi = _LOG_RATIO[np.minimum(j + 1, len(_LOG_RATIO) - 1)]
            x1, x2 = hi - _GOLD * (hi - lo), lo + _GOLD * (hi - lo)
            f1, f2 = b.solve(np.exp(x1))[3], b.solve(np.exp(x2))[3]
            for _ in range(20):
                left = f1 < f2
                hi, lo = np.where(left, x2, hi), np.where(left, lo, x1)
                n1 = np.where(left, hi - _GOLD * (hi - lo), x2)
                n2 = np.where(left, x1, lo + _GOLD * (hi - lo))
                fn = b.solve(np.exp(np.where(left, n1, n2)))[3]
                f1, f2 = np.where(left, fn, f2), np.where(left, f1, fn)
                x1, x2 = n1, n2
            best = (lo + hi) / 2.0
            ratio = np.where(np.minimum(f1, f2) < crit0, np.exp(best), 0.0)
        beta, M, rss, _crit, c = b.solve(ratio)
        s2 = rss / (b.n - p)
        Minv = np.linalg.inv(M)
        resid = b.Y - Xb @ beta.T
        score = np.zeros((len(b.ids), p, T))
        for k in range(p):
            score[:, k] = b.ind @ (Xb[:, [k]] * resid)
        score -= c[:, None, :] * b.Sx[:, :, None] * (b.ind @ resid)[:, None, :]
        pos = np.searchsorted(animals, b.ids)
        contrib = np.zeros((p, S, T))
        contrib[:, pos] = np.einsum('tjk,skt->jst', Minv, score, optimize=True)
        out['contrib'][:, :, ts] = contrib
        out['betas_all'][:, ts] = beta.T
        out['cov_all'][ts] = s2[:, None, None] * Minv
        out['sig2'][ts], out['tau2'][ts] = s2, ratio * s2
        out['eta'][np.ix_(np.where(rows)[0], ts)] = resid
    out['beta'] = out['betas_all'][coef_idx]
    out['se'] = np.sqrt(out['cov_all'][:, coef_idx, coef_idx])
    return out


# ---------------------------------------------------------------- inference

N_SIM = 10000
MIN_ANIMALS = 3


def _smooth(Y, ok):
    """Savitzky-Golay along time (window 1/12 of the length), bridging
    timepoints where ``ok`` is False.  ``Y`` is one curve or a row per curve."""
    from scipy.signal import savgol_filter
    Y = np.asarray(Y, float)
    L = Y.shape[-1]
    wl = max(5, (L // 12) | 1)
    if wl >= L:
        wl = L - 1 if (L - 1) % 2 == 1 else L - 2
    if ok.sum() < 5 or wl < 5:
        return Y
    if not ok.all():
        idx = np.arange(L)
        Y = np.apply_along_axis(lambda y: np.interp(idx, idx[ok], y[ok]), -1, Y)
    return savgol_filter(Y, wl, min(3, wl - 1), axis=-1)


def _leverage(fit, c, ok):
    """How unevenly the animals determine the contrast ``c``.

    An animal with most of the bouts pulls the fit toward itself, so its residual
    is too small, and an error built from such animals rests on only a few of
    them.  Returns ``(R, weights)``: ``c``'s row for each animal with that pull
    undone (animals x p), and the weights of the independent squared normals the
    variance estimate is a sum of (they total 1; equal animals give equal ones).
    Both follow from the random-intercept model at the window's median variance
    ratio (Bell and McCaffrey's correction for clustered errors).
    """
    use = np.isfinite(fit['eta'][:, ok]).mean(axis=1) >= 0.5
    X, codes = fit['X'][use], fit['subj_codes'][use]
    ratio = float(np.median(fit['tau2'][ok] / np.maximum(fit['sig2'][ok], 1e-30)))
    animals = np.unique(fit['subj_codes'])
    p = X.shape[1]
    Q = np.zeros((len(animals), p, p))              # each animal's information
    for i, a in enumerate(animals):
        x = X[codes == a]
        sx = x.sum(axis=0)
        Q[i] = x.T @ x - ratio / (1 + len(x) * ratio) * np.outer(sx, sx)
    M = np.linalg.pinv(Q.sum(axis=0))
    R = np.stack([c @ np.linalg.pinv(np.eye(p) - M @ q, rcond=1e-8) for q in Q])
    h = R @ M
    hQ = np.einsum('ij,ijk->ik', h, Q)
    G = np.diag(np.einsum('ij,ij->i', hQ, h)) - hQ @ M @ hQ.T
    lam = np.clip(np.linalg.eigvalsh((G + G.T) / 2), 0, None)
    total = lam.sum()
    if not total > 0:
        return R, np.zeros(0)
    R = R * np.sqrt(float(c @ M @ c) / total)       # unbiased under the model
    lam = np.sort(lam / total)[::-1]
    return R, lam[lam > 1e-4]


def test_term(fit, contrast, n_sim=N_SIM, seed=0):
    """Is ``contrast`` of the coefficient curves nonzero anywhere in the window?

    The standard error comes from the spread of the animals' own contributions,
    not from the number of bouts, so animals that differ in how they respond are
    not mistaken for a shared effect.  Those contributions are smoothed exactly
    as the curve is, so the error is that of the smoothed curve, including at the
    window's edges where the smoother is noisier.

    With few animals that error is itself uncertain, separately at each moment.
    Two steps deal with it: each timepoint's variance is averaged with the
    window's mean variance, and the null of the largest |t| is simulated with
    the error re-estimated in every draw.  Animals count there by how much they
    determine the effect (``_leverage``): a slope carried by two animals with
    many bouts is judged on two animals, however many others had one bout.
    Returns beta, se, the whole-window and single-timepoint multipliers (c_star,
    c_point), p and the significant mask.
    """
    c = np.asarray(contrast, float)
    raw = c @ fit['betas_all']
    ok = np.isfinite(raw)
    beta = _smooth(raw, ok)
    lost = {'beta': beta, 'se': np.full(len(beta), np.nan), 'c_star': np.nan,
            'c_point': np.nan, 'p': np.nan, 'sig': np.zeros(len(beta), bool)}
    if not ok.any():
        return lost
    R, weights = _leverage(fit, c, ok)
    A = _smooth(np.einsum('sj,jst->st', R, fit['contrib']), ok)         # animals x time
    S = A.shape[0]
    var = (A ** 2).sum(axis=0)
    if not len(weights) or var[ok].mean() < 1e-20:
        return lost
    se = np.sqrt(0.5 * var + 0.5 * var[ok].mean())
    # The curves are smooth over 1/12 of the window, so a thinned grid suffices.
    U = A[:, ok][:, ::max(1, int(ok.sum()) // 150)]
    U = U.astype(np.float32)
    if len(weights) > 40:               # many animals: the error is nearly known
        weights = np.full(40, 1 / 40, np.float32)
    rng = np.random.default_rng(seed)
    null, point = np.empty(n_sim), []
    for a in range(0, n_sim, 2000):
        k = min(2000, n_sim - a)

        def draw():
            return rng.standard_normal((k, S), dtype=np.float32) @ U
        num, den = draw(), 0.0
        for w in weights:
            den = den + np.float32(w) * draw() ** 2
        draws = np.abs(num / np.sqrt(0.5 * den + 0.5 * den.mean(axis=1, keepdims=True)))
        null[a:a + k] = draws.max(axis=1)
        point.append(np.percentile(draws, 95))      # one timepoint on its own
    t = np.where(ok, np.abs(beta / se), 0.0)
    c_star = float(np.percentile(null, 95))
    return {'beta': beta, 'se': se, 'c_star': c_star, 'c_point': float(np.mean(point)),
            'p': float((1 + np.sum(null >= t.max())) / (n_sim + 1)), 'sig': t > c_star}


def not_testable(question, codes, groups, orders):
    """Reason this comparison cannot be tested, or None."""
    codes = np.asarray(codes)
    groups = np.asarray(groups, dtype=object)

    def animals(mask, need=1):
        ids, k = np.unique(codes[mask], return_counts=True)
        return set(ids[k >= need].tolist())
    everyone = np.ones(len(codes), bool)
    m = MIN_ANIMALS
    if question == 'zero':
        if len(animals(everyone)) < m:
            return f"fewer than {m} animals"
    elif question == 'across_bouts':
        if len(animals(everyone, 2)) < m:
            return f"fewer than {m} animals with 2 or more bouts"
    else:
        levels = sorted({g for g in groups if g is not None}, key=str)
        if len(levels) != 2:
            return "one side has no bouts"
        need = 2 if question == 'interaction' else 1
        a, b = (animals(groups == g, need) for g in levels)
        if question in ('between_groups', 'interaction'):
            if min(len(a), len(b)) < m:
                return (f"fewer than {m} animals in a group"
                        + (" with 2 or more bouts" if need == 2 else ""))
        elif len(a & b) < m:
            return f"fewer than {m} animals have both"
    return None


# Questions that reuse another question's model.  The *_level ones are that
# model fit within one level of a factor.
MODEL = {'contrast': 'between_groups', 'channels': 'between_groups',
         'zero_level': 'zero', 'bouts_level': 'across_bouts'}


def analyze(question, Z, codes, groups, orders, ref_level=None):
    """Fit and test one comparison. Returns ``(fit, test)``."""
    model = MODEL.get(question, question)
    X, k, center = design_matrix(model, len(Z), groups, orders, ref_level)
    fit = fit_timecourse(Z, X, codes, k)
    fit['order_center'] = center
    c = np.zeros(X.shape[1])
    c[k] = 1.0
    return fit, test_term(fit, c)


def signed_windows(sig, beta, time):
    """Significant stretches as ``(start, end, +1 | -1)``, split where the sign flips."""
    state = np.where(np.asarray(sig, bool), np.sign(beta), 0).astype(int)
    edges = np.flatnonzero(np.diff(state)) + 1
    out = []
    for a, b in zip(np.r_[0, edges], np.r_[edges, len(state)]):
        if state[a]:
            out.append((float(time[a]), float(time[b - 1]), int(state[a])))
    return out


def bh_fdr(p):
    """Benjamini-Hochberg adjusted p-values."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    q = p[order] * len(p) / np.arange(1, len(p) + 1)
    out = np.empty(len(p))
    out[order] = np.clip(np.minimum.accumulate(q[::-1])[::-1], 0, 1)
    return out


def worker_count():
    """Half the logical cores, at most 8, so the rest of the machine stays usable."""
    return max(1, min(8, (os.cpu_count() or 2) // 2))


def run_scan(jobs, collect, progress=None, canceled=None, workers=None):
    """Test every job in parallel and correct within each question
    (separately for each factor, so comparing sexes does not dilute treatment).

    ``jobs`` are dicts with at least ``question``.  ``collect(job)`` returns
    ``(Z, codes, groups, orders, time, ref_level)`` or None when there are no
    bouts; it runs on worker threads.  Returns the jobs, in order, as records
    with ``status`` 'ok', 'skipped' (with ``reason``).  Threads suffice because
    the array work releases the interpreter lock.
    """
    def one(job):
        rec = dict(job)
        if canceled is not None and canceled():
            return rec
        got = collect(job)
        if got is None:
            return dict(rec, status='skipped', reason="no usable bouts")
        Z, codes, groups, orders, time, ref = got
        kind = {'zero_level': 'zero', 'bouts_level': 'across_bouts'}.get(
            job['question'], job['question'])
        why = not_testable(kind, codes, groups, orders)
        if why:
            return dict(rec, status='skipped', reason=why)
        fit, t = analyze(job['question'], Z, codes, groups, orders, ref)
        if not np.isfinite(t['p']):
            return dict(rec, status='skipped', reason="the model could not be fit")
        beta, time = t['beta'], np.asarray(time, float)
        strength = np.abs(beta) if t['sig'].any() else np.abs(beta / t['se'])
        k = int(np.nanargmax(np.where(t['sig'], strength, -1.0) if t['sig'].any()
                             else strength))
        return dict(rec, status='ok', p=t['p'], beta=beta, se=t['se'], sig=t['sig'],
                    c_star=t['c_star'], time=time, peak=float(beta[k]),
                    peak_t=float(time[k]), windows=signed_windows(t['sig'], beta, time),
                    n_animals=fit['n_subjects'], n_bouts=int(len(Z)))

    out = [None] * len(jobs)
    with ThreadPoolExecutor(workers or worker_count()) as pool:
        futures = {pool.submit(one, j): i for i, j in enumerate(jobs)}
        try:
            for done, f in enumerate(as_completed(futures), 1):
                out[futures[f]] = f.result()
                if progress is not None:
                    progress(done, len(jobs))
        except BaseException:
            for f in futures:
                f.cancel()
            raise
    for q in {(j['question'], j.get('factor')) for j in jobs}:
        fam = [r for r in out if (r['question'], r.get('factor')) == q
               and r.get('status') == 'ok']
        if fam:
            for r, adj in zip(fam, bh_fdr([r['p'] for r in fam])):
                r['q'] = float(adj)
                r['tier'] = ('effect' if adj < 0.05 else
                             'suggestive' if r['p'] < 0.05 else 'none')
    return out
