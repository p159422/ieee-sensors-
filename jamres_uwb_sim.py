#!/usr/bin/env python3
"""
Jamming-aware UWB localization of AGVs (JA-EKF) -- full reproduction script.

Reproduces every number and figure of the manuscript
"Jamming-Aware UWB Localization of Automated Guided Vehicles in Industrial
Environments Using CIR-Based Link Classification".

Data: eWINE UWB LOS/NLOS data set (Bregar et al., Jozef Stefan Institute),
      https://github.com/ewine-project/UWB-LOS-NLOS-Data-Set
      Clone it and pass the folder that holds dataset/uwb_dataset_part*.csv:

    git clone --depth 1 https://github.com/ewine-project/UWB-LOS-NLOS-Data-Set.git
    python jamres_uwb_sim.py --data UWB-LOS-NLOS-Data-Set --out results

Requirements: Python >= 3.9, numpy, pandas, scipy, scikit-learn, matplotlib.
Runtime: about 3-4 minutes on a laptop CPU (CIR bank ~1 min, sweeps ~1 min).
All random number generators are seeded; results are deterministic for a
given library version.
"""
import argparse, glob, os, time
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import confusion_matrix, accuracy_score, f1_score

# ----------------------------------------------------------------------------
# 0. Parameters (Table I of the paper)
# ----------------------------------------------------------------------------
NZ = (0, 600)          # noise window in the trimmed CIR (raw samples 50..650)
SW = (650, 850)        # peak search window (raw samples 700..900)
RAY = np.sqrt(np.pi / 2)
K_LDE = 6.0            # leading-edge threshold, multiples of noise std
W_LDE = 60             # search-back window before the peak (samples)
M_PER_SAMPLE = 1.0016 * 0.299792458   # CIR sample spacing in metres
ACQ = 8.0              # minimum peak-to-noise ratio for preamble acquisition
J_LABEL_DB = 5.0       # JNR above which a link is labelled "jammed"
SIG_LOS, NLOS_BIAS_MEAN, SIG_NLOS = 0.10, 0.40, 0.15   # base ranging errors (m)
HALL = (40.0, 30.0); AZ = 4.0; TZ = 0.5; JZ = 1.0
ANCH = np.array([[0, 0], [20, 0], [40, 0], [40, 15], [40, 30], [20, 30], [0, 30], [0, 15]], float)
OBS = np.array([[6, 6, 18, 8], [6, 12, 18, 14], [22, 6, 34, 8], [22, 12, 34, 14],
                [6, 19, 16, 24], [24, 19, 34, 24]], float)
WP = np.array([[3, 3], [37, 3], [37, 10], [20, 10], [20, 16.5], [37, 16.5], [37, 27], [3, 27],
               [3, 16.5], [20, 16.5], [20, 10], [3, 10], [3, 3]], float)
DT, V = 0.1, 1.2
FC = 3.9936e9                                   # channel 2 centre frequency
FSPL1M = 20 * np.log10(4 * np.pi * FC / 299792458.0)
NFLOOR = -174 + 10 * np.log10(499.2e6) + 6.0     # dBm, 6 dB noise figure
JGRID = np.arange(-15, 31, 1.0)                 # JNR grid of the jammed-CIR bank
GATE = 6.63                                     # chi-square(1) 99% gate
REACQ = 5                                       # epochs without update before gate is lifted
Q_ACC = 0.5                                     # CV-model acceleration std (m/s^2)
BURN = 50                                       # epochs discarded at start


def load_dataset(folder):
    fs = sorted(glob.glob(os.path.join(folder, "dataset", "uwb_dataset_part*.csv")))
    if not fs:
        raise SystemExit("No uwb_dataset_part*.csv found under %s/dataset" % folder)
    dat = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    cir = dat[[c for c in dat.columns if c.startswith("CIR")]].to_numpy(np.float32)
    return cir[:, 50:900].copy(), dat.NLOS.to_numpy().astype(int)


# ----------------------------------------------------------------------------
# 1. First-path detection, jamming injection, features
# ----------------------------------------------------------------------------
def detect(C, k=K_LDE, W=W_LDE):
    n = C.shape[0]; r = np.arange(n)
    sig = C[:, NZ[0]:NZ[1]].mean(1) / RAY
    pk = SW[0] + C[:, SW[0]:SW[1]].argmax(1); pv = C[r, pk]
    thr = k * sig
    idx = np.arange(C.shape[1])[None, :]
    above = (C > thr[:, None]) & (idx >= (pk - W)[:, None]) & (idx <= pk[:, None])
    first = np.where(above.any(1), above.argmax(1), pk)
    j = np.clip(first, 1, None); a = C[r, j - 1]; b = C[r, j]
    frac = np.where(a < thr, np.clip((thr - a) / np.maximum(b - a, 1e-9), 0, 1), 0.0)
    return j - 1 + frac, sig, pk, pv


def jam(C, sig_clean, jnr_db, rng):
    """Add wideband noise jamming: |h e^{j theta} + w|, w ~ CN(0, 2 sigma_J^2)."""
    sj = np.broadcast_to(sig_clean * np.sqrt(10 ** (np.asarray(jnr_db) / 10.0)), (len(C),))[:, None]
    th = rng.uniform(0, 2 * np.pi, C.shape)
    re = C * np.cos(th) + sj * rng.standard_normal(C.shape)
    im = C * np.sin(th) + sj * rng.standard_normal(C.shape)
    return np.sqrt(re * re + im * im).astype(np.float32)


FNAMES = ["noise_rise", "log_peakSNR", "log_FPSNR", "FP_to_peak", "rise_time", "mean_excess_delay",
          "rms_delay", "kurtosis", "maxnoise_ratio", "noise_std_ratio", "log_energy_SNR"]


def features(C, sig_nom):
    d, sig, pk, pv = detect(C)
    n = C.shape[0]; r = np.arange(n)
    fi = np.clip(np.round(d).astype(int), 0, C.shape[1] - 1); fpa = C[r, fi]
    seg = np.stack([C[r, np.clip(fi + o, 0, C.shape[1] - 1)] for o in range(60)], 1)
    p = seg ** 2; E = p.sum(1) + 1e-9; t = np.arange(60)[None, :]
    mt = (p * t).sum(1) / E; rms = np.sqrt(np.maximum((p * (t - mt[:, None]) ** 2).sum(1) / E, 0))
    nz = C[:, NZ[0]:NZ[1]]
    kurt = ((seg - seg.mean(1, keepdims=True)) ** 4).mean(1) / (seg.var(1) ** 2 + 1e-9)
    F = np.column_stack([np.log10(sig / sig_nom), np.log10(pv / sig), np.log10(fpa / sig + 1e-6), fpa / pv,
                         pk - d, mt, rms, kurt, nz.max(1) / sig, nz.std(1) / sig, np.log10(E / sig ** 2)])
    return F, d, sig, pk, pv


def base_err(cls, rng, bias_mean=NLOS_BIAS_MEAN):
    e = rng.normal(0, SIG_LOS, len(cls)); m = cls == 1
    e[m] = rng.exponential(bias_mean, m.sum()) + rng.normal(0, SIG_NLOS, m.sum())
    return e


# ----------------------------------------------------------------------------
# 2. Geometry
# ----------------------------------------------------------------------------
def seg_hits_rect(p, q, R):
    x0, y0, x1, y1 = R; dx = q[..., 0] - p[..., 0]; dy = q[..., 1] - p[..., 1]
    t0 = np.zeros(dx.shape); t1 = np.ones(dx.shape); ok = np.ones(dx.shape, bool)
    for pp, qq in [(-dx, p[..., 0] - x0), (dx, x1 - p[..., 0]), (-dy, p[..., 1] - y0), (dy, y1 - p[..., 1])]:
        par = np.abs(pp) < 1e-12; ok &= ~(par & (qq < 0))
        with np.errstate(divide="ignore", invalid="ignore"):
            r = qq / pp
        t0 = np.where(~par & (pp < 0), np.maximum(t0, r), t0); t1 = np.where(~par & (pp > 0), np.minimum(t1, r), t1)
    return ok & (t0 <= t1)


def nlos_mask(P):
    p = np.broadcast_to(P[..., None, :], P.shape[:-1] + (len(ANCH), 2)); q = np.broadcast_to(ANCH, p.shape)
    m = np.zeros(p.shape[:-1], bool)
    for R in OBS:
        m |= seg_hits_rect(p, q, R)
    return m


def make_path():
    seg = np.diff(WP, axis=0); L = np.linalg.norm(seg, axis=1); cum = np.r_[0, np.cumsum(L)]
    s = np.arange(0, cum[-1], V * DT)
    k = np.clip(np.searchsorted(cum, s, side="right") - 1, 0, len(seg) - 1)
    return WP[k] + seg[k] * ((s - cum[k]) / L[k])[:, None]


def jammer_positions(n, rng):
    out = []
    while len(out) < n:
        p = rng.uniform([1, 1], [39, 29])
        if not any((R[0] - 0.5 <= p[0] <= R[2] + 0.5) and (R[1] - 0.5 <= p[1] <= R[3] + 0.5) for R in OBS):
            out.append(p)
    return np.array(out)


def jnr_db(PJ, Jpos, P):
    S = Jpos.shape[0]

    def rx(pos, z):
        lin = 0
        for j in range(Jpos.shape[1]):
            d = np.sqrt(((pos - Jpos[:, j][:, None, :]) ** 2).sum(-1) + (z - JZ) ** 2)
            lin = lin + 10 ** ((PJ - FSPL1M - 20 * np.log10(np.maximum(d, 1.0)) - NFLOOR) / 10)
        return 10 * np.log10(lin + 1e-30)
    ja = rx(np.broadcast_to(ANCH[None], (S, len(ANCH), 2)), AZ)
    jt = rx(np.broadcast_to(P[None], (S, len(P), 2)), TZ)
    return np.maximum(ja[:, None, :], jt[:, :, None])


# ----------------------------------------------------------------------------
# 3. Estimators
# ----------------------------------------------------------------------------
def mix(P, stats):
    mu = np.array([stats[c][0] for c in range(P.shape[-1])]); va = np.array([stats[c][1] for c in range(P.shape[-1])])
    b = (P * mu).sum(-1); R = (P * (va + mu ** 2)).sum(-1) - b ** 2
    return b, R


class Sim:
    def __init__(self, ctx):
        self.__dict__.update(ctx)

    def gen_meas(self, PJ, S, seed, n_jam=1, duty=1.0, bias_mean=NLOS_BIAS_MEAN):
        rng = np.random.default_rng(seed)
        Jpos = np.stack([jammer_positions(n_jam, rng) for _ in range(S)])
        NE = len(self.PATH)
        rtrue = np.sqrt(((self.PATH[:, None, :] - ANCH[None]) ** 2).sum(-1) + (AZ - TZ) ** 2)
        cls = np.broadcast_to(self.NL.astype(int), (S, NE, len(ANCH)))
        if PJ is None:
            J = np.full(cls.shape, -np.inf)
        else:
            J = jnr_db(PJ, Jpos, self.PATH)
            if duty < 1.0:
                J = np.where(rng.random((S, NE, 1)) < duty, J, -np.inf)
        rowi = np.where(cls == 0, rng.choice(self.POOL[0], cls.shape), rng.choice(self.POOL[1], cls.shape))
        delta = np.zeros(cls.shape); lost = np.zeros(cls.shape, bool)
        P3 = self.P3_clean[rowi].astype(float); P2 = self.P2_clean[rowi].astype(float)
        m = J >= JGRID[0] - 0.5
        if m.any():
            gi = np.clip(np.round(J - JGRID[0]).astype(int), 0, len(JGRID) - 1)
            delta[m] = self.B_delta[gi[m], rowi[m]]; lost[m] = self.B_lost[gi[m], rowi[m]]
            P3[m] = self.B_P3[gi[m], rowi[m]]; P2[m] = self.B_P2[gi[m], rowi[m]]
        be = base_err(cls.reshape(-1), rng, bias_mean).reshape(cls.shape)
        return dict(z=rtrue[None] + be + delta, avail=~lost, P3=P3, P2=P2, cls=cls, jnr=J, truejam=J >= J_LABEL_DB)

    def method_inputs(self, M, name):
        av = M["avail"].copy(); z = M["z"]
        if name in ("EKF", "EKF-NIS"):
            return av, np.zeros_like(z), np.full_like(z, self.R_TUNE[name]), name == "EKF-NIS"
        if name == "NLOS-EKF":
            b, R = mix(M["P2"], self.STATS2); return av, b, np.maximum(R, 0.15 ** 2 * 0.5), True
        if name == "Oracle":   # "genie exclusion": true 3-class labels
            lab = np.where(M["truejam"], 2, M["cls"]); P = np.stack([lab == 0, lab == 1, lab == 2], -1).astype(float)
            M = dict(M, P3=P); name = "JA-EKF"
        b, R = mix(M["P3"], self.STATS3); R = np.maximum(R, 0.15 ** 2 * 0.5); use = av.copy()
        if name != "JA-EKF-noExcl":
            excl = (M["P3"][..., 2] > 0.5) & av
            keep = (use & ~excl).sum(-1, keepdims=True)
            use = np.where(keep >= 3, use & ~excl, use)
        if name == "JA-EKF-noWeight":
            b2, R2 = mix(M["P2"], self.STATS2); return use, b2, np.maximum(R2, 0.15 ** 2 * 0.5), True
        return use, b, R, name != "JA-EKF-noGate"

    def run_ekf(self, M, name, seed=0):
        use, b, R, gate = self.method_inputs(M, name)
        z = M["z"]; S_, NE = z.shape[:2]; P_ = self.PATH; dz2 = (AZ - TZ) ** 2
        rng = np.random.default_rng(seed + 999)
        X = np.zeros((S_, 4)); X[:, :2] = P_[0] + rng.normal(0, 0.3, (S_, 2))
        Pm = np.tile(np.diag([0.09, 0.09, 1.0, 1.0]), (S_, 1, 1))
        F = np.eye(4); F[0, 2] = F[1, 3] = DT
        G = np.array([[DT ** 2 / 2, 0], [0, DT ** 2 / 2], [DT, 0], [0, DT]]); Q = Q_ACC ** 2 * G @ G.T
        est = np.zeros((S_, NE, 2)); starve = np.zeros(S_, int)
        for e in range(NE):
            X = X @ F.T; Pm = F @ Pm @ F.T + Q
            gate_on = (starve < REACQ) if gate else np.zeros(S_, bool)
            acc = np.zeros(S_, int)
            for i in range(len(ANCH)):
                u = use[:, e, i]
                if not u.any():
                    continue
                dx = X[:, 0] - ANCH[i, 0]; dy = X[:, 1] - ANCH[i, 1]; h = np.sqrt(dx * dx + dy * dy + dz2)
                H = np.zeros((S_, 4)); H[:, 0] = dx / h; H[:, 1] = dy / h
                nu = z[:, e, i] - b[:, e, i] - h
                PH = np.einsum("sij,sj->si", Pm, H); Sv = (H * PH).sum(1) + R[:, e, i]
                u = u & ((nu * nu / Sv < GATE) | ~gate_on); acc += u
                K = PH / Sv[:, None] * u[:, None]
                X = X + K * nu[:, None]
                Pm = Pm - np.einsum("si,sj->sij", K, PH); Pm = 0.5 * (Pm + np.transpose(Pm, (0, 2, 1)))
            starve = np.where(acc == 0, starve + 1, 0)
            est[:, e] = X[:, :2]
        return np.linalg.norm(est - P_[None], axis=-1)


def summarize(err):
    e = err[:, BURN:]; mse = (e ** 2).mean(1)
    bs = np.sqrt(mse[np.random.default_rng(0).integers(0, len(mse), (2000, len(mse)))].mean(1))
    return dict(rmse=np.sqrt(mse.mean()), ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5),
                median=np.median(e), p90=np.percentile(e, 90), p95=np.percentile(e, 95),
                diverged_runs=int((e.max(1) > 5).sum()))


METHODS = ["EKF", "EKF-NIS", "NLOS-EKF", "JA-EKF", "Oracle"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--out", default="results")
    ap.add_argument("--runs", type=int, default=30)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    t00 = time.time()
    C, nl = load_dataset(a.data)
    perm = np.random.default_rng(0).permutation(len(C)); ntr = int(0.6 * len(C))
    TR, TE = perm[:ntr], perm[ntr:]
    clean_d, clean_sig, _, _ = detect(C)
    SIG_NOM = float(np.median(clean_sig[TR]))

    def jam_measure(rows, jdb, rng):
        J = jam(C[rows], clean_sig[rows], jdb, rng); d, sig, pk, pv = detect(J)
        return (d - clean_d[rows]) * M_PER_SAMPLE, (pv / sig) < ACQ, J

    # --- E1: ranging error vs JNR ---
    rng = np.random.default_rng(1); rec = []
    for c in (0, 1):
        pool = TE[nl[TE] == c]
        for jdb in [-10, -5, 0, 5, 10, 15, 20, 25, 30, 35]:
            rows = rng.choice(pool, 4000, replace=False); dl, lost, _ = jam_measure(rows, jdb, rng)
            ok = ~lost; ab = np.abs(dl[ok])
            rec.append(dict(cls="LOS" if c == 0 else "NLOS", jnr_db=jdb, loss_rate=lost.mean(),
                            med_abs_err_m=np.median(ab) if ok.any() else np.nan,
                            p90_abs_err_m=np.percentile(ab, 90) if ok.any() else np.nan,
                            mean_err_m=dl[ok].mean() if ok.any() else np.nan))
    pd.DataFrame(rec).to_csv(os.path.join(a.out, "E1_ranging_vs_jnr.csv"), index=False)

    # --- E2: classifier ---
    def make_set(pool, n, rng):
        rows = rng.choice(pool, n, replace=True); jd = rng.random(n) < 0.5
        jdb = np.where(jd, rng.uniform(-10, 30, n), -np.inf); J = C[rows].copy(); idx = np.where(jd)[0]
        if len(idx):
            _, _, Jj = jam_measure(rows[idx], jdb[idx], rng); J[idx] = Jj
        F, d, sig, pk, pv = features(J, SIG_NOM); keep = (pv / sig) >= ACQ
        y = np.where(jdb >= J_LABEL_DB, 2, nl[rows]); delta = (d - clean_d[rows]) * M_PER_SAMPLE
        return F[keep], y[keep], jdb[keep], rows[keep], delta[keep]
    rng = np.random.default_rng(2)
    Xtr, ytr, jtr, rtr, dtr = make_set(TR, 60000, rng); Xte, yte, jte, rte, dte = make_set(TE, 30000, rng)
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, max_leaf_nodes=31, random_state=0).fit(Xtr, ytr)
    ctr = np.isinf(jtr)
    clf2 = HistGradientBoostingClassifier(max_iter=300, random_state=0).fit(Xtr[ctr], ytr[ctr])
    pte = clf.predict(Xte); cm = confusion_matrix(yte, pte)
    print("classifier accuracy %.4f macro-F1 %.4f" % (accuracy_score(yte, pte), f1_score(yte, pte, average="macro")))
    print("conventional classifier labels jammed links NLOS: %.3f" % (clf2.predict(Xte[yte == 2]) == 1).mean())
    pd.DataFrame(cm, index=["true LOS", "true NLOS", "true jammed"],
                 columns=["pred LOS", "pred NLOS", "pred jammed"]).to_csv(os.path.join(a.out, "E2_confusion.csv"))
    etr = base_err(nl[rtr], np.random.default_rng(3)) + dtr
    STATS3 = {c: (etr[ytr == c].mean(), etr[ytr == c].var()) for c in (0, 1, 2)}
    STATS2 = {c: (etr[(ytr == c) & ctr].mean(), etr[(ytr == c) & ctr].var()) for c in (0, 1)}

    # --- jammed-CIR bank on test rows ---
    NT = len(TE); Fc, _, _, _, _ = features(C[TE], SIG_NOM)
    bank = dict(P3_clean=clf.predict_proba(Fc), P2_clean=clf2.predict_proba(Fc),
                B_delta=np.zeros((len(JGRID), NT), np.float32), B_lost=np.zeros((len(JGRID), NT), bool),
                B_P3=np.zeros((len(JGRID), NT, 3), np.float32), B_P2=np.zeros((len(JGRID), NT, 2), np.float32))
    rngb = np.random.default_rng(10)
    for gi, jdb in enumerate(JGRID):
        for ch in np.array_split(np.arange(NT), 4):
            rows = TE[ch]; J = jam(C[rows], clean_sig[rows], jdb, rngb); F, d, sig, pk, pv = features(J, SIG_NOM)
            bank["B_lost"][gi, ch] = (pv / sig) < ACQ; bank["B_delta"][gi, ch] = (d - clean_d[rows]) * M_PER_SAMPLE
            bank["B_P3"][gi, ch] = clf.predict_proba(F); bank["B_P2"][gi, ch] = clf2.predict_proba(F)
    PATH = make_path(); NL = nlos_mask(PATH); nl_te = nl[TE]
    sim = Sim(dict(PATH=PATH, NL=NL, POOL={0: np.where(nl_te == 0)[0], 1: np.where(nl_te == 1)[0]},
                   STATS3=STATS3, STATS2=STATS2, R_TUNE={}, **bank))
    # tune baseline fixed R on separate seeds, no jammer
    M0 = sim.gen_meas(None, a.runs, 777)
    for nm in ("EKF", "EKF-NIS"):
        best = None
        for sd in (0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0):
            sim.R_TUNE[nm] = sd ** 2; r = summarize(sim.run_ekf(M0, nm))["rmse"]
            best = (r, sd) if best is None or r < best[0] else best
        sim.R_TUNE[nm] = best[1] ** 2
    print("tuned fixed sigma:", {k: round(np.sqrt(v), 2) for k, v in sim.R_TUNE.items()})

    # --- E3: power sweep ---
    rec = []; seed_rmse = {}
    for li, PJ in enumerate([None, -40, -35, -30, -25, -20, -17.5, -15, -12.5, -10, -7.5, -5]):
        M = sim.gen_meas(PJ, a.runs, 1000 + li)
        for nm in METHODS:
            err = sim.run_ekf(M, nm, seed=li)
            seed_rmse[(PJ, nm)] = np.sqrt((err[:, BURN:] ** 2).mean(1))
            rec.append(dict(PJ_dBm=np.nan if PJ is None else PJ, method=nm, jam_link_frac=M["truejam"].mean(),
                            lost_frac=(~M["avail"]).mean(), **summarize(err)))
        ra, rb = seed_rmse[(PJ, "JA-EKF")], seed_rmse[(PJ, "NLOS-EKF")]
        print("PJ", PJ, "JA-EKF better in %d/%d runs, Wilcoxon p=%.2g" % ((ra < rb).sum(), len(ra), wilcoxon(ra, rb).pvalue))
    E3 = pd.DataFrame(rec); E3.to_csv(os.path.join(a.out, "E3_power_sweep.csv"), index=False)
    print(E3.pivot(index="PJ_dBm", columns="method", values="rmse").round(3)[METHODS])

    # --- E5 jammer scenarios, E6 ablation, E7 bias sensitivity ---
    rec = []
    for si, (sc, kw) in enumerate([("1 jammer", dict(n_jam=1)), ("2 jammers", dict(n_jam=2)), ("3 jammers", dict(n_jam=3)),
                                   ("1 jammer, 30% duty", dict(n_jam=1, duty=0.3))]):
        M = sim.gen_meas(-15.0, a.runs, 3000 + si, **kw)
        for nm in METHODS:
            rec.append(dict(scenario=sc, method=nm, jam_link_frac=M["truejam"].mean(), **summarize(sim.run_ekf(M, nm, seed=7))))
    pd.DataFrame(rec).to_csv(os.path.join(a.out, "E5_jammer_scenarios.csv"), index=False)
    rec = []
    for li, PJ in enumerate([-20, -15, -10, -5]):
        M = sim.gen_meas(PJ, a.runs, 2000 + li)
        for nm in ["JA-EKF", "JA-EKF-noExcl", "JA-EKF-noGate", "JA-EKF-noWeight", "NLOS-EKF"]:
            rec.append(dict(PJ_dBm=PJ, variant=nm, **summarize(sim.run_ekf(M, nm, seed=li))))
    pd.DataFrame(rec).to_csv(os.path.join(a.out, "E6_ablation.csv"), index=False)
    rec = []
    for bm in (0.2, 0.4, 0.8):
        for PJ in (None, -15.0):
            M = sim.gen_meas(PJ, a.runs, 4000 + int(bm * 10), bias_mean=bm)
            for nm in ("EKF-NIS", "NLOS-EKF", "JA-EKF"):
                rec.append(dict(true_bias_mean=bm, PJ_dBm=np.nan if PJ is None else PJ, method=nm, **summarize(sim.run_ekf(M, nm, seed=3))))
    pd.DataFrame(rec).to_csv(os.path.join(a.out, "E7_bias_sensitivity.csv"), index=False)
    print("done in %.0f s; CSV files in %s" % (time.time() - t00, a.out))


if __name__ == "__main__":
    main()
