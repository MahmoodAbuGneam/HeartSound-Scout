import argparse, os, math, io, sys
import numpy as np
import soundfile as sf
from scipy.signal import butter, filtfilt, hilbert, resample_poly, spectrogram
import matplotlib.pyplot as plt
from jinja2 import Template
from datetime import datetime
import webbrowser

# --------------- DSP helpers ---------------
def bandpass(x, fs, lo=20, hi=200, order=4):
    ny = 0.5*fs
    b, a = butter(order, [lo/ny, hi/ny], btype='band')
    return filtfilt(b, a, x)

def lowpass(x, fs, cutoff, order=2):
    ny = 0.5*fs
    b, a = butter(order, cutoff/ny, btype='low')
    return filtfilt(b, a, x)

def robust_z(x):
    x = np.asarray(x, float)
    med = np.median(x)
    mad = np.median(np.abs(x - med)) + 1e-8
    return (x - med) / (1.4826*mad)

def detect_peaks(env, fs, min_distance_ms=220, thresh_rel=0.2):
    thr = float(np.max(env)) * thresh_rel
    peaks, last = [], -10**9
    min_dist = int((min_distance_ms/1000.0)*fs)
    for i in range(1, len(env)-1):
        if env[i] > thr and env[i] >= env[i-1] and env[i] >= env[i+1]:
            if i - last >= min_dist:
                peaks.append(i); last = i
    return np.array(peaks, dtype=int)

def choose_rr_stream(peaks, fs):
    if len(peaks) < 4: return np.arange(len(peaks)-1)
    def rr_stats(idxs):
        rr = np.diff(peaks[idxs]) / fs
        med = np.median(rr)
        mad = np.median(np.abs(rr - med))
        return med, mad
    even = np.arange(0, len(peaks), 2)
    odd  = np.arange(1, len(peaks), 2)
    m0,d0 = rr_stats(even[:-1]) if len(even)>1 else (np.inf, np.inf)
    m1,d1 = rr_stats(odd[:-1])  if len(odd)>1  else (np.inf, np.inf)
    return even if d0 <= d1 else odd

def group_cycles(peaks, fs):
    if len(peaks) < 3: return []
    stream = choose_rr_stream(peaks, fs)
    # Build cycles from consecutive stream “S1-ish” starts, spanning two peaks
    # (S1 ~ peak k, S2 ~ next peak in between, cycle end at start of next S1)
    cycles = []
    for i in range(len(stream)-2):
        s1 = peaks[stream[i]]
        s2 = peaks[stream[i]+1] if (stream[i]+1) < len(peaks) else None
        s1n = peaks[stream[i+1]]
        end = s1n
        if s2 is None: continue
        if end > s1 and (end - s1)/fs <= 2.0:
            cycles.append((s1, s2, end))  # (start, S2-peak, end)
    return cycles

def spectral_features(x_seg, fs):
    X = np.fft.rfft(x_seg * np.hanning(len(x_seg)))
    freqs = np.fft.rfftfreq(len(x_seg), 1/fs)
    mag = np.abs(X) + 1e-9
    psd = mag**2
    tot = np.sum(psd) + 1e-12
    centroid = float(np.sum(freqs*psd)/tot)
    bw = float(np.sqrt(np.sum(((freqs-centroid)**2)*psd)/tot))
    def band(f1, f2):
        m = (freqs>=f1) & (freqs<=f2)
        return float(np.sum(psd[m]) / tot)
    return dict(low=band(20,80), mid=band(80,200), centroid=centroid, bandwidth=bw)

# --------------- Pattern rules (education-only) ---------------
def classify_cycle(x, env, s1_idx, s2_idx, e_idx, fs):
    """
    Returns a short label like "holosystolic (MR-like)", "ejection-type (AS-like)", "S3-like", etc.
    Heuristics only—no diagnosis claims.
    """
    seg = x[s1_idx:e_idx]
    env_seg = env[s1_idx:e_idx]
    if len(seg) < int(0.2*fs): return "uncertain"

    # Split systole (S1->S2) and diastole (S2->next S1)
    sys_seg = x[s1_idx:s2_idx] if s2_idx > s1_idx else x[s1_idx:e_idx]
    dia_seg = x[s2_idx:e_idx]  if s2_idx > s1_idx else x[s1_idx:e_idx]

    # Envelope-based shape
    env_sys = env[s1_idx:s2_idx] if s2_idx > s1_idx else env_seg
    env_dia = env[s2_idx:e_idx]  if s2_idx > s1_idx else env_seg

    # Normalize to compare shapes
    es = env_sys / (np.max(env_sys)+1e-9)
    ed = env_dia / (np.max(env_dia)+1e-9)

    # Simple peak/flatness measures
    sys_peak = float(np.max(es))
    sys_mean = float(np.mean(es))
    sys_edge = float((es[0] + es[-1])/2.0)
    sys_flatness = sys_mean / (sys_peak+1e-9)

    # Spectral features
    f_sys = spectral_features(sys_seg, fs)
    f_dia = spectral_features(dia_seg, fs)

    # S3/S4-like bumps (low-frequency “extra” energy near boundaries)
    # Look ±120 ms around boundaries for a local bump:
    win = max(1, int(0.12*fs))
    s3_like = False
    s4_like = False
    if len(ed) > win+5:
        tail = ed[:win]               # right after S2
        s3_like = float(np.mean(tail)) > 0.35
    if len(es) > win+5:
        head = es[-win:]              # just before S1 (end of systole)
        s4_like = float(np.mean(head)) > 0.35

    # Murmur archetypes:
    # - Holosystolic: sustained mid-band energy across systole (flat envelope)
    # - Ejection-type: envelope rises then falls (less flat), peak near mid-systole
    # - Early diastolic decrescendo: energy high right after S2 and decays
    holosystolic = (sys_flatness > 0.6 and f_sys["mid"] > 0.25)
    ejection     = (sys_flatness <= 0.6 and sys_peak > 0.6 and f_sys["mid"] > 0.15)
    early_dia    = (len(ed)>win and float(np.mean(ed[:win])) > 0.45 and f_dia["mid"] > 0.15)

    if holosystolic:
        return "holosystolic (MR/TR-like)"
    if ejection:
        return "ejection-type (AS/PS-like)"
    if early_dia:
        return "early diastolic (AR-like)"
    if s3_like:
        return "S3-like (volume overload pattern)"
    if s4_like:
        return "S4-like (stiff ventricle pattern)"
    return "uncertain"

# --------------- Core analysis ---------------
def analyze_file(in_wav, show=False):
    # Create automatic output directory with timestamp
    base_name = os.path.splitext(os.path.basename(in_wav))[0]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join("out", f"{base_name}_{timestamp}")
    os.makedirs(out_dir, exist_ok=True)
    x, fs = sf.read(in_wav)
    if x.ndim > 1: x = np.mean(x, axis=1)
    # Resample to 2 kHz for consistency
    target = 2000
    g = math.gcd(int(fs), target)
    x = resample_poly(x, target//g, int(fs)//g)
    fs = target

    x = bandpass(x, fs, 20, 200)
    x = x / (np.max(np.abs(x)) + 1e-9)

    # Envelope + smoothing
    env = np.abs(hilbert(x))
    env = lowpass(env, fs, 8)

    peaks = detect_peaks(env, fs, min_distance_ms=220, thresh_rel=0.2)
    cycles = group_cycles(peaks, fs)

    rows = []
    last_start = None
    for i,(s1, s2, end) in enumerate(cycles):
        dur = (end - s1)/fs
        rr = np.nan
        if last_start is not None:
            rr = (s1 - last_start)/fs
        last_start = s1

        # Per-cycle features
        seg = x[s1:end]
        env_seg = env[s1:end]
        if len(env_seg) < 10: continue

        # Split at S2 for S1/S2 energies
        mid_idx = s2 - s1 if (s2> s1 and s2<end) else int(0.6*len(env_seg))
        s1_energy = float(np.sum(env_seg[:mid_idx]))
        s2_energy = float(np.sum(env_seg[mid_idx:]))
        s1s2 = (s1_energy+1e-9)/(s2_energy+1e-9)

        # Residual baseline energy (lowest 1/3)
        resid = float(np.mean(np.sort(env_seg)[:max(1, len(env_seg)//3)]) / (np.mean(env_seg)+1e-9))

        # Spectral features whole-cycle
        f_all = spectral_features(seg, fs)

        rows.append(dict(
            idx=i, t_start=s1/fs, t_end=end/fs, dur=dur, rr=rr,
            s1s2_ratio=s1s2, resid=resid, **f_all,
            s1=s1, s2=s2, e=end
        ))

    if not rows:
        raise RuntimeError("Could not segment cycles—try a cleaner/louder recording.")

    import pandas as pd
    df = pd.DataFrame(rows)

    # Rhythm metrics
    if np.any(np.isfinite(df["rr"])):
        rz_rr = robust_z(df["rr"].fillna(method="bfill").fillna(method="ffill").to_numpy())
    else:
        rz_rr = np.zeros(len(df))

    # Feature z-scores
    zcols = ["dur","s1s2_ratio","resid","centroid","bandwidth","mid","low"]
    zmap = {}
    for c in zcols:
        vals = df[c].to_numpy()
        z = np.zeros_like(vals)
        finite = np.isfinite(vals)
        if np.any(finite):
            z[finite] = robust_z(vals[finite])
        zmap[c] = z

    # Anomaly score
    Z = np.vstack([zmap[c] for c in zcols if c in zmap]).T
    anom = np.max(np.abs(Z), axis=1)
    df["anom_score"] = anom
    df["hr"] = np.where(np.isfinite(df["rr"]), 60.0/np.clip(df["rr"], 1e-3, None), np.nan)

    # Flags
    df["flag"] = (df["anom_score"] > 3.0) | (df["hr"] < 45) | (df["hr"] > 110) | (np.abs(rz_rr) > 3.0)

    # Pattern labels
    labels = []
    for _, r in df.iterrows():
        lbl = classify_cycle(x, env, int(r.s1), int(r.s2), int(r.e), fs)
        labels.append(lbl)
    df["pattern"] = labels

    # Save cleaned audio and plots
    sf.write(os.path.join(out_dir, "clean.wav"), x, fs)

    # Waveform + envelope
    t = np.arange(len(x))/fs
    plt.figure(figsize=(8,2.5))
    plt.plot(t, x, alpha=0.5)
    plt.plot(t, env/np.max(env+1e-9))
    for s1,s2,e in cycles:
        plt.axvspan(s1/fs, e/fs, alpha=0.08)
    plt.title("Filtered signal (20–200 Hz) and envelope")
    plt.xlabel("Time (s)")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "wave_envelope.png"), dpi=100)
    if show: plt.show()
    plt.close()

    # RR plot
    plt.figure(figsize=(6,2.5))
    rr = df["rr"].to_numpy()
    plt.plot(np.where(np.isfinite(rr), rr, np.nan), marker="o")
    plt.title("RR intervals (s)")
    plt.xlabel("Beat index"); plt.ylabel("s")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "rr_plot.png"), dpi=100)
    if show: plt.show()
    plt.close()

    # Spectrogram
    f, tt, Sxx = spectrogram(x, fs=fs, nperseg=256, noverlap=192)
    plt.figure(figsize=(8,2.5))
    plt.pcolormesh(tt, f, 10*np.log10(Sxx+1e-12), shading='gouraud')
    plt.ylim(0, 300)
    plt.xlabel("Time (s)"); plt.ylabel("Hz")
    plt.title("Spectrogram")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "spectrogram.png"), dpi=100)
    if show: plt.show()
    plt.close()

    # HTML report
    flagged = df[df["flag"]==True].copy()
    template = Template("""
    <html><head><meta charset="utf-8"><title>HeartSound Scout Report</title>
    <style>
      body{font-family:system-ui,Segoe UI,Arial;margin:24px}
      table{border-collapse:collapse;width:100%} th,td{border:1px solid #ddd;padding:6px}
      th{background:#f4f4f4;text-align:left}
    </style></head>
    <body>
      <h1>HeartSound Scout – Educational Report</h1>
      <p><b>File:</b> {{fname}}</p>
      <ul>
        <li>Total cycles: {{total}}</li>
        <li>Flagged cycles: {{flagged}}</li>
        <li>Rules: |z|>3, HR&lt;45 or &gt;110, or RR outlier (|z|>3)</li>
      </ul>
      <img src="wave_envelope.png" width="80%" style="max-width: 800px;"><br/>
      <img src="spectrogram.png" width="80%" style="max-width: 800px;"><br/>
      <img src="rr_plot.png" width="60%" style="max-width: 600px;"><br/>
      <h2>Flagged cycles</h2>
      {% if flagged>0 %}
      <table>
        <tr><th>#</th><th>Start(s)</th><th>End(s)</th><th>Dur</th><th>RR</th><th>HR</th><th>S1/S2</th><th>Resid</th><th>Mid-band</th><th>Z-max</th><th>Pattern</th></tr>
        {% for r in rows %}
          <tr>
            <td>{{r.idx}}</td>
            <td>{{"%.2f"%r.t_start}}</td>
            <td>{{"%.2f"%r.t_end}}</td>
            <td>{{"%.2f"%r.dur}}</td>
            <td>{{"%.2f"%(r.rr if r.rr==r.rr else -1)}}</td>
            <td>{{"%.0f"%(r.hr if r.hr==r.hr else -1)}}</td>
            <td>{{"%.2f"%r.s1s2_ratio}}</td>
            <td>{{"%.2f"%r.resid}}</td>
            <td>{{"%.2f"%r.mid}}</td>
            <td>{{"%.2f"%r.anom_score}}</td>
            <td>{{r.pattern}}</td>
          </tr>
        {% endfor %}
      </table>
      {% else %}
        <p>No cycles exceeded thresholds 🎉</p>
      {% endif %}
      <p style="margin-top:24px;color:#666"><i>Educational demo only – not for diagnosis or clinical use.</i></p>
    </body></html>
    """)
    html = template.render(
        fname=os.path.basename(in_wav), total=len(df), flagged=int(flagged.shape[0]),
        rows=flagged.to_dict(orient="records")
    )
    with open(os.path.join(out_dir, "report.html"), "w", encoding="utf-8") as f:
        f.write(html)

    return df

# --------------- Live oscilloscope (optional) ---------------
def live_from_mic(show=True):
    try:
        import sounddevice as sd
    except Exception:
        print("sounddevice not installed; run: pip install sounddevice")
        sys.exit(1)

    fs = 2000
    bp_lo, bp_hi = 20, 200
    fig, ax = plt.subplots(figsize=(10,3))
    buf_len = fs * 4
    buf = np.zeros(buf_len, dtype=np.float32)
    line, = ax.plot(np.arange(buf_len)/fs, buf)
    ax.set_ylim(-1, 1); ax.set_xlim(0, buf_len/fs)
    ax.set_xlabel("Time (s)"); ax.set_title("Live heart/lung sound (bandpass 20–200 Hz)")

    ny = 0.5*fs
    b, a = butter(4, [bp_lo/ny, bp_hi/ny], btype='band')

    def callback(indata, frames, time, status):
        nonlocal buf
        x = indata[:,0].astype(np.float32)
        x = filtfilt(b, a, x)
        m = max(1e-6, np.max(np.abs(x)))
        x = x / m
        buf = np.roll(buf, -len(x))
        buf[-len(x):] = x

    stream = sd.InputStream(channels=1, samplerate=fs, callback=callback)
    stream.start()

    import matplotlib.animation as animation
    def update(_):
        line.set_ydata(buf)
        return (line,)

    ani = animation.FuncAnimation(fig, update, interval=50, blit=True)
    plt.show()
    stream.stop(); stream.close()

# --------------- CLI ---------------
def main():
    p = argparse.ArgumentParser(description="HeartSound Scout (educational)")
    p.add_argument("wav", nargs="?", help="Input WAV file (mono). Omit with --live.")
    p.add_argument("--show", action="store_true", help="Open plots interactively")
    p.add_argument("--live", action="store_true", help="Live oscilloscope from microphone")
    args = p.parse_args()

    if args.live:
        live_from_mic(show=True)
        return

    if not args.wav:
        print("Provide a WAV file or use --live")
        sys.exit(1)

    df = analyze_file(args.wav, show=args.show)
    base_name = os.path.splitext(os.path.basename(args.wav))[0]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join("out", f"{base_name}_{timestamp}")
    print(f"Done. Artifacts saved in {out_dir}")
    print("Files: clean.wav, wave_envelope.png, spectrogram.png, rr_plot.png, report.html")
    
    # Auto-open the HTML report
    report_path = os.path.join(out_dir, "report.html")
    report_url = f"file:///{os.path.abspath(report_path).replace(os.sep, '/')}"
    print(f"Opening report: {report_url}")
    webbrowser.open(report_url)

if __name__ == "__main__":
    main()
