import io
import os
from datetime import datetime
import time
import librosa
import librosa.display
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pywt
import soundfile as sf
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50
from PIL import Image
from pathlib import Path
import math

# ----------------------------------------------------------------------------
# KONFIGURASI
# ----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent

MODEL_PATHS = {
    "Tomat": BASE_DIR / "resnet50_plant_model2.pth",
    "Tembakau": BASE_DIR / "resnet50_plant_model_tobacco.pth"
}
PLANT_ICON = {"Tomat": "🍅", "Tembakau": "🍃"}

MAX_SIZE_MB = 200
DB_RANGE = 80.0          # sama dengan training (tidak disimpan di checkpoint)
ACCENT = "#2e7d32"
EPS_LEVEL = 1e-12        # penghindar log(0) untuk perhitungan level dBFS
SNR_OPTIONS = [20, 15, 10, 5, 0, -5]   # pilihan level SNR (dB) untuk uji noise


# ----------------------------------------------------------------------------
# 1. VALIDASI BERKAS
# ----------------------------------------------------------------------------
def validate_wav(uploaded):
    if uploaded is None:
        return False, "Belum ada berkas yang diunggah.", None, None
    if not uploaded.name.lower().endswith(".wav"):
        return False, "Format berkas harus .wav.", None, None

    data = uploaded.getvalue()
    if len(data) == 0:
        return False, "Berkas kosong.", None, None
    if len(data) > MAX_SIZE_MB * 1024 * 1024:
        return False, f"Ukuran berkas melebihi {MAX_SIZE_MB} MB.", None, None
    if not (data[:4] == b"RIFF" and data[8:12] == b"WAVE"):
        return False, "Header berkas bukan WAV yang valid (RIFF/WAVE).", None, None

    try:
        info = sf.info(io.BytesIO(data))
    except Exception as e:
        return False, f"Berkas WAV tidak dapat dibaca / korup ({e}).", None, None

    if info.samplerate <= 0 or info.frames <= 0:
        return False, "Berkas WAV tidak memiliki durasi atau sampling rate yang valid.", None, None

    return True, "", data, info


# ----------------------------------------------------------------------------
# 2. MODEL (identik dengan kelas saat training)
# ----------------------------------------------------------------------------
class STFTResNet50(nn.Module):
    def __init__(self, num_classes, pretrained=False, dropout=0.5, in_ch=2):
        super().__init__()
        self.backbone = resnet50(weights=None)
        self.backbone.conv1 = nn.Conv2d(in_ch, 64, kernel_size=7, stride=2, padding=3, bias=False)
        in_f = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_f, num_classes))

    def forward(self, x):                # x: (B, 2, T, F)
        x = x.transpose(2, 3)            # (B, 2, F, T)
        return self.backbone(x)


@st.cache_resource(show_spinner="Memuat model ...")
def load_model(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    meta = {k: v for k, v in ckpt.items() if k != "model_state_dict"}
    model = STFTResNet50(int(ckpt["num_classes"]), dropout=float(ckpt.get("dropout", 0.5)))
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, meta


# ----------------------------------------------------------------------------
# 3. PREPROCESSING + FITUR (salinan dari kode training)
# ----------------------------------------------------------------------------
def signal_levels(sig):
    """Level sinyal dalam dBFS (sinyal float32 ternormalisasi -1..1)."""
    if len(sig) == 0:
        return {"peak_db": float("-inf"), "rms_db": float("-inf"), "crest_db": 0.0}
    peak = float(np.max(np.abs(sig)))
    rms = float(np.sqrt(np.mean(np.square(sig, dtype=np.float64))))
    peak_db = 20 * math.log10(peak + EPS_LEVEL)
    rms_db = 20 * math.log10(rms + EPS_LEVEL)
    return {"peak_db": peak_db, "rms_db": rms_db, "crest_db": peak_db - rms_db}


def add_noise_snr(sig, snr_db, seed=0):
    """Tambahkan white Gaussian noise sehingga SNR sinyal:noise = snr_db (dB).
    Seed tetap agar hasil konsisten untuk berkas dan SNR yang sama."""
    p_sig = float(np.mean(np.square(sig, dtype=np.float64)))
    if len(sig) == 0 or p_sig <= 0:
        return sig
    p_noise = p_sig / (10 ** (snr_db / 10))
    noise = np.random.default_rng(seed).normal(0.0, math.sqrt(p_noise), size=sig.shape)
    return (sig + noise).astype(np.float32)


def load_segment(data, cfg, snr_db=None):
    """Baca WAV -> mono -> hilangkan DC -> (opsional) tambah noise pada SNR terpilih
    -> pad/potong ke seg_len (tanpa resampling)."""
    audio, _ = sf.read(io.BytesIO(data), dtype="float32", always_2d=False)
    n_channels = 1 if audio.ndim == 1 else audio.shape[1]
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    dc = float(audio.mean())
    audio = audio - dc
    seg = np.zeros(cfg["seg_len"], dtype=np.float32)
    n = min(len(audio), cfg["seg_len"])
    seg[:n] = audio[:n]
    dc_after = float(seg[:n].mean()) if n else 0.0
    snr_measured = None
    if snr_db is not None and n:
        clean = seg[:n].copy()
        seg[:n] = add_noise_snr(clean, snr_db)      # noise hanya pada bagian sinyal asli
        noise = seg[:n].astype(np.float64) - clean
        p_c = float(np.mean(clean.astype(np.float64) ** 2))
        p_n = float(np.mean(noise ** 2))
        snr_measured = 10 * math.log10((p_c + EPS_LEVEL) / (p_n + EPS_LEVEL))
    stats = {"channels": n_channels, "dc": dc, "n_total": len(audio),
             "dc_after": dc_after, "snr_db": snr_db, "snr_measured": snr_measured}
    stats.update(signal_levels(seg[:n]))   # level dBFS hanya dari bagian sinyal asli (tanpa padding nol)
    return seg, len(audio), stats


def short_time_level_db(seg, cfg):
    """Level RMS (dBFS) per frame, memakai nperseg & hop yang sama dengan STFT."""
    win = cfg["nperseg"]
    if len(seg) < win:
        seg = np.pad(seg, (0, win - len(seg)))
    frames = np.lib.stride_tricks.sliding_window_view(seg, win)[::cfg["hop"]]
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
    t_ms = (np.arange(len(rms)) * cfg["hop"] + win / 2) / cfg["sr"] * 1000
    return t_ms, 20 * np.log10(rms + EPS_LEVEL)


def build_band_index(n_freq, level):
    idx = np.zeros(n_freq, dtype=int)
    for r, f in enumerate(np.linspace(0, 1, n_freq)):
        if f <= 0:
            idx[r] = 0
            continue
        j = int(np.floor(-np.log2(f))) + 1
        idx[r] = 0 if j > level else level - j + 1
    return torch.from_numpy(idx)


def stft_db(seg, cfg):
    x = torch.from_numpy(seg.astype(np.float32))
    win = torch.hann_window(cfg["nperseg"])
    Z = torch.stft(x, n_fft=cfg["nperseg"], hop_length=cfg["hop"], win_length=cfg["nperseg"],
                   window=win, return_complex=True)
    return 20 * torch.log10(Z.abs() + 1e-8)


def dwt_db(seg, cfg):
    coeffs = pywt.wavedec(seg, cfg["wavelet"], level=cfg["level"], mode="periodization")
    rows = []
    for c in coeffs:
        x = torch.from_numpy(np.abs(c).astype(np.float32))[None, None, :]
        rows.append(F.adaptive_avg_pool1d(x, cfg["n_time"])[0, 0])
    bands = torch.stack(rows)
    band_idx = build_band_index(cfg["n_freq"], cfg["level"])
    return 20 * torch.log10(bands[band_idx] + 1e-8)


def _norm(db, lo, hi, mode):
    if mode == "absolute":
        db = torch.clamp(db, lo, hi)
        db = (db - lo) / (hi - lo)
    else:
        mx = db.max()
        db = torch.clamp(db, min=mx - DB_RANGE, max=mx)
        db = (db - db.min()) / (db.max() - db.min() + 1e-8)
    return (db - 0.5) / 0.25


def segment_to_sequence(seg, cfg):
    s_raw, d_raw = stft_db(seg, cfg), dwt_db(seg, cfg)
    s = _norm(s_raw, cfg["db_min"], cfg["db_max"], cfg["norm_mode"])
    d = _norm(d_raw, cfg["dwt_db_min"], cfg["dwt_db_max"], cfg["norm_mode"])
    seq = torch.stack([s.T, d.T]).contiguous()          # (2, T, F)
    return seq, s_raw.numpy(), d_raw.numpy()


def get_cfg(meta):
    c = {
        "sr": int(meta["sample_rate"]),
        "seg_len": int(meta["seg_len"]),
        "nperseg": int(meta["nperseg"]),
        "hop": int(meta["hop"]),
        "wavelet": str(meta["dwt_wavelet"]),
        "level": int(meta["dwt_level"]),
        "norm_mode": str(meta.get("norm_mode", "per_sample")),
        "db_min": float(meta.get("db_min", -100.0)), "db_max": float(meta.get("db_max", 40.0)),
        "dwt_db_min": float(meta.get("dwt_db_min", -100.0)), "dwt_db_max": float(meta.get("dwt_db_max", 20.0)),
        "class_names": list(meta.get("class_names", [])),
    }
    c["n_freq"] = c["nperseg"] // 2 + 1
    c["n_time"] = c["seg_len"] // c["hop"] + 1
    return c


def predict(model, seq, class_names):
    with torch.no_grad():
        proba = F.softmax(model(seq.unsqueeze(0)), dim=1).numpy()[0]
    if not class_names or len(class_names) != len(proba):
        class_names = [f"Kelas {i}" for i in range(len(proba))]
    return class_names, proba


# ----------------------------------------------------------------------------
# VISUALISASI
# ----------------------------------------------------------------------------
def plot_waveform(seg, cfg):
    fig, ax = plt.subplots(figsize=(7, 2.8))
    t = np.arange(len(seg)) / cfg["sr"] * 1000
    ax.plot(t, seg, lw=0.8, color=ACCENT)
    ax.set_xlabel("Waktu (ms)")
    ax.set_ylabel("Amplitudo")
    ax.set_title("Waveform")
    ax.margins(x=0)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_level(seg, cfg, pre):
    t_ms, lvl = short_time_level_db(seg, cfg)
    fig, ax = plt.subplots(figsize=(7, 2.8))
    ax.plot(t_ms, lvl, lw=1.0, color=ACCENT, label="RMS per frame")
    ax.axhline(pre["rms_db"], color="#f9a825", ls="--", lw=1, label=f"RMS total {pre['rms_db']:.1f} dBFS")
    ax.axhline(pre["peak_db"], color="#c62828", ls=":", lw=1, label=f"Peak {pre['peak_db']:.1f} dBFS")
    ax.set_xlabel("Waktu (ms)")
    ax.set_ylabel("Level (dBFS)")
    ax.set_title("Level sinyal terhadap waktu")
    ax.margins(x=0)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    return fig


def _plot_map(mat, cfg, title, ylabel):
    fig, ax = plt.subplots(figsize=(7, 3.2))
    dur = cfg["seg_len"] / cfg["sr"] * 1000
    im = ax.imshow(mat, aspect="auto", origin="lower", cmap="magma",
                   extent=[0, dur, 0, cfg["sr"] / 2 / 1000])
    ax.set_xlabel("Waktu (ms)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label="dB")
    fig.tight_layout()
    return fig


def plot_proba(classes, proba):
    order = np.argsort(proba)
    fig, ax = plt.subplots(figsize=(6, max(1.8, 0.7 * len(classes))))
    colors = [ACCENT if i == order[-1] else "#b0bec5" for i in order]
    ax.barh([classes[i] for i in order], proba[order] * 100, color=colors)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Probabilitas (%)")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for i, v in enumerate(proba[order] * 100):
        ax.text(min(v + 1, 88), i, f"{v:.1f}%", va="center", fontsize=9)
    fig.tight_layout()
    return fig


def _minmax(a):
    return (a - a.min()) / (a.max() - a.min() + 1e-9)


# ----------------------------------------------------------------------------
# ANTARMUKA
# ----------------------------------------------------------------------------
CSS = """
<style>
.block-container {max-width: 980px; padding-top: 2rem;}
.hero {
    background: linear-gradient(135deg, #1b5e20 0%, #43a047 100%);
    color: white; padding: 28px 32px; border-radius: 18px; margin-bottom: 24px;
}
.hero h1 {margin: 0; font-size: 2rem; color: white;}
.hero p {margin: 6px 0 0 0; opacity: .9;}
.step {font-weight: 700; color: #2e7d32; letter-spacing: .04em; font-size: .85rem;
       text-transform: uppercase; margin-bottom: 2px;}
.result-card {
    background: #f1f8e9; border: 1px solid #c5e1a5; border-radius: 16px;
    padding: 22px 26px; text-align: center;
}
.result-card .label {color: #558b2f; font-size: .85rem; text-transform: uppercase;
                     letter-spacing: .06em;}
.result-card .value {font-size: 2.2rem; font-weight: 800; color: #1b5e20;}
.result-card .conf {font-size: 1.1rem; color: #33691e;}
div[data-testid="stFileUploader"] section {border: 2px dashed #81c784; border-radius: 14px;}
</style>
"""


def main():
    st.set_page_config(page_title="Klasifikasi Suara Tanaman", page_icon="🌿", layout="centered")
    st.markdown(CSS, unsafe_allow_html=True)

    st.markdown(
        '<div class="hero"><h1>🌿 Klasifikasi Suara Tanaman</h1>'
        '<p>Deteksi kondisi tanaman tomat dan tembakau dari suara ultrasonik '
        'menggunakan STFT + DWT dan ResNet-50.</p></div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="step">Langkah 1</div>', unsafe_allow_html=True)
    tanaman = st.radio(
        "Pilih jenis tanaman",
        list(MODEL_PATHS),
        format_func=lambda t: f"{PLANT_ICON[t]}  {t}",
        horizontal=True,
    )

    path = MODEL_PATHS[tanaman]
    if not os.path.exists(path):
        st.error(f"Model {tanaman} tidak ditemukan di `{path}`.")
        return
    try:
        model, meta = load_model(path)
        cfg = get_cfg(meta)
    except Exception as e:
        st.error(f"Gagal memuat model: {e}")
        return

    st.markdown('<div class="step" style="margin-top:18px">Langkah 2</div>', unsafe_allow_html=True)
    snr_choice = st.radio(
        "Pilih level noise (SNR, dB)",
        ["Asli"] + SNR_OPTIONS,
        format_func=lambda v: "Asli (tanpa noise)" if v == "Asli" else f"{v} dB",
        horizontal=True,
        help="Noise putih ditambahkan ke sinyal pada SNR yang dipilih. "
             "Semakin kecil nilainya, semakin besar noise.",
    )
    snr_db = None if snr_choice == "Asli" else snr_choice

    st.markdown('<div class="step" style="margin-top:18px">Langkah 3</div>', unsafe_allow_html=True)
    uploaded = st.file_uploader("Unggah berkas suara (.wav)", type=None, key="wav")
    if uploaded is None:
        st.info(f"Unggah berkas WAV (sampling rate {cfg['sr'] / 1000:g} kHz) untuk memulai klasifikasi.")
        return

    ok, msg, data, info = validate_wav(uploaded)
    if not ok:
        st.error(f"❌ Berkas ditolak: {msg} Silakan unggah berkas .wav dengan laju sampel "
                 f"{cfg['sr'] / 1000:g} kHz.")
        return
    if info.samplerate != cfg["sr"]:
        st.error(f"❌ Berkas ditolak: laju sampel berkas {info.samplerate / 1000:g} kHz, sedangkan "
                 f"sistem membutuhkan {cfg['sr'] / 1000:g} kHz. Gunakan rekaman dengan laju sampel yang sama.")
        return

    size_kb = len(data) / 1024
    size_txt = f"{size_kb:.1f} KB" if size_kb < 1024 else f"{size_kb / 1024:.2f} MB"
    dur_ms = info.frames / info.samplerate * 1000
    st.audio(data, format="audio/wav")
    st.success(f"✅ Berkas diterima: **{uploaded.name}** · ukuran {size_txt} · "
               f"{info.frames} sampel ({dur_ms:.2f} ms) · {info.samplerate / 1000:g} kHz")

    try:
        t0 = time.perf_counter()
        with st.spinner("Memproses sinyal dan melakukan klasifikasi ..."):
            seg, n_total, pre = load_segment(data, cfg, snr_db)
            seq, S_db, D_db = segment_to_sequence(seg, cfg)
            classes, proba = predict(model, seq, cfg["class_names"])
        elapsed = time.perf_counter() - t0
    except Exception as e:
        st.error(f"Terjadi kesalahan saat pemrosesan: {e}")
        return

    idx = int(np.argmax(proba))
    st.markdown('<div class="step" style="margin-top:18px">Hasil</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="result-card"><div class="label">{PLANT_ICON[tanaman]} {tanaman} · kelas prediksi</div>'
        f'<div class="value">{classes[idx]}</div>'
        f'<div class="conf">Keyakinan {proba[idx] * 100:.2f}%</div></div>',
        unsafe_allow_html=True,
    )
    st.caption(f"⏱️ Waktu proses {elapsed:.3f} detik")

    # --- Level dB sinyal ---
    st.markdown('<div class="step" style="margin-top:18px">Level sinyal</div>', unsafe_allow_html=True)
    m1, m2, m3 = st.columns(3)
    m1.metric("Peak", f"{pre['peak_db']:.2f} dBFS")
    m2.metric("RMS", f"{pre['rms_db']:.2f} dBFS")
    m3.metric("Crest factor", f"{pre['crest_db']:.2f} dB")
    if pre["peak_db"] >= -0.1:
        st.warning("⚠️ Peak mendekati 0 dBFS, sinyal kemungkinan clipping.")
    if snr_db is not None:
        st.info(f"🔊 Noise ditambahkan: SNR target {snr_db} dB "
                f"(terukur {pre['snr_measured']:.2f} dB). Level di atas dihitung setelah noise ditambahkan.")

    tab1, tab2, tab3 = st.tabs(["📊 Probabilitas", "🔬 Visualisasi sinyal", "ℹ️ Info model"])
    with tab1:
        df = pd.DataFrame({"Kelas": classes, "Probabilitas (%)": np.round(proba * 100, 2)})
        l, r = st.columns([3, 2])
        l.pyplot(plot_proba(classes, proba))
        r.dataframe(df, hide_index=True, use_container_width=True)
        r.metric("Tingkat keyakinan", f"{proba[idx] * 100:.2f}%")
        st.markdown("**Hasil preprocessing**")
        st.write(
            f"- Kanal: {pre['channels']} → mono\n"
            f"- Komponen DC dihapus: {pre['dc']:.6f} → {pre['dc_after']:.1e}\n"
            f"- Panjang sinyal: {n_total} sampel → {cfg['seg_len']} sampel "
            f"({'dipotong' if n_total > cfg['seg_len'] else 'ditambah nol' if n_total < cfg['seg_len'] else 'tetap'})"
        )
        st.markdown("**Level dB**")
        st.write(
            f"- Level sinyal: peak {pre['peak_db']:.2f} dBFS · RMS {pre['rms_db']:.2f} dBFS · "
            f"crest factor {pre['crest_db']:.2f} dB\n"
            f"- Spektrogram STFT: {S_db.min():.1f} s.d. {S_db.max():.1f} dB "
            f"(batas normalisasi model {cfg['db_min']:g} s.d. {cfg['db_max']:g} dB)\n"
            f"- Koefisien DWT: {D_db.min():.1f} s.d. {D_db.max():.1f} dB "
            f"(batas normalisasi model {cfg['dwt_db_min']:g} s.d. {cfg['dwt_db_max']:g} dB)\n"
            f"- Mode normalisasi: {cfg['norm_mode']}"
        )
    with tab2:
        a, b = st.columns(2)
        a.pyplot(plot_waveform(seg, cfg))
        b.pyplot(_plot_map(S_db, cfg, "Spektrogram STFT", "Frekuensi (kHz)"))
        c, d = st.columns(2)
        c.pyplot(_plot_map(D_db, cfg, f"Koefisien DWT ({cfg['wavelet']}, level {cfg['level']})",
                           "Frekuensi (kHz, per pita DWT)"))
        in_stft = _minmax(seq[0].T.numpy())
        in_dwt = _minmax(seq[1].T.numpy())
        d.image([np.flipud(in_stft), np.flipud(in_dwt)],
                caption=["Masukan model: kanal STFT", "Masukan model: kanal DWT"],
                use_container_width=True, clamp=True)
        e, _ = st.columns(2)
        e.pyplot(plot_level(seg, cfg, pre))
    with tab3:
        st.json({k: v for k, v in meta.items()})

    out = pd.DataFrame([{
        "waktu": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "berkas": uploaded.name,
        "tanaman": tanaman,
        "kelas_prediksi": classes[idx],
        "probabilitas": round(float(proba[idx]), 6),
        **{f"prob_{c}": round(float(p), 6) for c, p in zip(classes, proba)},
        "confidence_persen": round(float(proba[idx]) * 100, 2),
        "ukuran_berkas_kb": round(size_kb, 2),
        "sampling_rate_hz": cfg["sr"],
        "kanal_asli": pre["channels"],
        "sampel_asli": n_total,
        "sampel_dianalisis": cfg["seg_len"],
        "durasi_ms": round(cfg["seg_len"] / cfg["sr"] * 1000, 4),
        "snr_target_db": snr_db if snr_db is not None else "asli",
        "snr_terukur_db": round(pre["snr_measured"], 2) if pre["snr_measured"] is not None else "",
        "peak_dbfs": round(pre["peak_db"], 2),
        "rms_dbfs": round(pre["rms_db"], 2),
        "crest_factor_db": round(pre["crest_db"], 2),
        "stft_db_min": round(float(S_db.min()), 2),
        "stft_db_max": round(float(S_db.max()), 2),
        "dwt_db_min": round(float(D_db.min()), 2),
        "dwt_db_max": round(float(D_db.max()), 2),
        "waktu_proses_detik": round(elapsed, 4),
    }])
    st.download_button(
        "⬇️ Unduh hasil (CSV)",
        out.to_csv(index=False).encode("utf-8"),
        file_name=f"hasil_{tanaman.lower()}_{os.path.splitext(uploaded.name)[0]}.csv",
        mime="text/csv",
        use_container_width=True,
    )


if __name__ == "__main__":
    main()
