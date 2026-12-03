import io
import math
import os
from datetime import datetime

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
from pathlib import Path

# ----------------------------------------------------------------------------
# KONFIGURASI (tetap, sesuai saat model dilatih)
# ----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent

MODEL_PATHS = {
    "Tomat": BASE_DIR / "resnet50_plant_model2.pth",
    "Tembakau": BASE_DIR / "resnet50_plant_model_tobacco.pth",
}

PLANT_ICON = {"Tomat": "🍅", "Tembakau": "🍃"}

MAX_SIZE_MB = 200
DB_RANGE = 80.0          # sama dengan training (tidak disimpan di checkpoint)
ACCENT = "#2e7d32"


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
def load_segment(data, cfg):
    """Baca WAV -> mono -> hilangkan DC -> pad/potong ke seg_len (tanpa resampling)."""
    audio, _ = sf.read(io.BytesIO(data), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = audio - audio.mean()
    seg = np.zeros(cfg["seg_len"], dtype=np.float32)
    n = min(len(audio), cfg["seg_len"])
    seg[:n] = audio[:n]
    return seg, len(audio)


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
    uploaded = st.file_uploader("Unggah berkas suara (.wav)", type=["wav"], key="wav")
    if uploaded is None:
        st.info(f"Unggah berkas WAV (sampling rate {cfg['sr'] / 1000:g} kHz) untuk memulai klasifikasi.")
        return

    ok, msg, data, info = validate_wav(uploaded)
    if not ok:
        st.error(f"Berkas tidak valid: {msg}")
        return
    if info.samplerate != cfg["sr"]:
        st.error(f"Sampling rate berkas {info.samplerate} Hz, sedangkan model dilatih pada "
                 f"{cfg['sr']} Hz. Gunakan rekaman dengan sampling rate yang sama.")
        return

    dur_ms = info.frames / info.samplerate * 1000
    st.audio(data, format="audio/wav")
    st.caption(f"✅ {uploaded.name} · {info.frames} sampel · {dur_ms:.2f} ms")

    try:
        with st.spinner("Memproses sinyal dan melakukan klasifikasi ..."):
            seg, n_total = load_segment(data, cfg)
            seq, S_db, D_db = segment_to_sequence(seg, cfg)
            classes, proba = predict(model, seq, cfg["class_names"])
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
    if n_total > cfg["seg_len"]:
        st.caption(f"Berkas lebih panjang dari {cfg['seg_len']} sampel; sesuai training, "
                   f"hanya {cfg['seg_len']} sampel pertama yang dianalisis.")

    tab1, tab2, tab3 = st.tabs(["📊 Probabilitas", "🔬 Visualisasi sinyal", "ℹ️ Info model"])
    with tab1:
        st.pyplot(plot_proba(classes, proba))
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
    with tab3:
        st.json({k: v for k, v in meta.items()})

    out = pd.DataFrame([{
        "waktu": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "berkas": uploaded.name,
        "tanaman": tanaman,
        "kelas_prediksi": classes[idx],
        "probabilitas": round(float(proba[idx]), 6),
        **{f"prob_{c}": round(float(p), 6) for c, p in zip(classes, proba)},
        "sampling_rate": cfg["sr"],
        "sampel_dianalisis": cfg["seg_len"],
        "durasi_ms": round(cfg["seg_len"] / cfg["sr"] * 1000, 4),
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
