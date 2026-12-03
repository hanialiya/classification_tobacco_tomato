import io
import os
from datetime import datetime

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
from pathlib import Path
from PIL import Image

# ----------------------------------------------------------------------------
# KONFIGURASI (tetap, sesuai saat model dilatih)
# ----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent

MODEL_PATHS = {
    "Tomat": BASE_DIR / "resnet50_plant_model2.pth",
    "Tembakau": BASE_DIR / "resnet50_plant_model_tobacco.pth",
}

MAX_SIZE_MB = 200

# Isi sesuai urutan kelas saat training. Jika kosong -> "Kelas 0", "Kelas 1", ...
CLASS_NAMES = {
    "Tomat": [],        # contoh: ["Kering", "Normal", "Terpotong"]
    "Tembakau": [],     # contoh: ["Kering", "Normal", "Terpotong"]
}

PLANT_ICON = {"Tomat": "🍅", "Tembakau": "🍃"}

MAX_SIZE_MB = 200
IMG_SIZE = 224
WAVELET = "db4"
DWT_LEVEL = 5
TARGET_SR = 22050
N_FFT = 1024
HOP = 512


# ----------------------------------------------------------------------------
# 1. VALIDASI BERKAS
# ----------------------------------------------------------------------------
def validate_wav(uploaded):
    if uploaded is None:
        return False, "Belum ada berkas yang diunggah.", None
    if not uploaded.name.lower().endswith(".wav"):
        return False, "Format berkas harus .wav.", None

    data = uploaded.getvalue()
    if len(data) == 0:
        return False, "Berkas kosong.", None
    if len(data) > MAX_SIZE_MB * 1024 * 1024:
        return False, f"Ukuran berkas melebihi {MAX_SIZE_MB} MB.", None
    if not (data[:4] == b"RIFF" and data[8:12] == b"WAVE"):
        return False, "Header berkas bukan WAV yang valid (RIFF/WAVE).", None

    try:
        info = sf.info(io.BytesIO(data))
    except Exception as e:
        return False, f"Berkas WAV tidak dapat dibaca / korup ({e}).", None

    if info.samplerate <= 0 or info.frames <= 0:
        return False, "Berkas WAV tidak memiliki durasi atau sampling rate yang valid.", None

    duration = info.frames / float(info.samplerate)
    return True, f"Durasi audio {duration:.2f} detik", data


# ----------------------------------------------------------------------------
# 2. PREPROCESSING SINYAL
# ----------------------------------------------------------------------------
def preprocess_signal(data, target_sr=TARGET_SR):
    y, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != target_sr:
        y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)
    if len(y) == 0:
        raise ValueError("Audio tidak memiliki sampel.")
    y = y - np.mean(y)
    if np.max(np.abs(y)) < 1e-6:
        raise ValueError("Sinyal hampir senyap (amplitudo ~ 0).")
    y = y / np.max(np.abs(y))
    return y.astype("float32"), target_sr


# ----------------------------------------------------------------------------
# 3. EKSTRAKSI FITUR: STFT dan DWT -> 2 channel
# ----------------------------------------------------------------------------
def _resize2d(a, size=IMG_SIZE):
    im = Image.fromarray(a.astype("float32"), mode="F")
    return np.asarray(im.resize((size, size), Image.BILINEAR), dtype="float32")


def _minmax(a):
    return (a - a.min()) / (a.max() - a.min() + 1e-9)


def _zscore(a):
    return (a - a.mean()) / (a.std() + 1e-9)


def compute_stft(y, n_fft=N_FFT, hop=HOP):
    S = librosa.stft(y, n_fft=n_fft, hop_length=hop, window="hann")
    return librosa.amplitude_to_db(np.abs(S), ref=np.max)


def _fit_length(a, n):
    if len(a) >= n:
        return np.array([c.mean() for c in np.array_split(a, n)], dtype="float32")
    return np.interp(np.linspace(0, len(a) - 1, n), np.arange(len(a)), a).astype("float32")


def compute_dwt(y, wavelet=WAVELET, level=DWT_LEVEL):
    max_level = pywt.dwt_max_level(len(y), pywt.Wavelet(wavelet).dec_len)
    used = max(1, min(level, max_level))
    coeffs = pywt.wavedec(y, wavelet=wavelet, level=used)
    mat = np.stack([_fit_length(np.abs(c), IMG_SIZE) for c in coeffs], axis=0)
    return mat, used


def build_input_tensor(S_db, dwt_mat):
    ch_stft = _zscore(_resize2d(_minmax(np.flipud(S_db))))
    ch_dwt = _zscore(_resize2d(_minmax(dwt_mat)))
    x = np.stack([ch_stft, ch_dwt], axis=0).astype("float32")
    return x, ch_stft, ch_dwt


# ----------------------------------------------------------------------------
# 4. MODEL RESNET-50 (.pth)
# ----------------------------------------------------------------------------
def _build_from_state_dict(sd):
    import torchvision
    if "state_dict" in sd:
        sd = sd["state_dict"]
    in_ch = sd["conv1.weight"].shape[1] if "conv1.weight" in sd else 2
    n_cls = sd["fc.weight"].shape[0] if "fc.weight" in sd else 2
    net = torchvision.models.resnet50(weights=None)
    net.conv1 = torch.nn.Conv2d(in_ch, 64, kernel_size=7, stride=2, padding=3, bias=False)
    net.fc = torch.nn.Linear(2048, n_cls)
    net.load_state_dict(sd)
    return net


@st.cache_resource(show_spinner="Memuat model ...")
def load_model(path):
    obj = torch.load(path, map_location=torch.device("cpu"), weights_only=False)
    if isinstance(obj, dict):
        obj = _build_from_state_dict(obj)
    obj.eval()
    return obj


def predict(model, x, class_names):
    model.eval()
    t = torch.from_numpy(x).unsqueeze(0)
    with torch.no_grad():
        proba = torch.softmax(model(t), dim=1).numpy()[0]
    if not class_names or len(class_names) != len(proba):
        class_names = [f"Kelas {i}" for i in range(len(proba))]
    return class_names, proba


# ----------------------------------------------------------------------------
# VISUALISASI
# ----------------------------------------------------------------------------
ACCENT = "#2e7d32"


def plot_waveform(y, sr):
    fig, ax = plt.subplots(figsize=(7, 2.6))
    ax.plot(np.arange(len(y)) / sr, y, lw=0.6, color=ACCENT)
    ax.set_xlabel("Waktu (s)")
    ax.set_ylabel("Amplitudo")
    ax.set_title("Waveform")
    ax.margins(x=0)
    fig.tight_layout()
    return fig


def plot_spectrogram(S_db, sr):
    fig, ax = plt.subplots(figsize=(7, 3.2))
    img = librosa.display.specshow(S_db, sr=sr, hop_length=HOP, x_axis="time",
                                   y_axis="hz", cmap="viridis", ax=ax)
    fig.colorbar(img, ax=ax, format="%+2.0f dB")
    ax.set_title("Spektrogram STFT")
    fig.tight_layout()
    return fig


def plot_dwt(dwt_mat, used_level):
    fig, ax = plt.subplots(figsize=(7, 3.2))
    im = ax.imshow(dwt_mat, aspect="auto", cmap="viridis", origin="upper")
    labels = [f"cA{used_level}"] + [f"cD{i}" for i in range(used_level, 0, -1)]
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_xlabel("Posisi waktu (dinormalisasi)")
    ax.set_title(f"Koefisien DWT ({WAVELET}, level {used_level})")
    fig.colorbar(im, ax=ax, label="|koefisien|")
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

    # ---- Langkah 1: pilih tanaman ----
    st.markdown('<div class="step">Langkah 1</div>', unsafe_allow_html=True)
    tanaman = st.radio(
        "Pilih jenis tanaman",
        list(MODEL_PATHS),
        format_func=lambda t: f"{PLANT_ICON[t]}  {t}",
        horizontal=True,
    )

    # ---- Langkah 2: unggah berkas ----
    st.markdown('<div class="step" style="margin-top:18px">Langkah 2</div>', unsafe_allow_html=True)
    uploaded = st.file_uploader("Unggah berkas suara (.wav)", type=["wav"], key="wav")
    if uploaded is None:
        st.info("Unggah berkas WAV untuk memulai klasifikasi.")
        return

    ok, msg, data = validate_wav(uploaded)
    if not ok:
        st.error(f"Berkas tidak valid: {msg}")
        return
    st.audio(data, format="audio/wav")
    st.caption(f"✅ {uploaded.name} · {msg}")

    # ---- Muat model & proses otomatis ----
    path = MODEL_PATHS[tanaman]
    if not os.path.exists(path):
        st.error(f"Model {tanaman} tidak ditemukan di `{path}`.")
        return
    try:
        model = load_model(path)
    except Exception as e:
        st.error(f"Gagal memuat model: {e}")
        return

    try:
        with st.spinner("Memproses sinyal dan melakukan klasifikasi ..."):
            y, sr = preprocess_signal(data)
            S_db = compute_stft(y)
            dwt_mat, used_level = compute_dwt(y)
            x, ch_stft, ch_dwt = build_input_tensor(S_db, dwt_mat)
            classes, proba = predict(model, x, CLASS_NAMES.get(tanaman, []))
    except Exception as e:
        st.error(f"Terjadi kesalahan saat pemrosesan: {e}")
        return

    # ---- Langkah 3: hasil ----
    idx = int(np.argmax(proba))
    st.markdown('<div class="step" style="margin-top:18px">Hasil</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="result-card"><div class="label">{PLANT_ICON[tanaman]} {tanaman} · kelas prediksi</div>'
        f'<div class="value">{classes[idx]}</div>'
        f'<div class="conf">Keyakinan {proba[idx] * 100:.2f}%</div></div>',
        unsafe_allow_html=True,
    )

    tab1, tab2 = st.tabs(["📊 Probabilitas", "🔬 Visualisasi sinyal"])
    with tab1:
        st.pyplot(plot_proba(classes, proba))
    with tab2:
        a, b = st.columns(2)
        a.pyplot(plot_waveform(y, sr))
        b.pyplot(plot_spectrogram(S_db, sr))
        c, d = st.columns(2)
        c.pyplot(plot_dwt(dwt_mat, used_level))
        d.image([_minmax(ch_stft), _minmax(ch_dwt)],
                caption=["Masukan channel 1 (STFT)", "Masukan channel 2 (DWT)"],
                use_container_width=True, clamp=True)

    # ---- Unduh CSV (opsional) ----
    out = pd.DataFrame([{
        "waktu": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "berkas": uploaded.name,
        "tanaman": tanaman,
        "kelas_prediksi": classes[idx],
        "probabilitas": round(float(proba[idx]), 6),
        **{f"prob_{c}": round(float(p), 6) for c, p in zip(classes, proba)},
        "sampling_rate": sr,
        "durasi_s": round(float(len(y) / sr), 4),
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
