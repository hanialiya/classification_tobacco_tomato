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
from PIL import Image
from pathlib import Path

# ----------------------------------------------------------------------------
# KONFIGURASI
# ----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent

MODEL_PATHS = {
    "Tomat": BASE_DIR / "resnet50_plant_model2.pth",
    "Tembakau": BASE_DIR / "resnet50_plant_model_tobacco.pth"
}
MAX_SIZE_MB = 200      # batas ukuran berkas
IMG_SIZE = 224         # ukuran tiap channel masukan ResNet-50
WAVELET = "db4"        # wavelet DWT
DWT_LEVEL = 5          # level dekomposisi DWT
SNR_OPTIONS = ["Tanpa noise (asli)", 30, 25, 20, 15, 10, 5, 0, -5, -10, -15, -20, "Kustom"]


# ----------------------------------------------------------------------------
# 1. VALIDASI BERKAS
# ----------------------------------------------------------------------------
def validate_wav(uploaded):
    """Return (valid, pesan, data)."""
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
    return True, f"Berkas valid. Durasi audio: {duration:.2f} detik.", data


# ----------------------------------------------------------------------------
# 2. PREPROCESSING SINYAL
# ----------------------------------------------------------------------------
def add_noise(y, snr_db, seed=42):
    """Tambahkan white Gaussian noise pada SNR (dB) tertentu."""
    rng = np.random.default_rng(seed)
    p_sig = np.mean(y ** 2)
    p_noise = p_sig / (10 ** (snr_db / 10.0))
    return (y + rng.normal(0.0, np.sqrt(p_noise), size=y.shape)).astype("float32")


def preprocess_signal(data, target_sr, snr_db=None):
    """Mono -> resampling -> hapus DC -> (opsional noise SNR) -> normalisasi amplitudo."""
    y, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=False)

    if y.ndim > 1:                      # stereo -> mono
        y = y.mean(axis=1)

    if sr != target_sr:                 # penyesuaian sampling rate
        y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)

    if len(y) == 0:
        raise ValueError("Audio tidak memiliki sampel.")

    y = y - np.mean(y)                  # hilangkan komponen DC
    if np.max(np.abs(y)) < 1e-6:
        raise ValueError("Sinyal hampir senyap (amplitudo ~ 0).")

    if snr_db is not None:              # simulasi tingkat SNR
        y = add_noise(y, snr_db)

    y = y / np.max(np.abs(y))           # normalisasi amplitudo ke [-1, 1]
    return y.astype("float32"), target_sr


# ----------------------------------------------------------------------------
# 3. EKSTRAKSI FITUR: STFT dan DWT (paralel) -> 2 channel
# ----------------------------------------------------------------------------
def _resize2d(a, size=IMG_SIZE):
    im = Image.fromarray(a.astype("float32"), mode="F")
    return np.asarray(im.resize((size, size), Image.BILINEAR), dtype="float32")


def _minmax(a):
    return (a - a.min()) / (a.max() - a.min() + 1e-9)


def _zscore(a):
    return (a - a.mean()) / (a.std() + 1e-9)


def compute_stft(y, n_fft, hop):
    S = librosa.stft(y, n_fft=n_fft, hop_length=hop, window="hann")
    return librosa.amplitude_to_db(np.abs(S), ref=np.max)   # (freq, waktu) dB


def _fit_length(a, n):
    """Ubah panjang vektor ke n (rata-rata per blok bila lebih panjang, interpolasi bila lebih pendek)."""
    if len(a) >= n:
        return np.array([c.mean() for c in np.array_split(a, n)], dtype="float32")
    return np.interp(np.linspace(0, len(a) - 1, n), np.arange(len(a)), a).astype("float32")


def compute_dwt(y, wavelet=WAVELET, level=DWT_LEVEL):
    """DWT 1D multi-level pada sinyal. Return (daftar koefisien, matriks 2D band x waktu)."""
    max_level = pywt.dwt_max_level(len(y), pywt.Wavelet(wavelet).dec_len)
    used = max(1, min(level, max_level))
    coeffs = pywt.wavedec(y, wavelet=wavelet, level=used)    # [cA_L, cD_L, ..., cD_1]
    mat = np.stack([_fit_length(np.abs(c), IMG_SIZE) for c in coeffs], axis=0)  # (band, 224)
    return coeffs, mat, used


def build_input_tensor(S_db, dwt_mat):
    """Normalisasi (min-max) -> resize 224x224 -> standardisasi (z-score) -> 2 channel."""
    ch_stft = _zscore(_resize2d(_minmax(np.flipud(S_db))))
    ch_dwt = _zscore(_resize2d(_minmax(dwt_mat)))
    x = np.stack([ch_stft, ch_dwt], axis=0).astype("float32")   # (2, 224, 224)
    return x, ch_stft, ch_dwt


# ----------------------------------------------------------------------------
# 4. MODEL RESNET-50 (.pth)
# ----------------------------------------------------------------------------
def _build_from_state_dict(sd):
    """Jika .pth hanya berisi state_dict: ResNet-50 dengan masukan 2 channel."""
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


@st.cache_resource(show_spinner="Memuat model ResNet-50 ...")
def load_model(source):
    """source: path (str) atau isi berkas (bytes)."""
    src = io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else source
    obj = torch.load(src, map_location=torch.device("cpu"), weights_only=False)
    if isinstance(obj, dict):
        obj = _build_from_state_dict(obj)
    obj.eval()
    return obj


def predict(model, x, class_names):
    """x: (2, 224, 224) -> (daftar kelas, probabilitas)."""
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
def plot_waveform(y, sr):
    fig, ax = plt.subplots(figsize=(7, 2.4))
    ax.plot(np.arange(len(y)) / sr, y, lw=0.6)
    ax.set_xlabel("Waktu (s)")
    ax.set_ylabel("Amplitudo")
    ax.set_title("Waveform (setelah preprocessing)")
    ax.margins(x=0)
    fig.tight_layout()
    return fig


def plot_spectrogram(S_db, sr, hop):
    fig, ax = plt.subplots(figsize=(7, 3.2))
    img = librosa.display.specshow(S_db, sr=sr, hop_length=hop, x_axis="time",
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
    ax.set_title(f"Representasi koefisien DWT ({WAVELET}, level {used_level})")
    fig.colorbar(im, ax=ax, label="|koefisien|")
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------
# ANTARMUKA
# ----------------------------------------------------------------------------
def main():
    st.set_page_config(page_title="Klasifikasi Suara Tanaman", page_icon="🌿", layout="wide")
    st.title("Klasifikasi Suara Tanaman: Tomat dan Tembakau")
    st.caption("Pilih tanaman → (SNR) → unggah WAV → validasi → preprocessing → STFT + DWT → ResNet-50 → hasil dan CSV")

    # ---------------- Sidebar ----------------
    with st.sidebar:
        st.header("Pengaturan")
        tanaman = st.radio("Jenis tanaman / model", list(MODEL_PATHS), horizontal=True)
        snr_choice = st.selectbox(
            "Tingkat SNR (dB)", SNR_OPTIONS,
            format_func=lambda v: f"{v} dB" if isinstance(v, (int, float)) else v,
            help="Noise Gaussian ditambahkan pada sinyal bila SNR dipilih.",
        )
        if snr_choice == SNR_OPTIONS[0]:
            snr_db = None
        elif snr_choice == "Kustom":
            snr_db = float(st.number_input("SNR kustom (dB)", min_value=-40.0, max_value=60.0,
                                           value=10.0, step=1.0))
        else:
            snr_db = float(snr_choice)

        up_model = st.file_uploader(
            f"Model {tanaman} (.pth) - opsional",
            type=["pth", "pt"],
            help="Jika kosong, dipakai: " + str(MODEL_PATHS[tanaman])
        )
        class_txt = st.text_input("Nama kelas (pisahkan koma, sesuai urutan training)", "",
                                  help="Contoh: Kering,Normal,Terpotong")
        class_names = [c.strip() for c in class_txt.split(",") if c.strip()]

        st.subheader("Preprocessing")
        target_sr = st.selectbox("Sampling rate (Hz)", [16000, 22050, 44100], index=1)
        st.subheader("STFT")
        n_fft = st.selectbox("n_fft", [512, 1024, 2048], index=1)
        hop = st.selectbox("hop_length", [128, 256, 512], index=2)
        st.subheader("DWT")
        st.write(f"Wavelet **{WAVELET}**, **{DWT_LEVEL}** level (tetap)")
        st.info("Gunakan parameter yang SAMA dengan saat model dilatih.")

    # ---------------- Unggah & validasi ----------------
    st.subheader("1. Unggah berkas WAV")
    uploaded = st.file_uploader("Pilih berkas .wav", type=None, key="wav")
    if uploaded is None:
        st.info("Silakan unggah berkas WAV untuk memulai.")
        return

    ok, msg, data = validate_wav(uploaded)
    if not ok:
        st.error(f"Berkas tidak valid: {msg}")
        st.warning("Silakan unggah ulang berkas WAV yang benar.")
        return
    st.success(msg)
    st.audio(data, format="audio/wav")

    # ---------------- Muat model ----------------
    try:
        if up_model is not None:
            model = load_model(up_model.getvalue())
        elif os.path.exists(MODEL_PATHS[tanaman]):
            model = load_model(MODEL_PATHS[tanaman])
        else:
            st.error(f"Model {tanaman} tidak ditemukan. Unggah di sidebar atau simpan di "
                     f"`{MODEL_PATHS[tanaman]}`.")
            return
    except Exception as e:
        st.error(f"Gagal memuat model: {e}")
        return

    if not st.button("Proses dan prediksi", type="primary"):
        return

    try:
        with st.spinner("Preprocessing sinyal ..."):
            y, sr = preprocess_signal(data, target_sr, snr_db)
            duration_used = len(y) / sr

        with st.spinner("Ekstraksi fitur STFT dan DWT ..."):
            S_db = compute_stft(y, n_fft, hop)                       # cabang STFT
            _, dwt_mat, used_level = compute_dwt(y)                  # cabang DWT
            x, ch_stft, ch_dwt = build_input_tensor(S_db, dwt_mat)   # 2 channel

        with st.spinner("Klasifikasi dengan ResNet-50 ..."):
            classes, proba = predict(model, x, class_names)
    except Exception as e:
        st.error(f"Terjadi kesalahan saat pemrosesan: {e}")
        return

    # ---------------- Hasil ----------------
    idx = int(np.argmax(proba))
    st.subheader("2. Hasil prediksi")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Tanaman", tanaman)
    c2.metric("SNR", "Asli" if snr_db is None else f"{snr_db:g} dB")
    c3.metric("Kelas prediksi", classes[idx])
    c4.metric("Probabilitas", f"{proba[idx] * 100:.2f}%")

    df_proba = pd.DataFrame({"Kelas": classes, "Probabilitas": proba}).sort_values(
        "Probabilitas", ascending=False).reset_index(drop=True)
    st.markdown("**Probabilitas per kelas**")
    l, r = st.columns(2)
    l.bar_chart(df_proba.set_index("Kelas"))
    r.dataframe(df_proba.style.format({"Probabilitas": "{:.4f}"}), use_container_width=True)

    # ---------------- Visualisasi ----------------
    st.subheader("3. Visualisasi sinyal dan fitur")
    v1, v2 = st.columns(2)
    v1.pyplot(plot_waveform(y, sr))
    v2.pyplot(plot_spectrogram(S_db, sr, hop))
    v3, v4 = st.columns(2)
    v3.pyplot(plot_dwt(dwt_mat, used_level))
    with v4:
        st.markdown("**Masukan model: channel 1 (STFT) dan channel 2 (DWT), 224×224**")
        st.image([_minmax(ch_stft), _minmax(ch_dwt)], caption=["Channel 1: STFT", "Channel 2: DWT"],
                 use_container_width=True, clamp=True)

    # ---------------- Unduh CSV ----------------
    out = pd.DataFrame([{
        "waktu": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "berkas": uploaded.name,
        "tanaman": tanaman,
        "snr_db": "asli" if snr_db is None else snr_db,
        "kelas_prediksi": classes[idx],
        "probabilitas": round(float(proba[idx]), 6),
        **{f"prob_{c}": round(float(p), 6) for c, p in zip(classes, proba)},
        "sampling_rate": sr, "durasi_s": round(float(duration_used), 4),
        "n_fft": n_fft, "hop_length": hop,
        "wavelet": WAVELET, "level_dwt": used_level,
    }])
    st.download_button("Unduh hasil (CSV)", out.to_csv(index=False).encode("utf-8"),
                       file_name=f"hasil_{tanaman.lower()}_{os.path.splitext(uploaded.name)[0]}.csv",
                       mime="text/csv")


if __name__ == "__main__":
    main()
