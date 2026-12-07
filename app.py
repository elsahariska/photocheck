
import streamlit as st
import cv2
import numpy as np
from PIL import Image, ImageOps


# ==========================================
# KONFIGURASI WEBSITE
# ==========================================

st.set_page_config(
    page_title="PhotoCheck",
    page_icon="📷",
    layout="wide"
)

st.markdown("""
<style>
    .block-container {
        max-width: 1000px;
        padding-top: 2rem;
    }

    h1 {
        text-align: center;
        color: #2563EB;
    }
</style>
""", unsafe_allow_html=True)


# ==========================================
# COMPUTER VISION
# ==========================================

def analyze(rgb):

    h, w = rgb.shape[:2]

    # Normalisasi ukuran gambar
    scale = 800 / max(h, w)

    img = cv2.resize(
        rgb,
        (
            max(1, round(w * scale)),
            max(1, round(h * scale))
        ),
        interpolation=(
            cv2.INTER_AREA if scale < 1
            else cv2.INTER_LINEAR
        )
    )

    # Konversi grayscale
    gray = cv2.cvtColor(
        img, cv2.COLOR_RGB2GRAY
    )

    # Analisis ketajaman
    sharpness = float(
        cv2.Laplacian(
            gray, cv2.CV_64F
        ).var()
    )

    # Analisis pencahayaan
    brightness = float(gray.mean())

    dark = float(
        np.mean(gray <= 40)
    ) * 100

    bright = float(
        np.mean(gray >= 235)
    ) * 100

    contrast = float(gray.std())

    issues = []

    # Deteksi foto gelap
    if brightness < 65 or dark >= 60:
        issues.append("Terlalu gelap")

    # Deteksi foto terang
    if brightness > 205 or bright >= 60:
        issues.append("Terlalu terang")

    # Hindari kesimpulan blur saat pencahayaan
    # atau tekstur gambar tidak memadai
    uncertain = (
        bool(issues)
        or contrast < 15
        or min(h, w) < 100
    )

    # Deteksi indikasi blur
    if not uncertain and sharpness < 100:
        issues.append("Terindikasi buram")

    # Visualisasi hasil
    result = img.copy()

    H, W = gray.shape

    regions = 0

    # Analisis lokal menggunakan grid 4 x 4
    for y in range(4):
        for x in range(4):

            x1 = x * W // 4
            x2 = (x + 1) * W // 4

            y1 = y * H // 4
            y2 = (y + 1) * H // 4

            tile = gray[y1:y2, x1:x2]

            if not tile.size:
                continue

            # Area sangat gelap
            if np.mean(tile <= 40) >= 0.8:
                color = (255, 150, 0)

            # Area sangat terang
            elif np.mean(tile >= 235) >= 0.8:
                color = (220, 50, 50)

            else:
                continue

            cv2.rectangle(
                result,
                (x1, y1),
                (x2 - 1, y2 - 1),
                color,
                2
            )

            regions += 1

    # Tandai indikasi blur secara global
    if "Terindikasi buram" in issues:

        cv2.rectangle(
            result,
            (0, 0),
            (W - 1, H - 1),
            (255, 200, 0),
            4
        )

    return (
        result,
        issues,
        sharpness,
        brightness,
        dark,
        bright,
        regions,
        uncertain
    )


# ==========================================
# HALAMAN UTAMA
# ==========================================

st.title("📷 PhotoCheck")

st.markdown(
    "<p style='text-align:center;'>"
    "Deteksi kualitas foto secara otomatis "
    "menggunakan Computer Vision."
    "</p>",
    unsafe_allow_html=True
)

st.divider()

uploaded_file = st.file_uploader(
    "Upload foto yang ingin diperiksa",
    type=["jpg", "jpeg", "png"]
)


# ==========================================
# PEMROSESAN GAMBAR
# ==========================================

if uploaded_file is not None:

    try:
        image = ImageOps.exif_transpose(
            Image.open(uploaded_file)
        ).convert("RGB")

        rgb = np.array(image)

    except Exception:
        st.error("File gambar tidak dapat dibaca.")
        st.stop()

    (
        result,
        issues,
        sharpness,
        brightness,
        dark,
        bright,
        regions,
        uncertain
    ) = analyze(rgb)

    # Gambar asli dan hasil deteksi
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Gambar Asli")
        st.image(image, use_container_width=True)

    with col2:
        st.subheader("Hasil Deteksi")
        st.image(result, use_container_width=True)

    st.caption(
        "Kotak oranye: area sangat gelap. "
        "Kotak merah: area sangat terang. "
        "Bingkai kuning: indikasi foto buram."
    )

    st.divider()

    # ======================================
    # HASIL ANALISIS
    # ======================================

    st.subheader("Hasil Analisis")

    if issues:

        for issue in issues:
            st.warning(issue)

    elif uncertain:
        st.info(
            "Ketajaman belum dapat dinilai "
            "secara meyakinkan."
        )

    else:
        st.success(
            "Tidak ditemukan masalah kualitas "
            "utama berdasarkan metode ini."
        )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Ketajaman",
        f"{sharpness:.2f}"
    )

    col2.metric(
        "Kecerahan",
        f"{brightness:.2f}/255"
    )

    col3.metric(
        "Jumlah indikasi masalah utama",
        len(issues)
    )

    st.table({
        "Parameter": [
            "Ketajaman",
            "Pencahayaan",
            "Area piksel gelap",
            "Area piksel terang",
            "Area lokal yang ditandai"
        ],
        "Hasil": [
            (
                "Belum pasti" if uncertain
                else "Rendah" if sharpness < 100
                else "Memadai"
            ),
            (
                "Terlalu gelap"
                if "Terlalu gelap" in issues
                else "Terlalu terang"
                if "Terlalu terang" in issues
                else "Memadai"
            ),
            f"{dark:.2f}%",
            f"{bright:.2f}%",
            f"{regions} area"
        ]
    })

    # ======================================
    # SARAN PERBAIKAN
    # ======================================

    st.subheader("Saran Perbaikan")

    if "Terindikasi buram" in issues:

        st.write(
            "- Stabilkan kamera dan pastikan "
            "objek berada dalam fokus."
        )

    if "Terlalu gelap" in issues:

        st.write(
            "- Tambahkan pencahayaan atau "
            "naikkan exposure kamera."
        )

    if "Terlalu terang" in issues:

        st.write(
            "- Kurangi exposure dan hindari "
            "pencahayaan langsung berlebihan."
        )

    if uncertain:

        st.write(
            "- Periksa fokus menggunakan foto "
            "dengan pencahayaan dan tekstur "
            "yang lebih jelas."
        )

    if not issues and not uncertain:

        st.write(
            "Foto dapat dipertimbangkan untuk "
            "digunakan sesuai kebutuhan."
        )

    st.caption(
        "Hasil bersifat indikatif. Foto malam, "
        "latar polos, dan blur artistik dapat "
        "memengaruhi hasil analisis."
    )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown(
    "<p style='text-align:center; color:gray;'>"
    "PhotoCheck | Computer Vision Project"
    "</p>",
    unsafe_allow_html=True
)
