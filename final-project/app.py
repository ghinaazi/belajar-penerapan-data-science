
import streamlit as st
import pandas as pd
import joblib
import os

st.set_page_config(
    page_title="Prediksi Status Mahasiswa Jaya Jaya Institut",
    layout="wide"
)

st.title("Prediksi Status Mahasiswa Jaya Jaya Institut")


# =========================================================
# MEMUAT MODEL
# =========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "best_model.pkl")


@st.cache_resource
def load_model():
    if not os.path.isfile(MODEL_PATH):
        raise FileNotFoundError(
            f"File best_model.pkl tidak ditemukan di: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


try:
    model = load_model()
except Exception as exc:
    st.error(f"Gagal memuat model: {exc}")
    st.stop()


# =========================================================
# DAFTAR 10 FITUR MODEL
# =========================================================

FEATURES = [
    "Curricular_units_2nd_sem_approved",
    "Curricular_units_1st_sem_approved",
    "Curricular_units_2nd_sem_enrolled",
    "Tuition_fees_up_to_date",
    "Curricular_units_2nd_sem_grade",
    "Course",
    "Curricular_units_1st_sem_enrolled",
    "Unemployment_rate",
    "Curricular_units_1st_sem_grade",
    "Fathers_occupation"
]


# =========================================================
# LABEL PEKERJAAN AYAH
# =========================================================

occupation_labels = {
    0: "Pelajar / tidak bekerja",
    1: "Pimpinan dan pejabat senior",
    2: "Profesional / tenaga ahli",
    3: "Teknisi dan tenaga profesional madya",
    4: "Tenaga administrasi",
    5: "Pekerja jasa dan penjualan",
    6: "Pekerja pertanian dan perikanan terampil",
    7: "Pekerja kerajinan, industri, dan konstruksi",
    8: "Operator mesin dan perakitan",
    9: "Pekerjaan dasar / tidak terampil",
    10: "Angkatan bersenjata",
    90: "Pekerjaan lainnya",
    99: "Tidak diketahui / tidak dinyatakan",
    122: "Pimpinan layanan administrasi dan komersial",
    123: "Pimpinan produksi dan layanan khusus",
    131: "Manajer usaha kecil",
    132: "Manajer usaha kecil bidang perdagangan",
    134: "Manajer usaha kecil bidang jasa lainnya",
    141: "Manajer hotel dan restoran",
    143: "Manajer olahraga dan rekreasi",
    144: "Manajer layanan lainnya",
    151: "Pekerja pertanian terampil berorientasi pasar",
    152: "Pekerja kehutanan dan perikanan berorientasi pasar",
    153: "Petani dan nelayan subsisten",
    171: "Pekerja konstruksi",
    173: "Pekerja listrik dan elektronik",
    175: "Pekerja pengolahan makanan, kayu, dan tekstil",
    191: "Petugas kebersihan dan tenaga bantuan",
    192: "Buruh pertanian, kehutanan, dan perikanan",
    193: "Buruh pertambangan, konstruksi, manufaktur, dan transportasi",
    194: "Asisten persiapan makanan"
}


# =========================================================
# FUNGSI LABEL KATEGORI
# =========================================================

def category_label(column, value):

    if column == "Fathers_occupation":
        return occupation_labels.get(
            int(value),
            "Kategori pekerjaan lainnya"
        )

    if column == "Tuition_fees_up_to_date":
        return (
            "Sudah membayar / tepat waktu"
            if value == "Yes"
            else "Belum membayar / tidak tepat waktu"
        )

    return str(value)


# =========================================================
# MENGAMBIL INFORMASI PREPROCESSING MODEL
# =========================================================

try:
    preprocessor = model.named_steps["preprocessor"]

    nominal_transformer = (
        preprocessor.named_transformers_["nom"]
    )

    nominal_columns = list(
        preprocessor.transformers_[2][2]
    )

    category_lookup = {
        col: list(categories)
        for col, categories in zip(
            nominal_columns,
            nominal_transformer.categories_
        )
    }

    numeric_columns = list(
        preprocessor.transformers_[0][2]
    )

    numeric_scaler = (
        preprocessor.named_transformers_["num"]
    )

    numeric_defaults = dict(
        zip(
            numeric_columns,
            numeric_scaler.mean_
        )
    )

except Exception as exc:
    st.error(
        f"Gagal membaca preprocessing model: {exc}"
    )
    st.stop()


# =========================================================
# MEMASTIKAN FITUR MODEL SESUAI
# =========================================================

model_features = list(model.feature_names_in_)

if (
    len(FEATURES) != 10
    or len(set(FEATURES)) != 10
    or set(model_features) != set(FEATURES)
):
    st.error("Fitur model dan aplikasi tidak sesuai.")

    st.write(
        "Fitur yang tidak ada di aplikasi:",
        list(set(model_features) - set(FEATURES))
    )

    st.write(
        "Fitur tambahan di aplikasi:",
        list(set(FEATURES) - set(model_features))
    )

    st.stop()


# =========================================================
# INFORMASI APLIKASI
# =========================================================

st.info(
    "Isi data sesuai kondisi mahasiswa. "
    "Pilihan kategori ditampilkan dengan label."
)


# =========================================================
# FORM INPUT PREDIKSI
# =========================================================

with st.form("prediction_form"):

    # -----------------------------------------------------
    # 1. AKTIVITAS AKADEMIK
    # -----------------------------------------------------

    st.subheader("1. Aktivitas akademik")

    numeric_labels = {
        "Curricular_units_1st_sem_enrolled":
            "Jumlah mata kuliah diambil - semester 1",

        "Curricular_units_1st_sem_approved":
            "Jumlah mata kuliah lulus - semester 1",

        "Curricular_units_2nd_sem_enrolled":
            "Jumlah mata kuliah diambil - semester 2",

        "Curricular_units_2nd_sem_approved":
            "Jumlah mata kuliah lulus - semester 2",

        "Curricular_units_1st_sem_grade":
            "Nilai rata-rata - semester 1",

        "Curricular_units_2nd_sem_grade":
            "Nilai rata-rata - semester 2",

        "Unemployment_rate":
            "Tingkat pengangguran (%)"
    }

    numeric_values = {}

    cols = st.columns(2)

    for i, col_name in enumerate(numeric_columns):

        label = numeric_labels.get(
            col_name,
            col_name.replace("_", " ")
        )

        default = float(numeric_defaults[col_name])

        with cols[i % 2]:

            if col_name.endswith("_grade"):

                numeric_values[col_name] = st.number_input(
                    label,
                    min_value=0.0,
                    max_value=20.0,
                    value=float(round(default, 2)),
                    step=0.1,
                    key=col_name
                )

            elif col_name == "Unemployment_rate":

                numeric_values[col_name] = st.number_input(
                    label,
                    min_value=0.0,
                    max_value=100.0,
                    value=float(round(default, 2)),
                    step=0.1,
                    key=col_name
                )

            else:

                numeric_values[col_name] = st.number_input(
                    label,
                    min_value=0,
                    max_value=50,
                    value=max(
                        0,
                        min(50, int(round(default)))
                    ),
                    step=1,
                    key=col_name
                )


    # -----------------------------------------------------
    # 2. INFORMASI PROGRAM STUDI
    # -----------------------------------------------------

    st.subheader("2. Informasi program studi")

    cat_values = {}

    col_name = "Course"
    options = category_lookup[col_name]

    cat_values[col_name] = st.selectbox(
        "Program studi",
        options=options,
        format_func=lambda x: category_label(col_name, x),
        key=col_name
    )


    # -----------------------------------------------------
    # 3. INFORMASI KELUARGA
    # -----------------------------------------------------

    st.subheader("3. Informasi keluarga")

    col_name = "Fathers_occupation"
    options = category_lookup[col_name]

    cat_values[col_name] = st.selectbox(
        "Pekerjaan ayah",
        options=options,
        format_func=lambda x: category_label(col_name, x),
        key=col_name
    )


    # -----------------------------------------------------
    # 4. INFORMASI PEMBAYARAN
    # -----------------------------------------------------

    st.subheader("4. Informasi pembayaran")

    col_name = "Tuition_fees_up_to_date"
    options = category_lookup[col_name]

    cat_values[col_name] = st.selectbox(
        "Status pembayaran biaya kuliah",
        options=options,
        format_func=lambda x: category_label(col_name, x),
        key=col_name
    )


    # -----------------------------------------------------
    # TOMBOL PREDIKSI
    # -----------------------------------------------------

    submitted = st.form_submit_button(
        "Prediksi Status Mahasiswa",
        use_container_width=True
    )


# =========================================================
# PROSES PREDIKSI
# =========================================================

if submitted:

    input_data = {
        **numeric_values,
        **cat_values
    }

    input_df = pd.DataFrame(
        [[input_data[col] for col in model_features]],
        columns=model_features
    )

    try:

        prediction = model.predict(input_df)[0]

        st.subheader("Hasil Prediksi")

        if prediction == "Dropout":

            st.error(
                f"Prediksi status mahasiswa: **{prediction}**"
            )

        elif prediction == "Enrolled":

            st.warning(
                f"Prediksi status mahasiswa: **{prediction}**"
            )

        else:

            st.success(
                f"Prediksi status mahasiswa: **{prediction}**"
            )


        # -------------------------------------------------
        # PROBABILITAS PREDIKSI
        # -------------------------------------------------

        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(input_df)[0]

            probability_df = pd.DataFrame({
                "Status": model.classes_,
                "Probabilitas": probabilities
            }).sort_values(
                "Probabilitas",
                ascending=False
            )

            st.write("Probabilitas prediksi:")

            st.bar_chart(
                probability_df.set_index("Status")["Probabilitas"]
            )

            st.dataframe(
                probability_df.assign(
                    Probabilitas=probability_df["Probabilitas"].map(
                        lambda x: f"{x:.1%}"
                    )
                ),
                hide_index=True,
                use_container_width=True
            )

    except Exception as exc:

        st.error(
            f"Terjadi kesalahan saat melakukan prediksi: {exc}"
        )


st.caption(
    "Catatan: Hasil prediksi merupakan estimasi model machine learning."
)
