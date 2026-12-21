import streamlit as st
import pandas as pd
import joblib
import os

st.set_page_config(
    page_title="Prediksi Status Mahasiswa Jaya Jaya Institut",
    layout="wide"
)

MODEL_PATH = "best_model.pkl"

st.title("Prediksi Status Mahasiswa Jaya Jaya Institut")


@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"File {MODEL_PATH} tidak ditemukan. Letakkan file model "
            "di folder yang sama dengan app_prediksi_mahasiswa.py."
        )
    return joblib.load(MODEL_PATH)

try:
    model = load_model()
except Exception as e:
    st.error(f"Gagal memuat model: {e}")
    st.stop()

# Label kategori untuk tampilan pengguna.
# Nilai yang dikirim ke model tetap menggunakan nilai asli saat training.
application_mode_labels = {
    "1st phase - general contingent": "Tahap 1 - jalur umum",
    "2nd phase - general contingent": "Tahap 2 - jalur umum",
    "3rd phase - general contingent": "Tahap 3 - jalur umum",
    "Change of course": "Pindah program studi",
    "Change of institution/course": "Pindah institusi/program studi",
    "Change of institution/course (International)": "Pindah institusi/program studi (internasional)",
    "Different Plan": "Rencana studi berbeda",
    "Holders of other higher courses": "Pemegang kualifikasi pendidikan tinggi lainnya",
    "International student (bachelor)": "Mahasiswa internasional (sarjana)",
    "Ordinance No. 612/93": "Ketentuan khusus No. 612/93",
    "Ordinance No. 854-B/99": "Ketentuan khusus No. 854-B/99",
    "Other Institution": "Institusi lain",
    "Over 23 years old": "Usia di atas 23 tahun",
    "Short cycle diploma holders": "Pemegang diploma program singkat",
    "Special contingent (Azores Island)": "Jalur khusus (Azores)",
    "Special contingent (Madeira Island)": "Jalur khusus (Madeira)",
    "Technological specialization diploma holders": "Pemegang diploma spesialisasi teknologi",
    "Transfer": "Jalur transfer"
}

qualification_labels = {
    1: "Pendidikan menengah (kelas 12 atau setara)",
    2: "Pendidikan tinggi - gelar sarjana",
    3: "Pendidikan tinggi - gelar tingkat lanjut",
    4: "Pendidikan tinggi - magister",
    5: "Pendidikan tinggi - doktor",
    6: "Pernah menempuh pendidikan tinggi",
    9: "Kelas 12 belum selesai",
    10: "Kelas 11 belum selesai",
    11: "Kelas 7 (sistem lama)",
    12: "Pendidikan lain - kelas 11",
    14: "Kelas 10",
    18: "Kursus perdagangan umum",
    19: "Pendidikan dasar siklus 3",
    20: "Pendidikan/kualifikasi lainnya",
    22: "Kursus teknis-profesional",
    25: "Pendidikan/kualifikasi lainnya",
    26: "Kelas 7",
    27: "Siklus 2 pendidikan menengah umum",
    29: "Kelas 9 belum selesai",
    30: "Kelas 8",
    31: "Pendidikan/kualifikasi lainnya",
    34: "Tidak diketahui",
    35: "Tidak dapat membaca atau menulis",
    36: "Dapat membaca tanpa menyelesaikan kelas 4",
    37: "Pendidikan dasar siklus 1",
    38: "Pendidikan dasar siklus 2",
    39: "Kursus spesialisasi teknologi",
    40: "Pendidikan tinggi - sarjana (siklus 1)",
    41: "Kursus pendidikan tinggi spesialis",
    42: "Kursus teknis-profesional tingkat tinggi",
    43: "Pendidikan tinggi - magister (siklus 2)",
    44: "Pendidikan tinggi - doktor (siklus 3)"
}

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

# Ambil kategori persis dari OneHotEncoder yang tersimpan di pipeline.
preprocessor = model.named_steps["preprocessor"]
nominal_transformer = preprocessor.named_transformers_["nom"]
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

# Nilai awal numerik mengikuti rata-rata scaler saat training.
numeric_columns = list(preprocessor.transformers_[0][2])
numeric_scaler = preprocessor.named_transformers_["num"]
numeric_defaults = dict(zip(numeric_columns, numeric_scaler.mean_))

def category_label(column, value):
    if column == "Application_mode":
        return application_mode_labels.get(str(value), str(value))
    if column in ["Mothers_qualification", "Fathers_qualification"]:
        return qualification_labels.get(int(value), "Kategori pendidikan lainnya")
    if column == "Mothers_occupation":
        return occupation_labels.get(int(value), "Kategori pekerjaan lainnya")
    if column == "Tuition_fees_up_to_date":
        return "Sudah membayar / tepat waktu" if value == "Yes" else "Belum membayar / tidak tepat waktu"
    if column == "Scholarship_holder":
        return "Penerima beasiswa" if value == "Yes" else "Bukan penerima beasiswa"
    return str(value)

st.info(
    "Isi data sesuai kondisi mahasiswa. Pilihan kategori ditampilkan dengan label."
)

with st.form("prediction_form"):
    st.subheader("1. Aktivitas akademik")

    numeric_labels = {
        "Curricular_units_1st_sem_enrolled": "Jumlah mata kuliah diambil - semester 1",
        "Curricular_units_1st_sem_evaluations": "Jumlah evaluasi - semester 1",
        "Curricular_units_1st_sem_approved": "Jumlah mata kuliah lulus - semester 1",
        "Curricular_units_2nd_sem_credited": "Jumlah SKS/mata kuliah dikreditkan - semester 2",
        "Curricular_units_2nd_sem_enrolled": "Jumlah mata kuliah diambil - semester 2",
        "Curricular_units_2nd_sem_evaluations": "Jumlah evaluasi - semester 2",
        "Curricular_units_2nd_sem_approved": "Jumlah mata kuliah lulus - semester 2",
        "Curricular_units_2nd_sem_grade": "Nilai rata-rata - semester 2"
    }

    numeric_values = {}
    cols = st.columns(2)
    for i, col_name in enumerate(numeric_columns):
        label = numeric_labels.get(col_name, col_name.replace("_", " "))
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
            else:
                numeric_values[col_name] = st.number_input(
                    label,
                    min_value=0,
                    max_value=50,
                    value=max(0, min(50, int(round(default)))),
                    step=1,
                    key=col_name
                )

    st.subheader("2. Informasi pendaftaran dan program studi")
    cat_values = {}
    cols = st.columns(2)

    for i, col_name in enumerate([
        "Application_mode",
        "Course"
    ]):
        options = category_lookup[col_name]
        with cols[i % 2]:
            cat_values[col_name] = st.selectbox(
                "Metode pendaftaran" if col_name == "Application_mode" else "Program studi",
                options=options,
                format_func=lambda x, c=col_name: category_label(c, x),
                key=col_name
            )

    st.subheader("3. Informasi keluarga")
    family_columns = [
        "Mothers_qualification",
        "Fathers_qualification",
        "Mothers_occupation"
    ]
    cols = st.columns(2)

    family_labels = {
        "Mothers_qualification": "Pendidikan ibu",
        "Fathers_qualification": "Pendidikan ayah",
        "Mothers_occupation": "Pekerjaan ibu"
    }

    for i, col_name in enumerate(family_columns):
        options = category_lookup[col_name]
        with cols[i % 2]:
            cat_values[col_name] = st.selectbox(
                family_labels[col_name],
                options=options,
                format_func=lambda x, c=col_name: category_label(c, x),
                key=col_name
            )

    st.subheader("4. Informasi pembayaran dan beasiswa")
    for col_name, label in [
        ("Tuition_fees_up_to_date", "Status pembayaran biaya kuliah"),
        ("Scholarship_holder", "Status beasiswa")
    ]:
        options = category_lookup[col_name]
        cat_values[col_name] = st.selectbox(
            label,
            options=options,
            format_func=lambda x, c=col_name: category_label(c, x),
            key=col_name
        )

    submitted = st.form_submit_button(
        "Prediksi Status Mahasiswa",
        use_container_width=True
    )

if submitted:
    input_data = {**numeric_values, **cat_values}
    # Susun kolom sesuai urutan fitur saat model dilatih.
    input_df = pd.DataFrame(
        [[input_data[col] for col in model.feature_names_in_]],
        columns=model.feature_names_in_
    )

    prediction = model.predict(input_df)[0]

    st.subheader("Hasil Prediksi")
    if prediction == "Dropout":
        st.error(f"Prediksi status mahasiswa: **{prediction}**")
    elif prediction == "Enrolled":
        st.warning(f"Prediksi status mahasiswa: **{prediction}**")
    else:
        st.success(f"Prediksi status mahasiswa: **{prediction}**")

    # Random Forest mendukung probabilitas prediksi.
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(input_df)[0]
        probability_df = pd.DataFrame({
            "Status": model.classes_,
            "Probabilitas": probabilities
        }).sort_values("Probabilitas", ascending=False)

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

st.caption(
    "Catatan: Hasil prediksi merupakan estimasi model machine learning"
)
