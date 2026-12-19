# Proyek Akhir: Menyelesaikan Permasalahan Human Resources di Jaya Jaya Maju

## Business Understanding

Jaya Jaya Maju merupakan perusahaan multinasional yang telah berdiri sejak tahun 2000 dan memiliki lebih dari 1.000 karyawan yang tersebar di berbagai wilayah. Seiring dengan perkembangan perusahaan, pengelolaan sumber daya manusia menjadi salah satu tantangan yang perlu mendapatkan perhatian.

Salah satu permasalahan yang dihadapi perusahaan adalah tingginya tingkat *employee attrition*, yaitu kondisi ketika karyawan memutuskan untuk meninggalkan perusahaan. Tingginya attrition dapat berdampak pada meningkatnya biaya rekrutmen dan pelatihan karyawan baru, terganggunya produktivitas, serta hilangnya sumber daya manusia yang berpengalaman.

Berdasarkan dataset yang diberikan, terdapat 1.470 data karyawan, tetapi hanya 1.058 data yang memiliki informasi *Attrition* secara lengkap. Dari data tersebut, sebanyak 179 karyawan mengalami attrition dan 879 karyawan tidak mengalami attrition. Dengan demikian, attrition rate pada data yang dapat dianalisis mencapai **16,92%**.

Angka tersebut menunjukkan bahwa tingkat karyawan yang meninggalkan perusahaan masih cukup tinggi. Oleh karena itu, diperlukan analisis data untuk mengidentifikasi faktor-faktor yang berkaitan dengan employee attrition serta membangun model machine learning yang dapat membantu memprediksi potensi karyawan yang akan meninggalkan perusahaan.

Hasil analisis selanjutnya disajikan melalui business dashboard agar departemen Human Resources (HR) dapat memantau kondisi karyawan dan memperoleh informasi yang dapat digunakan sebagai dasar pengambilan keputusan.

### Permasalahan Bisnis

Berdasarkan latar belakang tersebut, terdapat beberapa permasalahan bisnis yang akan diselesaikan dalam proyek ini:

1. Tingginya tingkat employee attrition yang mencapai 16,92%, sehingga perusahaan perlu mengidentifikasi faktor-faktor yang berkaitan dengan keputusan karyawan untuk meninggalkan perusahaan.
2. Belum teridentifikasinya karakteristik karyawan yang memiliki kecenderungan attrition lebih tinggi, baik berdasarkan karakteristik pekerjaan maupun kondisi kepuasan karyawan.
3. Belum adanya pendekatan prediktif yang dapat membantu departemen HR mengidentifikasi karyawan yang berpotensi mengalami attrition.
4. Perlunya media visualisasi yang dapat membantu departemen HR memantau berbagai indikator employee attrition secara lebih mudah dan terstruktur.

### Cakupan Proyek

Untuk menyelesaikan permasalahan tersebut, cakupan proyek yang dilakukan meliputi:

1. **Data Understanding**
   - Memahami struktur dan karakteristik dataset employee.
   - Mengidentifikasi tipe data, jumlah data, distribusi variabel, dan missing values.
   - Memahami variabel-variabel yang berpotensi berkaitan dengan employee attrition.

2. **Data Preparation dan Preprocessing**
   - Memeriksa data duplikat dan missing values.
   - Menghapus data yang tidak memiliki label Attrition karena label tersebut merupakan target dalam analisis dan pemodelan.
   - Melakukan transformasi nilai pada beberapa variabel kategorikal dan ordinal agar lebih mudah dipahami.
   - Menghapus kolom yang tidak relevan untuk pemodelan, yaitu EmployeeId, Over18, dan StandardHours.
   - Melakukan encoding pada variabel kategorikal.
   - Melakukan standardisasi pada variabel numerik.
   - Mengatasi ketidakseimbangan kelas pada data training menggunakan metode Synthetic Minority Oversampling Technique (SMOTE).

3. **Exploratory Data Analysis (EDA)**
   - Menganalisis distribusi karyawan berdasarkan status attrition.
   - Menganalisis attrition berdasarkan karakteristik pekerjaan, seperti departemen, jabatan, intensitas perjalanan dinas, dan lembur.
   - Menganalisis hubungan attrition dengan kepuasan lingkungan kerja dan karakteristik lainnya.
   - Mengidentifikasi pola yang dapat menjadi indikasi tingginya employee attrition.

4. **Modeling dan Evaluation**
   - Membangun model klasifikasi menggunakan algoritma Logistic Regression.
   - Melakukan hyperparameter tuning menggunakan GridSearchCV dengan Stratified 5-Fold Cross Validation.
   - Mengevaluasi performa model menggunakan Accuracy, Precision, Recall, F1-Score, dan ROC-AUC.
   - Mengidentifikasi fitur yang memiliki hubungan paling kuat dengan kecenderungan employee attrition berdasarkan koefisien Logistic Regression.
   - Menyimpan model terbaik untuk digunakan dalam proses prediksi karyawan baru.

5. **Business Dashboard**
   - Membuat dashboard untuk memantau jumlah karyawan, jumlah karyawan aktif, jumlah karyawan yang keluar, dan attrition rate.
   - Menampilkan attrition rate berdasarkan berbagai karakteristik karyawan.
   - Menyajikan informasi secara visual agar memudahkan departemen HR dalam mengidentifikasi area yang membutuhkan perhatian.

### Persiapan

**Sumber Data:**

Dataset yang digunakan dalam proyek ini berasal dari Dicoding Academy melalui GitHub:

https://github.com/dicodingacademy/dicoding_dataset/tree/main/employee

Dataset yang digunakan adalah `employee_data.csv`, yang berisi informasi mengenai karakteristik demografis, pekerjaan, tingkat kepuasan, kompensasi, dan status attrition karyawan.

Dataset awal terdiri dari 1.470 baris dan 35 kolom. Namun, terdapat 412 data dengan nilai Attrition yang kosong. Data tersebut dihapus karena status attrition merupakan variabel target yang tidak dapat diimputasi tanpa berpotensi menghasilkan label yang tidak merepresentasikan kondisi sebenarnya.

Setelah proses tersebut, diperoleh 1.058 data yang digunakan dalam analisis dan pemodelan.

**Setup Environment:**

Proyek ini dikerjakan menggunakan Google Colab dengan bahasa pemrograman Python. Beberapa library yang digunakan antara lain:

- Pandas dan NumPy untuk manipulasi dan pengolahan data.
- Matplotlib dan Seaborn untuk visualisasi data.
- Scikit-learn untuk preprocessing, pemodelan, hyperparameter tuning, dan evaluasi model.
- Imbalanced-learn untuk menangani ketidakseimbangan kelas menggunakan SMOTE.
- XGBoost dan SHAP sebagai library pendukung eksplorasi pemodelan dan interpretasi.
- Joblib untuk menyimpan model machine learning dan preprocessing.

Instalasi library yang dibutuhkan dapat dilakukan menggunakan perintah berikut:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn xgboost shap joblib
```

Library yang digunakan kemudian diimpor ke dalam notebook sebelum proses analisis dan pemodelan dilakukan.

## Business Dashboard

Business dashboard yang dibuat diberi nama **Employee Attrition Dashboard (PT Maju Maju Jaya)**. Dashboard ini dirancang untuk membantu departemen Human Resources memantau kondisi employee attrition dan mengidentifikasi karakteristik karyawan yang memiliki tingkat attrition lebih tinggi.

Dashboard menyajikan beberapa indikator utama, yaitu:

1. **Total Karyawan Keseluruhan:** Menampilkan jumlah karyawan yang memiliki data Attrition lengkap, yaitu 1.058 karyawan.
2. **Karyawan Aktif:** Menampilkan jumlah karyawan yang tidak mengalami attrition, yaitu 879 karyawan.
3. **Karyawan Keluar:** Menampilkan jumlah karyawan yang mengalami attrition, yaitu 179 karyawan.
4. **Attrition Rate:** Menampilkan persentase karyawan yang meninggalkan perusahaan, yaitu 16,92%.

Selain indikator utama tersebut, dashboard juga dilengkapi dengan beberapa visualisasi untuk membantu mengidentifikasi faktor-faktor yang berkaitan dengan employee attrition, antara lain:

- **Attrition berdasarkan Status Lembur (Overtime):** Membandingkan tingkat attrition antara karyawan yang melakukan lembur dan yang tidak melakukan lembur. Karyawan yang melakukan lembur memiliki tingkat attrition lebih tinggi.
- **Attrition berdasarkan Intensitas Perjalanan Dinas:** Menampilkan perbandingan attrition berdasarkan frekuensi perjalanan dinas. Karyawan dengan kategori Travel_Frequently menunjukkan tingkat attrition yang lebih tinggi.
- **Attrition berdasarkan Departemen:** Membandingkan tingkat attrition pada departemen Sales, Human Resources, serta Research & Development. Departemen Sales memiliki tingkat attrition tertinggi.
- **Attrition berdasarkan Peran Pekerjaan:** Menampilkan tingkat attrition berdasarkan jabatan karyawan. Sales Representative merupakan salah satu posisi dengan tingkat attrition paling tinggi.
- **Attrition berdasarkan Lama Bekerja:** Menampilkan hubungan antara masa kerja karyawan di perusahaan dengan tingkat attrition.
- **Attrition berdasarkan Bidang Pendidikan:** Membandingkan tingkat attrition berdasarkan latar belakang pendidikan karyawan.
- **Attrition berdasarkan Kepuasan Lingkungan Kerja:** Menampilkan tingkat attrition berdasarkan tingkat kepuasan lingkungan kerja. Karyawan dengan tingkat kepuasan rendah menunjukkan tingkat attrition lebih tinggi.
- **Attrition berdasarkan Lama Bekerja pada Posisi Saat Ini:** Memvisualisasikan tingkat attrition berdasarkan lamanya karyawan menempati posisi pekerjaan saat ini.

Melalui dashboard tersebut, departemen HR dapat memperoleh gambaran mengenai kondisi attrition perusahaan, mengetahui kelompok karyawan yang membutuhkan perhatian lebih, serta menentukan prioritas dalam menyusun strategi retensi karyawan.

## Conclusion

Berdasarkan hasil analisis terhadap 1.058 data karyawan yang memiliki label Attrition lengkap, diperoleh beberapa kesimpulan sebagai berikut:

1. **Tingkat employee attrition masih tergolong tinggi.** Sebanyak 179 karyawan mengalami attrition dari total 1.058 karyawan, sehingga menghasilkan attrition rate sebesar 16,92%. Hal ini menunjukkan perlunya perhatian lebih dari departemen HR untuk meningkatkan retensi karyawan.

2. **Terdapat beberapa karakteristik yang berkaitan dengan tingginya attrition.** Berdasarkan hasil EDA, karyawan yang melakukan lembur (OverTime = Yes), memiliki intensitas perjalanan dinas yang tinggi (Travel_Frequently), bekerja pada departemen Sales, serta memiliki tingkat kepuasan lingkungan kerja yang rendah menunjukkan tingkat attrition yang relatif lebih tinggi.

3. **Model Logistic Regression berhasil dibangun untuk memprediksi employee attrition.** Berdasarkan hasil hyperparameter tuning menggunakan GridSearchCV, diperoleh parameter terbaik dengan nilai C = 10, solver = liblinear, penalty = l2, dan class_weight = None.

4. **Model memperoleh Accuracy sebesar 84,91% dan ROC-AUC sebesar 0,8227.** Hasil tersebut menunjukkan bahwa model memiliki kemampuan klasifikasi yang cukup baik secara keseluruhan dan mampu membedakan karyawan yang mengalami attrition dengan yang tidak mengalami attrition. Namun, nilai Recall untuk kelas attrition masih sebesar 44%, sehingga kemampuan model dalam mendeteksi seluruh karyawan yang benar-benar mengalami attrition masih perlu ditingkatkan.

5. **Beberapa fitur memiliki hubungan yang kuat dengan kecenderungan attrition.** Berdasarkan koefisien Logistic Regression, fitur OverTime_Yes dan BusinessTravel_Travel_Frequently menunjukkan hubungan positif dengan kecenderungan attrition. Sementara itu, TotalWorkingYears, YearsInCurrentRole, dan EnvironmentSatisfaction menunjukkan hubungan negatif. Artinya, peningkatan pengalaman kerja, lama bekerja pada posisi saat ini, serta kepuasan lingkungan kerja berkaitan dengan kecenderungan attrition yang lebih rendah.

6. **Business dashboard dapat membantu proses monitoring employee attrition.** Informasi mengenai jumlah karyawan, attrition rate, serta karakteristik karyawan berdasarkan berbagai faktor pekerjaan dan kepuasan dapat digunakan departemen HR untuk menentukan area yang membutuhkan perhatian lebih.

Secara keseluruhan, proyek ini menghasilkan analisis faktor-faktor yang berkaitan dengan employee attrition, model klasifikasi untuk membantu proses identifikasi karyawan berisiko, serta business dashboard sebagai media monitoring. Hasil tersebut diharapkan dapat mendukung perusahaan dalam menyusun strategi pengelolaan sumber daya manusia yang lebih efektif.

### Rekomendasi Action Items (Optional)

Berdasarkan hasil analisis dan pemodelan, terdapat beberapa rekomendasi tindakan yang dapat dipertimbangkan oleh perusahaan:

1. **Mengevaluasi kebijakan lembur karyawan.** Perusahaan perlu mengevaluasi beban kerja dan frekuensi lembur, khususnya pada karyawan yang sering bekerja di luar jam kerja normal. Pembagian beban kerja yang lebih merata dan pengaturan jam kerja yang sehat dapat membantu mengurangi risiko kelelahan dan meningkatkan keseimbangan kehidupan kerja.

2. **Meningkatkan perhatian terhadap karyawan dengan intensitas perjalanan dinas tinggi.** Perusahaan dapat melakukan evaluasi terhadap frekuensi perjalanan dinas serta memberikan dukungan yang memadai agar tuntutan pekerjaan tidak mengganggu keseimbangan kehidupan pribadi karyawan.

3. **Melakukan evaluasi khusus pada departemen Sales.** Mengingat departemen Sales memiliki tingkat attrition tertinggi, perusahaan perlu mengevaluasi beban kerja, target penjualan, sistem insentif, serta lingkungan kerja pada departemen tersebut.

4. **Meningkatkan kepuasan lingkungan kerja.** Perusahaan dapat melakukan survei kepuasan karyawan secara berkala, menyediakan saluran komunikasi dan penyampaian keluhan, serta memperbaiki aspek lingkungan kerja yang dinilai kurang memuaskan.

5. **Menyediakan program pengembangan karier.** Perusahaan dapat memberikan kesempatan pelatihan, peningkatan keterampilan, mentoring, dan promosi yang lebih transparan agar karyawan memiliki prospek karier yang jelas di dalam perusahaan.

6. **Memanfaatkan model machine learning sebagai sistem peringatan dini.** Model Logistic Regression dapat digunakan sebagai alat bantu untuk mengidentifikasi karyawan yang memiliki probabilitas attrition tinggi. Namun, hasil prediksi sebaiknya tidak dijadikan satu-satunya dasar pengambilan keputusan. HR perlu melakukan evaluasi dan pendekatan lebih lanjut kepada karyawan yang teridentifikasi memiliki risiko attrition.

7. **Melakukan monitoring secara berkala melalui business dashboard.** Departemen HR disarankan untuk memperbarui data secara berkala dan memantau perubahan attrition rate agar efektivitas strategi retensi karyawan dapat dievaluasi secara berkelanjutan.
