# Proyek Akhir: Menyelesaikan Permasalahan Perusahaan Edutech

## Business Understanding

Jaya Jaya Institut merupakan salah satu institusi pendidikan perguruan tinggi yang telah berdiri sejak tahun 2000. Hingga saat ini, Jaya Jaya Institut telah mencetak banyak lulusan dengan reputasi yang sangat baik. Namun, di sisi lain, masih terdapat sejumlah mahasiswa yang tidak menyelesaikan pendidikannya atau mengalami *dropout*.

Tingginya jumlah mahasiswa yang mengalami dropout menjadi salah satu permasalahan penting bagi institusi pendidikan. Kondisi ini dapat memengaruhi tingkat keberhasilan pendidikan serta efektivitas proses pembelajaran yang diselenggarakan oleh institusi.

Oleh karena itu, Jaya Jaya Institut ingin mendeteksi sedini mungkin mahasiswa yang berpotensi mengalami dropout agar pihak institusi dapat memberikan perhatian dan bimbingan khusus. Salah satu upaya yang dapat dilakukan adalah memanfaatkan data mahasiswa untuk mengidentifikasi pola dan karakteristik yang berkaitan dengan status akademik mereka.

Melalui pendekatan analisis data dan *machine learning*, proyek ini bertujuan untuk mengembangkan model klasifikasi yang dapat memprediksi status mahasiswa ke dalam tiga kategori, yaitu **Dropout, Enrolled, dan Graduate**. Hasil prediksi diharapkan dapat membantu Jaya Jaya Institut mengidentifikasi mahasiswa yang berisiko mengalami dropout sehingga tindakan pencegahan dan pendampingan dapat dilakukan lebih awal.

### Permasalahan Bisnis

Berdasarkan latar belakang tersebut, beberapa permasalahan bisnis yang ingin diselesaikan dalam proyek ini adalah:

1. Tingginya jumlah mahasiswa yang mengalami dropout menjadi permasalahan bagi Jaya Jaya Institut.
2. Institusi membutuhkan sistem yang dapat mendeteksi mahasiswa yang berpotensi mengalami dropout sedini mungkin.
3. Institusi membutuhkan informasi mengenai faktor-faktor yang berkaitan dengan kemungkinan mahasiswa mengalami dropout.
4. Institusi memerlukan pendekatan berbasis data untuk mendukung pemberian bimbingan dan pendampingan khusus kepada mahasiswa yang berisiko mengalami dropout.

### Cakupan Proyek

Cakupan proyek yang akan dikerjakan meliputi:

1. **Data Understanding**: Memahami struktur dataset, karakteristik setiap variabel, serta distribusi target berupa status mahasiswa.
2. **Data Preprocessing**: Melakukan pemeriksaan kualitas data, penanganan data yang diperlukan, serta mempersiapkan fitur untuk proses pemodelan.
3. **Exploratory Data Analysis (EDA)**: Melakukan analisis eksploratif untuk menemukan pola dan hubungan antara karakteristik mahasiswa dengan status akademiknya.
4. **Data Visualization**: Menyajikan hasil analisis melalui visualisasi dan business dashboard agar informasi lebih mudah dipahami.
5. **Model Development**: Mengembangkan dan membandingkan beberapa algoritma klasifikasi untuk memprediksi status mahasiswa.
6. **Model Evaluation**: Mengevaluasi performa model menggunakan metrik Accuracy, Precision, Recall, dan F1-score, dengan memperhatikan performa pada setiap kelas.
7. **Machine Learning Prototype**: Mengembangkan prototype sistem yang memungkinkan pengguna memasukkan karakteristik mahasiswa dan memperoleh hasil prediksi status mahasiswa.

### Persiapan

**Sumber Data:**

Dataset yang digunakan dalam proyek ini merupakan dataset mahasiswa yang memuat informasi demografis, latar belakang pendidikan, kondisi penerimaan, serta performa akademik mahasiswa pada semester pertama dan kedua.

Dataset memiliki variabel target `Status` yang terdiri atas tiga kategori, yaitu:

- **Dropout**: Mahasiswa yang tidak menyelesaikan pendidikannya.
- **Enrolled**: Mahasiswa yang masih terdaftar atau sedang menempuh pendidikan.
- **Graduate**: Mahasiswa yang telah menyelesaikan pendidikan.
Akan tetapi, dalam analisis inim hanya akan digunakan 2 kategori, yaitu Dropout dan Graduate. 

Sumber dataset: https://github.com/dicodingacademy/dicoding_dataset/tree/main/students_performance

## Setup Environment

Lingkungan pengembangan yang digunakan dalam proyek ini meliputi:

- **Python** sebagai bahasa pemrograman utama.
- **Google Colab** sebagai lingkungan pengembangan dan analisis data.
- **Pandas** dan **NumPy** untuk pengolahan dan manipulasi data.
- **Matplotlib** dan **Seaborn** untuk eksplorasi serta visualisasi data.
- **Scikit-learn** untuk preprocessing, seleksi fitur, pengembangan model *machine learning*, dan evaluasi model.
- **Imbalanced-learn** untuk membantu penanganan ketidakseimbangan kelas data.
- **Joblib** untuk menyimpan dan memuat model *machine learning*.
- **Streamlit** untuk membangun prototipe aplikasi prediksi.
- **Hugging Face Hub** untuk menyimpan dan menyediakan akses terhadap file model yang digunakan oleh aplikasi.

### Versi Python

Proyek ini dikembangkan menggunakan **Python versi 3.13.18**.

### Instalasi Environment

Terdapat dua alternatif untuk menyiapkan lingkungan pengembangan, yaitu menggunakan Anaconda atau Shell/Terminal.

**1. Setup Environment - Anaconda**

Jika menggunakan Anaconda, jalankan perintah berikut pada Anaconda Prompt atau terminal:

```bash
conda create --name main-ds python=3.13
conda activate main-ds
```

**2. Setup Environment - Shell/Terminal**

Jika menggunakan Shell/Terminal, buat virtual environment menggunakan Pipenv dengan menjalankan perintah berikut:

```bash
pip install pipenv
pipenv --python 3.13
pipenv shell
```

### Instalasi Library

Setelah environment berhasil dibuat dan diaktifkan, instal seluruh library yang dibutuhkan dengan perintah berikut:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn joblib streamlit huggingface_hub
```

Apabila dependencies sudah tersedia dalam file `requirements.txt`, instal seluruh library dengan menjalankan:

```bash
pip install -r requirements.txt
```

## Business Dashboard

Business dashboard dikembangkan untuk menyajikan informasi mengenai karakteristik dan kondisi mahasiswa Jaya Jaya Institut berdasarkan dataset yang digunakan. Dashboard ini bertujuan membantu institusi memahami distribusi status mahasiswa serta memperoleh insight dari berbagai aspek yang berkaitan dengan keberhasilan akademik.

**Link untuk mengakses Business Dashboard:** https://datastudio.google.com/reporting/a1368cc0-16b9-4e6e-b463-5f43cb5d63ce/page/WGnFG

## Menjalankan Sistem Machine Learning

Prototype sistem machine learning dikembangkan menggunakan Streamlit untuk melakukan prediksi status mahasiswa berdasarkan karakteristik yang dimasukkan oleh pengguna.

Sistem menggunakan algoritma **SVM** sebagai model terbaik yang telah melalui tahapan preprocessing, seleksi fitur, pelatihan, dan evaluasi menggunakan data historis mahasiswa.

Model menggunakan 10 fitur terpilih yang mencakup beberapa aspek, yaitu:

- Aktivitas akademik: jumlah mata kuliah yang diambil dan diselesaikan mahasiswa pada semester pertama dan kedua.
- Performa akademik: nilai rata-rata mahasiswa pada semester pertama dan kedua.
- Status pembayaran biaya kuliah: ketepatan pembayaran biaya kuliah (Tuition_fees_up_to_date).
- Program studi: program studi yang dipilih mahasiswa (Course).
- Latar belakang pekerjaan orang tua: jenis pekerjaan ayah mahasiswa (Fathers_occupation).
- Kondisi ekonomi: tingkat pengangguran (Unemployment_rate).

Pengguna dapat memasukkan informasi yang dibutuhkan, kemudian sistem akan memproses input tersebut dan menghasilkan prediksi status mahasiswa ke dalam salah satu dari tiga kategori, yaitu **Dropout, Enrolled, atau Graduate**.

### Cara Menggunakan Prototype

1. Membuka halaman prototype sistem machine learning melalui link yang disediakan.
2. Memasukkan karakteristik mahasiswa sesuai dengan kolom input yang tersedia.
3. Menjalankan proses prediksi dengan menekan tombol yang tersedia.
4. Melihat hasil prediksi status mahasiswa yang ditampilkan oleh sistem.

**Link untuk mengakses prototype:**
https://jayajayainstitut-prediksi.streamlit.app/

### Cara Menjalankan Prototype Secara Lokal

Pastikan Python telah terinstal, kemudian ikuti langkah berikut:

1. Clone repository GitHub:

```bash
git clone https://github.com/ghinaazi/belajar-penerapan-data-science.git
```

2. Masuk ke folder proyek:

```bash
cd belajar-penerapan-data-science
```

3. Install seluruh dependencies:

```bash
pip install -r requirements.txt
```

4. Jalankan aplikasi Streamlit:

```bash
streamlit run final-project/app.py
```

Model `best_model.pkl` disimpan pada Hugging Face Hub dan akan diunduh secara otomatis ketika aplikasi dijalankan. Dengan demikian, file model tidak perlu disimpan langsung di repository GitHub.

Repository model:  
https://huggingface.co/ghinaazi/model-prediksi-mahasiswa

## Conclusion

Proyek ini dilakukan untuk membantu Jaya Jaya Institut mengatasi permasalahan tingginya jumlah mahasiswa yang mengalami dropout melalui pemanfaatan data dan teknologi *machine learning*. Pada tahap seleksi fitur, digunakan 10 fitur terpilih yang merepresentasikan berbagai karakteristik mahasiswa. Fitur tersebut mencakup aktivitas akademik, seperti jumlah mata kuliah yang diambil dan berhasil diselesaikan pada semester pertama maupun kedua; performa akademik berupa nilai rata-rata pada kedua semester; status pembayaran biaya kuliah (`Tuition_fees_up_to_date`); program studi (`Course`); pekerjaan ayah (`Fathers_occupation`); serta kondisi ekonomi berupa tingkat pengangguran (`Unemployment_rate`).

Hasil evaluasi model berdasarkan *classification report* adalah sebagai berikut:

| Kelas | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| Dropout | 0.90 | 0.86 | 0.88 |
| Graduate | 0.91 | 0.94 | 0.93 |
| **Macro Average** | **0.91** | **0.90** | **0.90** |
| **Weighted Average** | **0.91** | **0.91** | **0.91** |

Secara keseluruhan, model memperoleh nilai **accuracy sebesar 0.91**, dengan macro average F1-score sebesar 0.91 dan weighted average F1-score sebesar 0.91. Berdasarkan hasil tersebut, model memiliki performa yang baik dalam mengenali kedua kelas. Pada kelas `Dropout`, model memperoleh recall sebesar 85% dan F1-score sebesar 0.88. Artinya, model mampu mengidentifikasi sebagian besar mahasiswa yang benar-benar mengalami dropout. Sementara itu, pada kelas `Graduate`, model memperoleh recall sebesar 95% dan F1-score sebesar 0.93, yang menunjukkan kemampuan lebih tinggi dalam mengenali mahasiswa yang berhasil menyelesaikan pendidikan.

Dropout rate di Jaya Jaya Institut adalah sebesar 32.12% (secara keseluruhan) dan 39.15 (jika dibandingkan dengan mahasiswa yang sudah lulus). Berdasarkan analisis fitur, dengan mengambil 10 fitur paling berpengaruh dengan Logistic Regression, diperoleh bagaimana kecenderungan mahasiswa yang Dropout sebagai berikut. 
1. Performa Akademik Rendah
Mahasiswa dengan kategori nilai akademik rendah memiliki dropout rate tertinggi, yaitu 90,7%. Hal ini menunjukkan bahwa rendahnya pencapaian akademik berkaitan erat dengan kecenderungan dropout.
2. Jumlah Mata Kuliah yang Diluluskan Rendah
Mahasiswa dengan jumlah mata kuliah approved rendah memiliki dropout rate sebesar 67,4%. Rendahnya jumlah mata kuliah yang berhasil diselesaikan dapat mengindikasikan hambatan dalam progres studi.
3. Jumlah Mata Kuliah yang Diambil Rendah
Mahasiswa dengan jumlah mata kuliah enrolled rendah memiliki dropout rate sebesar 56,6%. Hal ini dapat mengindikasikan keterbatasan partisipasi mahasiswa dalam kegiatan akademik.
4. Tidak Melakukan Pembayaran UKT
Mahasiswa yang tidak membayar UKT memiliki dropout rate sebesar 94%, dibandingkan 30,7% pada mahasiswa yang membayar. Hal ini mengindikasikan bahwa kendala finansial berpotensi menjadi salah satu faktor penting terkait dropout.
5. Berasal dari Jurusan Tertentu
Biofuel Production Technologies dan Informatics Engineering memiliki dropout rate tertinggi, masing-masing sebesar 88,9% dan 86,8%. Kedua jurusan tersebut perlu mendapatkan perhatian lebih dalam evaluasi dan pendampingan akademik.
6. Memiliki Kategori Pekerjaan Ayah Tertentu
Beberapa kategori pekerjaan ayah menunjukkan dropout rate hingga 100%. Namun, karena variabel ini menggunakan kode numerik, diperlukan pemetaan kategori dan pemeriksaan jumlah mahasiswa untuk memperoleh interpretasi yang tepat.
7. Berasal dari Wilayah dengan Tingkat Pengangguran Tertentu
Mahasiswa dari wilayah dengan tingkat pengangguran rendah memiliki dropout rate sebesar 44,7%, sedikit lebih tinggi dibandingkan kategori sedang (38,4%) dan tinggi (38,3%). Perbedaan ini relatif kecil sehingga belum menunjukkan hubungan yang kuat dengan kecenderungan dropout.

## Rekomendasi Action Items

1. **Memprioritaskan pendampingan mahasiswa yang terindikasi berisiko dropout.**  
   Institusi dapat memanfaatkan hasil prediksi model sebagai salah satu dasar untuk mengidentifikasi mahasiswa yang berpotensi mengalami dropout. Mahasiswa yang memperoleh prediksi `Dropout` dapat diprioritaskan untuk mendapatkan pendampingan dan evaluasi lebih lanjut.

2. **Melakukan pemantauan aktivitas dan performa akademik secara berkala.**  
   Mengingat jumlah mata kuliah yang diambil, jumlah mata kuliah yang berhasil diselesaikan, dan nilai akademik menjadi bagian dari fitur penting dalam model, institusi perlu memantau perkembangan akademik mahasiswa setiap semester. Langkah ini dapat membantu mendeteksi lebih awal penurunan performa akademik.

3. **Memperhatikan status pembayaran biaya kuliah mahasiswa.**  
   Status pembayaran biaya kuliah (`Tuition_fees_up_to_date`) menjadi salah satu fitur yang digunakan dalam prediksi. Oleh karena itu, institusi dapat mengidentifikasi mahasiswa yang mengalami kendala pembayaran dan mempertimbangkan pemberian informasi, konsultasi, atau bantuan finansial sesuai kebutuhan.

4. **Melakukan evaluasi dan pembaruan model secara berkala.**  
   Model perlu dievaluasi menggunakan data mahasiswa terbaru untuk memastikan performanya tetap relevan. Perhatian khusus perlu diberikan pada peningkatan recall kelas `Dropout` agar semakin banyak mahasiswa yang berpotensi tidak menyelesaikan pendidikan dapat teridentifikasi.
