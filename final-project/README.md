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

Sumber dataset: [Isi sumber dataset yang digunakan]

## Setup Environment

Lingkungan pengembangan yang digunakan dalam proyek ini meliputi:

- **Python** sebagai bahasa pemrograman utama.
- **Google Colab** sebagai lingkungan pengembangan dan analisis data.
- **Pandas** dan **NumPy** untuk pengolahan dan manipulasi data.
- **Matplotlib** dan **Seaborn** untuk eksplorasi serta visualisasi data.
- **Scikit-learn** untuk preprocessing, seleksi fitur, pengembangan model machine learning, dan evaluasi model.
- **Imbalanced-learn** untuk membantu penanganan ketidakseimbangan kelas data.
- **Joblib** untuk menyimpan dan memuat model machine learning.
- **Streamlit** untuk membangun prototype aplikasi prediksi.
- **Hugging Face Hub** untuk menyimpan dan menyediakan akses terhadap file model yang digunakan oleh aplikasi.

Instalasi library yang digunakan:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn joblib streamlit huggingface_hub
```

Model dikembangkan menggunakan Scikit-learn versi **1.6.1**.

## Business Dashboard

Business dashboard dikembangkan untuk menyajikan informasi mengenai karakteristik dan kondisi mahasiswa Jaya Jaya Institut berdasarkan dataset yang digunakan. Dashboard ini bertujuan membantu institusi memahami distribusi status mahasiswa serta memperoleh insight dari berbagai aspek yang berkaitan dengan keberhasilan akademik.

Melalui visualisasi data, pengguna dapat melihat informasi mengenai distribusi mahasiswa berdasarkan status akademik, karakteristik demografis, latar belakang pendidikan, serta performa akademik mahasiswa.

Informasi tersebut diharapkan dapat membantu institusi mengidentifikasi pola dan memperoleh gambaran mengenai kondisi mahasiswa secara lebih menyeluruh, khususnya dalam memahami karakteristik mahasiswa yang mengalami dropout.

**Link untuk mengakses Business Dashboard:**

[Isi link dashboard di sini]

## Menjalankan Sistem Machine Learning

Prototype sistem machine learning dikembangkan menggunakan Streamlit untuk melakukan prediksi status mahasiswa berdasarkan karakteristik yang dimasukkan oleh pengguna.

Sistem menggunakan algoritma **Random Forest** sebagai model terbaik yang telah melalui tahapan preprocessing, seleksi fitur, pelatihan, dan evaluasi menggunakan data historis mahasiswa.

Model menggunakan 15 fitur terpilih yang mencakup beberapa aspek, yaitu:

- Aktivitas akademik mahasiswa pada semester pertama dan kedua.
- Performa akademik dan nilai mahasiswa.
- Metode penerimaan dan program studi.
- Latar belakang pendidikan orang tua.
- Pekerjaan ibu.
- Status pembayaran biaya kuliah (`Tuition_fees_up_to_date`).
- Status penerimaan beasiswa.

Pengguna dapat memasukkan informasi yang dibutuhkan, kemudian sistem akan memproses input tersebut dan menghasilkan prediksi status mahasiswa ke dalam salah satu dari tiga kategori, yaitu **Dropout, Enrolled, atau Graduate**.

### Cara Menggunakan Prototype

1. Membuka halaman prototype sistem machine learning melalui link yang disediakan.
2. Memasukkan karakteristik mahasiswa sesuai dengan kolom input yang tersedia.
3. Menjalankan proses prediksi dengan menekan tombol yang tersedia.
4. Melihat hasil prediksi status mahasiswa yang ditampilkan oleh sistem.

**Link untuk mengakses prototype:**

[Isi link prototype Streamlit di sini]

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

Proyek ini dilakukan untuk membantu Jaya Jaya Institut mengatasi permasalahan tingginya jumlah mahasiswa yang mengalami dropout melalui pemanfaatan data dan teknologi machine learning.

Melalui tahapan data understanding, data preprocessing, exploratory data analysis (EDA), visualisasi data, seleksi fitur, hingga pengembangan model klasifikasi, proyek ini menghasilkan informasi mengenai karakteristik mahasiswa dan pola yang berkaitan dengan status akademik mereka.

Pada tahap seleksi fitur, digunakan 15 fitur terpilih yang merepresentasikan berbagai karakteristik mahasiswa. Fitur tersebut mencakup aktivitas dan performa akademik pada semester pertama maupun kedua, seperti jumlah mata kuliah yang berhasil diselesaikan dan nilai akademik; informasi penerimaan dan program studi; latar belakang pendidikan orang tua; pekerjaan ibu; status pembayaran biaya kuliah (`Tuition_fees_up_to_date`); serta status beasiswa.

Berdasarkan hasil pengujian dan perbandingan model, **Random Forest dipilih sebagai model terbaik** untuk melakukan prediksi status mahasiswa. Model menghasilkan akurasi sebesar **78%** pada data pengujian sebanyak 885 data.

Hasil evaluasi model berdasarkan classification report adalah sebagai berikut:

| Kelas | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| Dropout | 0.82 | 0.76 | 0.79 |
| Enrolled | 0.52 | 0.37 | 0.43 |
| Graduate | 0.81 | 0.93 | 0.87 |
| **Macro Average** | **0.72** | **0.69** | **0.70** |
| **Weighted Average** | **0.76** | **0.78** | **0.76** |

Secara keseluruhan, model memperoleh nilai **accuracy sebesar 0.78**, dengan macro average F1-score sebesar 0.70 dan weighted average F1-score sebesar 0.76.

Berdasarkan hasil tersebut, model memiliki performa terbaik dalam mengenali mahasiswa dengan status Graduate, dengan recall sebesar 93% dan F1-score sebesar 0.87. Pada kelas Dropout, model memperoleh recall sebesar 76% dan F1-score sebesar 0.79. Sementara itu, kelas Enrolled masih menjadi tantangan karena hanya memperoleh recall sebesar 37% dan F1-score sebesar 0.43. Hal ini menunjukkan bahwa model masih perlu ditingkatkan dalam membedakan mahasiswa berstatus Enrolled dari dua kelas lainnya.

Selain itu, hasil analisis fitur menunjukkan bahwa jumlah mata kuliah yang berhasil diselesaikan dan status pembayaran biaya kuliah (`Tuition_fees_up_to_date`) merupakan aspek penting yang berkaitan dengan prediksi status mahasiswa. Informasi tersebut dapat menjadi bahan pertimbangan institusi dalam memahami faktor-faktor yang berkaitan dengan keberhasilan akademik dan risiko dropout.

Pengembangan business dashboard diharapkan dapat membantu institusi memahami kondisi mahasiswa melalui visualisasi data yang informatif. Sementara itu, prototype machine learning memungkinkan pengguna memperoleh prediksi status mahasiswa berdasarkan karakteristik yang dimasukkan.

Dengan demikian, proyek ini diharapkan dapat menjadi salah satu pendukung pengambilan keputusan bagi Jaya Jaya Institut, khususnya dalam mengidentifikasi mahasiswa yang berpotensi mengalami dropout dan merancang strategi pendampingan akademik yang lebih tepat sasaran.

## Rekomendasi Action Items

1. **Memprioritaskan pendampingan mahasiswa yang terindikasi berisiko dropout.**  
   Institusi dapat menggunakan hasil prediksi model sebagai salah satu dasar untuk mengidentifikasi mahasiswa yang perlu mendapatkan perhatian dan pendampingan khusus, terutama mahasiswa dengan indikasi penurunan performa akademik.

2. **Melakukan pemantauan performa akademik secara berkala.**  
   Mengingat aktivitas akademik dan jumlah mata kuliah yang berhasil diselesaikan menjadi aspek penting dalam model, institusi perlu memantau perkembangan akademik mahasiswa, termasuk jumlah mata kuliah yang lulus dan nilai yang diperoleh setiap semester.

3. **Memperhatikan status pembayaran biaya kuliah mahasiswa.**  
   Karena `Tuition_fees_up_to_date` memiliki kontribusi dalam prediksi model, institusi dapat mengidentifikasi mahasiswa yang mengalami kendala pembayaran dan mempertimbangkan pemberian informasi, konsultasi, atau bantuan finansial sesuai kebutuhan.

4. **Meningkatkan kemampuan deteksi dini model.**  
   Model selanjutnya dapat dikembangkan dengan mengevaluasi penggunaan fitur yang tersedia sejak semester pertama agar institusi dapat mengidentifikasi mahasiswa berisiko dropout lebih awal tanpa harus menunggu data semester kedua.

5. **Meningkatkan performa prediksi kelas Enrolled.**  
   Hasil evaluasi menunjukkan bahwa kelas Enrolled masih memiliki recall sebesar 37%. Oleh karena itu, diperlukan evaluasi lebih lanjut terhadap strategi penanganan ketidakseimbangan kelas, pemilihan fitur, dan konfigurasi hyperparameter agar model dapat membedakan kelas Enrolled dengan lebih baik.

6. **Melakukan evaluasi dan pembaruan model secara berkala.**  
   Model perlu dievaluasi menggunakan data mahasiswa terbaru untuk memastikan performanya tetap relevan. Perhatian khusus perlu diberikan pada peningkatan recall kelas Dropout agar semakin banyak mahasiswa yang berpotensi tidak menyelesaikan pendidikan dapat teridentifikasi.
