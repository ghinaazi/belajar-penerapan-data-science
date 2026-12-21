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

**Setup Environment:**

Lingkungan pengembangan yang digunakan dalam proyek ini meliputi:

- Python sebagai bahasa pemrograman.
- Google Colab sebagai lingkungan pengembangan dan analisis data.
- Pandas dan NumPy untuk pengolahan data.
- Matplotlib dan Seaborn untuk visualisasi data.
- Scikit-learn untuk preprocessing, pengembangan model, dan evaluasi machine learning.
- [Tambahkan library lain yang digunakan, jika ada].

```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn
```

## Business Dashboard

Business dashboard dikembangkan untuk menyajikan informasi mengenai karakteristik dan kondisi mahasiswa Jaya Jaya Institut berdasarkan dataset yang digunakan. Dashboard ini bertujuan membantu institusi memahami distribusi status mahasiswa serta memperoleh insight dari berbagai aspek yang berkaitan dengan keberhasilan akademik.

Melalui visualisasi data, pengguna dapat melihat informasi mengenai distribusi mahasiswa berdasarkan status akademik, karakteristik demografis, latar belakang pendidikan, serta performa akademik mahasiswa. Informasi tersebut diharapkan dapat membantu institusi mengidentifikasi pola dan memperoleh gambaran mengenai kondisi mahasiswa secara lebih menyeluruh, khususnya dalam memahami karakteristik mahasiswa yang mengalami dropout.

Link untuk mengakses business dashboard: [Isi link dashboard]

## Menjalankan Sistem Machine Learning

Prototype sistem machine learning dikembangkan untuk melakukan prediksi status mahasiswa berdasarkan sejumlah karakteristik yang dimasukkan oleh pengguna.

Sistem menggunakan model klasifikasi yang telah melalui tahapan preprocessing dan pelatihan menggunakan data historis mahasiswa. Pengguna dapat memasukkan informasi yang dibutuhkan, kemudian sistem akan memproses input tersebut dan menghasilkan prediksi status mahasiswa ke dalam salah satu dari tiga kategori, yaitu Dropout, Enrolled, atau Graduate.

Secara umum, tahapan penggunaan prototype adalah sebagai berikut:

1. Membuka halaman prototype sistem machine learning melalui link yang disediakan.
2. Memasukkan karakteristik mahasiswa sesuai dengan kolom input yang tersedia.
3. Menjalankan proses prediksi dengan menekan tombol yang tersedia.
4. Melihat hasil prediksi status mahasiswa yang ditampilkan oleh sistem.

Link untuk mengakses prototype: [Isi link prototype]

Cara menjalankan prototype secara lokal:

```bash
# Install dependencies
pip install -r requirements.txt

# Jalankan aplikasi
streamlit run app.py
```

## Conclusion

Proyek ini dilakukan untuk membantu Jaya Jaya Institut mengatasi permasalahan tingginya jumlah mahasiswa yang mengalami dropout melalui pemanfaatan data dan teknologi machine learning.

Melalui tahapan data understanding, preprocessing, exploratory data analysis, visualisasi data, hingga pengembangan model klasifikasi, proyek ini menghasilkan informasi mengenai karakteristik mahasiswa dan pola yang berkaitan dengan status akademik mereka.

Pengembangan model machine learning dengan target klasifikasi Dropout, Enrolled, dan Graduate diharapkan dapat menjadi salah satu pendekatan dalam mendukung deteksi dini mahasiswa yang berpotensi mengalami dropout. Selain itu, business dashboard dapat membantu institusi memahami kondisi mahasiswa melalui visualisasi yang informatif, sedangkan prototype machine learning memungkinkan pengguna memperoleh prediksi status mahasiswa berdasarkan data yang dimasukkan.

### Rekomendasi Action Items
1. Memprioritaskan pendampingan mahasiswa yang terindikasi berisiko dropout. Institusi dapat menggunakan hasil prediksi model sebagai salah satu dasar untuk mengidentifikasi mahasiswa yang perlu mendapatkan perhatian dan pendampingan khusus, terutama mahasiswa dengan indikasi penurunan performa akademik.
2. Melakukan pemantauan performa akademik secara berkala. Mengingat fitur jumlah mata kuliah yang berhasil diselesaikan menjadi faktor paling berpengaruh dalam model, institusi perlu memantau perkembangan akademik mahasiswa, termasuk jumlah mata kuliah yang lulus dan nilai yang diperoleh setiap semester.
3. Memperhatikan status pembayaran biaya kuliah mahasiswa. Karena Tuition_fees_up_to_date memiliki kontribusi yang cukup besar terhadap prediksi, institusi dapat mengidentifikasi mahasiswa yang mengalami kendala pembayaran dan mempertimbangkan pemberian informasi, konsultasi, atau bantuan finansial sesuai kebutuhan.
4. Meningkatkan kemampuan deteksi dini model. Model selanjutnya dapat dikembangkan dengan mengevaluasi penggunaan fitur yang tersedia sejak semester pertama agar institusi dapat mengidentifikasi mahasiswa berisiko dropout lebih awal tanpa harus menunggu data semester kedua.
5. Melakukan evaluasi dan pembaruan model secara berkala. Model perlu dievaluasi menggunakan data mahasiswa terbaru untuk memastikan performanya tetap relevan. Perhatian khusus perlu diberikan pada peningkatan recall kelas Dropout agar semakin banyak mahasiswa yang berpotensi tidak menyelesaikan pendidikan dapat teridentifikasi.
