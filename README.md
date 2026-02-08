# MNIST Rakam Sınıflandırma: Görüntü İşleme & ANN
Bu proje, MNIST veri setindeki el yazısı rakamları; OpenCV ile ön işleme tabi tutup TensorFlow/Keras tabanlı bir Yapay Sinir Ağı (ANN) ile sınıflandırır.

### Görüntü Ön İşleme
Model performansı için ham veriler şu aşamalardan geçer:

Histogram Eşitleme: Kontrast iyileştirme.

Gaussian Blur: Gürültü (noise) azaltma.

Canny Edge Detection: Kenar ve form tespiti.

### Model Mimarisi
Model, 28x28 (784) boyutundaki veriyi işleyen ardışık bir yapıdadır:

Giriş: 784 nöron (Düzleştirilmiş piksel verisi).

Gizli Katmanlar: 128 ve 64 nöronluk ReLU aktivasyonlu yoğun katmanlar.

Düzenlileştirme: Overfitting'i önlemek için %50 Dropout.

Çıkış: 10 nöron (Softmax) ile sınıf tahmini.

### Eğitim Analizi
<img width="250" height="300" alt="2" src="https://github.com/user-attachments/assets/3d2f03c1-faad-410a-ab1a-740cf0b90322" />
<img width="400" height="200" alt="1" src="https://github.com/user-attachments/assets/98ba6278-9240-459e-8d0c-0307591d0773" />

### Model Sonuçları ve Analizi
Eğitim ve doğrulama (validation) grafiklerine bakıldığında, ANN modelinin eğitim verisini çok iyi öğrendiği ancak genelleme performansının sınırlı kaldığı görülmektedir.

Eğitim kaybı (training loss) epoch’lar ilerledikçe hızla düşerek sıfıra yaklaşırken,
doğrulama kaybı (validation loss) belirli bir noktadan sonra artmaya başlamaktadır.
Bu durum modelde overfitting (aşırı öğrenme) olduğunu göstermektedir.

Eğitim doğruluğu (training accuracy) yaklaşık %99–100 seviyelerine ulaşırken,
doğrulama doğruluğu (validation accuracy) yaklaşık %75 civarında sabitlenmektedir.
Eğitim ve doğrulama eğrileri arasındaki fark, modelin yeni verilerde daha düşük performans gösterdiğini ortaya koymaktadır.

 ### Görüntü İşleme Aşamaları

Model girişinde kullanılan görüntüler, klasik görüntü işleme yöntemleriyle ön işleme tabi tutulmuştur:
Histogram Eşitleme: Rakam ile arka plan arasındaki kontrastı artırır.
Gaussian Blur: Gürültüyü azaltarak görüntüyü yumuşatır.
Canny Kenar Tespiti: Rakamın yalnızca kenar yapısını çıkarır.

Kenar temsili rakamın genel şeklini korusa da, yoğunluk, kalınlık ve doluluk bilgileri kaybolmaktadır.
Bu bilgi kaybı, ANN modelinin genelleme yeteneğini sınırlayan temel etkenlerden biridir.

 ### Sonuç

ANN modeli eğitim verisini başarılı bir şekilde öğrenmiştir; ancak kenar tabanlı özellikler kullanıldığında genelleme performansı sınırlı kalmıştır.
Elde edilen yaklaşık %75 doğruluk, kullanılan mimari ve özellik çıkarım yöntemi için beklenen ve makul bir sonuçtur.
Bu sonuçlar, görüntü sınıflandırma problemlerinde CNN tabanlı modellerin neden daha uygun olduğunu açıkça göstermektedir.

### Araçlar
Python, OpenCV, TensorFlow/Keras, Matplotlib, NumPy
