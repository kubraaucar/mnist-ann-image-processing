MNIST Rakam Sınıflandırma: Görüntü İşleme & ANN
Bu proje, MNIST veri setindeki el yazısı rakamları; OpenCV ile ön işleme tabi tutup TensorFlow/Keras tabanlı bir Yapay Sinir Ağı (ANN) ile sınıflandırır.

Görüntü Ön İşleme
Model performansı için ham veriler şu aşamalardan geçer:

Histogram Eşitleme: Kontrast iyileştirme.

Gaussian Blur: Gürültü (noise) azaltma.

Canny Edge Detection: Kenar ve form tespiti.

Model Mimarisi
Model, 28x28 (784) boyutundaki veriyi işleyen ardışık bir yapıdadır:

Giriş: 784 nöron (Düzleştirilmiş piksel verisi).

Gizli Katmanlar: 128 ve 64 nöronluk ReLU aktivasyonlu yoğun katmanlar.

Düzenlileştirme: Overfitting'i önlemek için %50 Dropout.

Çıkış: 10 nöron (Softmax) ile sınıf tahmini.

Eğitim Analizi
Eğitim sürecindeki performans grafikleri şunları göstermektedir:

Loss: Eğitim ve doğrulama kaybı kararlı bir şekilde düşerek modelin doğru öğrendiğini kanıtlıyor.

Accuracy: Eğitim ve test başarısı arasındaki paralellik, modelin yüksek genelleme yeteneğine sahip olduğunu gösteriyor.

Araçlar
Python, OpenCV, TensorFlow/Keras, Matplotlib, NumPy