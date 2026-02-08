"""
MNIST veri seti:
rakamlama: 0-9 toplamda 10 sinif var
28x28 piksel boyutunda resimler
grayscale (siyah beyaz) resimler
60000 egitim, 10000 test verisi
amacimiz: ann ile bu resimleri tanimlamak yada siniflandirmak

Image processing:
histogram esitleme: kontrast iyilestirme
gaussian blur: gurultu azaltma
canny edge detection: kenar tespiti

ANN (Artificial Neural Network) ile MNIST veri setini siniflandirma

libraries:
    tensorflow: Keras ile ANN modeli oluşturma ve egitim
    matplotlib: görselleştirme 
    cv2: opencv image processing
"""

# import libraries
import cv2
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.datasets import mnist #MNIST veri seti 
from tensorflow.keras.models import Sequential #ANN modeli için
from tensorflow.keras.layers import Dense, Dropout #ANN katmanları için
from tensorflow.keras.optimizers import Adam #optimizer 


# load MNIST dataset
(x_train, y_train), (x_test, y_test) = mnist.load_data()
print(f"x_train shape: {x_train.shape}")
print(f"y_train shape: {y_train.shape}")
"""
x_train shape: (60000, 28, 28) #60k veri var. 28*28 pikselden oluşuyor
y_train shape: (60000,) #60k veri var. virgülden sonra boşluk var bu bir vektör...
"""

# image preprocessing
img = x_train[0] #ilk resmi al

stages = {"orijinal": img}

#histogram eşitleme
eq = cv2.equalizeHist(img) #histogram eşitleme
stages["Histogram Esitleme"] = eq

#gaussian blur: gurultuyu azaltma
blur = cv2.GaussianBlur(eq, (5,5), 0)
stages["gaussian blur"] = blur

#canny ile kenar tespiti 
edges = cv2.Canny(blur, 50, 150) #kenar tespiti. 150 piksel yoğunluk farkıdır bu değerin üstündeyse kenar olark kabul edilir.gradyan 50 alt eşik altında kaldığında kesinlikle kenar değildir.
stages["canny kenarları"] = edges

#gorsellestirme
fig, axes = plt.subplots(2, 2, figsize=(6, 6)) #2 satır 2 sütun 4 grid oluşur
axes = axes.flat
for ax, (title, im) in zip(axes, stages.items()):
    ax.imshow(im, cmap = "gray")
    ax.set_title(title)
    ax.axis("off")

plt.suptitle("MNOST Image Processing Stages")
plt.tight_layout()
#plt.show()

#preprocessing fonksiyonu
def preprocess_image(img):
    """
    -histogram eşitleme
    -gaussian blur
    -canny ile kenar tespiti
    -flattering: 28*28 boyutundan 784 boyutuna çevirme 
    -normalizasyon: 0-255 arasından 0-1 arasına çevirme
    """
    img_eq = cv2.equalizeHist(img) #histogram eşitleme
    img_blur = cv2.GaussianBlur(img_eq, (5,5), 0) #gaussian blur
    img_edges = cv2.Canny(img_blur, 50, 150) #canny kenar tespiti 
    features = img_edges.flatten()/255.0  #flattering: 28*28 boyutundan 784 boyutuna çevirme
    return features 

num_train = 1000
num_test = 2000

X_train = np.array([preprocess_image(img) for img in x_train[:num_train]])
y_train_sub = y_train[:num_train]

X_test = np.array([preprocess_image(img) for img in x_test[:num_test]])
y_test_sub = y_test[:num_test]

#tüm veri için kullanılır
"""
num_train = None
num_test = None

X_train = np.array([preprocess_image(img) for img in x_train[:num_train]])
X_test  = np.array([preprocess_image(img) for img in x_test[:num_test]])

"""

# ann model creation
model = Sequential([
    Dense(128, activation = "relu", input_shape = (784,)), #ilk katman, 128nöron 28*28 = 784 boyutunda
    Dropout(0.5), #dropout katmanı, overfitting i azaltmak için, %50 dropout
    Dense(64, activation = "relu"), # ikinci katman 64 nöron
    Dense(10, activation = "softmax") #cikiş katmanı, 10 nöron(0-9 rakamları için)
])

#compile model
model.compile(
    optimizer = Adam(learning_rate = 0.001), # optimizer , öğrenme hızı0.001 oldu
    loss ="sparse_categorical_crossentropy", #kayıp fonksiyonu
    metrics = ["accuracy"] #metrikler yani doğruluk
)

print(model.summary())

# ann model training
history = model.fit(
    X_train, y_train_sub,
    validation_data = (X_test, y_test_sub), #test accuarcy i görebiliriz
    epochs = 50, #epoch sayısı 
    batch_size = 32, #batch boyutu
    verbose =2
)

# evaluate model performance

test_loss, test_acc = model.evaluate(X_test, y_test_sub)
print(f"Test loss: {test_loss:.4f}, Test accuarcy: {test_acc:.4f}")

#plot training history 
plt.figure(figsize = (12,5))
plt.subplot(1,2,1)
plt.plot(history.history["loss"], label = "Training Loss")
plt.plot(history.history["val_loss"], label = "Validation Loss")
plt.title("Loss")
plt.xlabel("Epochs")
plt.ylabel("loss")
plt.legend()

plt.subplot(1,2,2)
plt.plot(history.history["accuracy"], label = "Training Accuracy")
plt.plot(history.history["val_accuracy"], label = "Validation Accuracy")
plt.title("Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()

plt.tight_layout()
plt.show()
