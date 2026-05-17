# %% [markdown]
# # Bozuk Para Sayma ve Çap Ölçme Projesi
# 
# Bu kod, "Görüntü İşleme" dersi projesi için hazırlanmıştır. 
# Hazır fonksiyonlar (Deep Learning, YOLO vb.) yerine tamamen geleneksel 
# görüntü işleme adımları (Grayscale, Blur, Thresholding, Morfolojik İşlemler, Kontur Çıkarma)
# kullanılarak adım adım tasarlanmıştır.
#
# Not: Bu dosya standart bir Python (.py) dosyasıdır ancak Jupyter Notebook gibi 
# hücrelere (cell) ayrılmıştır. VS Code veya PyCharm gibi editörlerde "# %%" 
# ibarelerini kullanarak kodları hücre hücre çalıştırabilirsiniz.

# %% [markdown]
# ## HÜCRE 1: Kütüphanelerin Yüklenmesi
# OpenCV görüntü işleme algoritmaları için, NumPy matris işlemleri için,
# Matplotlib ise sonuçları adım adım ekrana yazdırmak (rapora koyabilmek) için kullanılacak.

# %%
import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# Görüntüleri matplotlib ile yan yana göstermek için yardımcı fonksiyon
def show_images(images, titles, rows, cols):
    fig, axes = plt.subplots(rows, cols, figsize=(15, 5 * rows))
    if rows * cols == 1:
        axes = [axes]
    else:
        axes = axes.flatten()
        
    for i in range(len(images)):
        if len(images[i].shape) == 3: # Renkli resim (RGB)
            axes[i].imshow(cv2.cvtColor(images[i], cv2.COLOR_BGR2RGB))
        else: # Gri tonlamalı resim
            axes[i].imshow(images[i], cmap='gray')
        axes[i].set_title(titles[i])
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.show()

# %% [markdown]
# ## HÜCRE 2: Görüntünün Okunması veya Sentetik Görüntü Oluşturulması
# Eğer elinizde bir bozuk para fotoğrafı varsa `image_path` değişkenine yolunu yazın.
# Eğer fotoğraf yoksa, sistem kodun test edilebilmesi için sahte (sentetik) bir para görseli üretecektir.
# (Türk Lirası madeni paralarının boyut oranlarına benzer daireler çiziyoruz)

# %%
image_path = 'coins.jpg' # Kendi resminizi koyduğunuzda burayı güncelleyin.

if os.path.exists(image_path):
    print("Resim dosyadan okunuyor...")
    original_image = cv2.imread(image_path)
else:
    print("Resim bulunamadı. Test için sentetik (sahte) bir görüntü oluşturuluyor...")
    # Siyah arka plan üzerine farklı boyutlarda 1 TL, 50 Kuruş, 25 Kuruş benzeri paralar çizelim
    original_image = np.zeros((600, 800, 3), dtype=np.uint8)
    original_image[:] = (50, 50, 50) # Koyu gri zemin (arka plan)
    
    # Parametreler: (x, y), yariçap, renk(BGR), kalinlik (-1 içi dolu)
    # 1 TL benzeri (Büyük)
    cv2.circle(original_image, (200, 200), 60, (192, 192, 192), -1)
    # 50 Kuruş benzeri (Orta)
    cv2.circle(original_image, (500, 150), 50, (192, 192, 192), -1)
    # 25 Kuruş benzeri (Küçük)
    cv2.circle(original_image, (350, 400), 40, (192, 192, 192), -1)
    # Birkaç tane daha ekleyelim
    cv2.circle(original_image, (650, 450), 60, (192, 192, 192), -1) # Başka bir 1 TL
    cv2.circle(original_image, (150, 450), 40, (192, 192, 192), -1) # Başka bir 25 Krş
    
    # Sentetik resmi gerçekçi yapmak için biraz gürültü ekleyelim
    noise = np.random.normal(0, 15, original_image.shape).astype(np.uint8)
    original_image = cv2.add(original_image, noise)

# Orijinal görüntünün kopyasını alalım (üzerine çizim yapmak için)
output_image = original_image.copy()

show_images([original_image], ["Orijinal Görüntü"], 1, 1)

# %% [markdown]
# ## HÜCRE 3: Ön İşlem (Grayscale ve Blur)
# Renk kanallarından kurtulmak için görüntüyü Gri Tonlamaya (Grayscale) çeviriyoruz.
# Ardından Gaussian Blur uygulayarak detayları ve gürültüleri (noise) hafifletip 
# sadece belirgin şekillerin (paraların) kalmasını sağlıyoruz.

# %%
# 1. Gri Seviyeye Çevirme (Manuel Matematiksel Yöntem)
# cv2 resimleri BGR formatında okuduğu için kanalları ayırıyoruz.
B, G, R = original_image[:, :, 0], original_image[:, :, 1], original_image[:, :, 2]
# Geleneksel Parlaklık (Luma) formülü: Y = 0.299*R + 0.587*G + 0.114*B
gray_image = (0.299 * R + 0.587 * G + 0.114 * B).astype(np.uint8)

# 2. Gürültü Azaltma (Gaussian Blur - Manuel Kernel Üretimi ile)
# Gaussian Blur'ın arkasındaki matematiksel formülü (Çan Eğrisi) yazarak kendi filtremizi üretiyoruz.
kernel_size = 11
sigma = 2.0
# -5'ten +5'e kadar (11 elemanlı) bir ızgara (grid) oluşturuyoruz.
ax = np.arange(-kernel_size // 2 + 1., kernel_size // 2 + 1.)
xx, yy = np.meshgrid(ax, ax)
# 2 Boyutlu Gauss (Çan Eğrisi) Formülü:
kernel = np.exp(-(xx**2 + yy**2) / (2. * sigma**2))
# Matrisin toplamı 1 olsun diye normalize ediyoruz (Aksi halde resim parlar veya kararır)
kernel = kernel / np.sum(kernel)

# Ürettiğimiz bu matematiksel filtreyi konvolüsyon (convolution) işlemi ile resme uyguluyoruz.
# (Döngüleri elle yazmak Python'da dakikalar süreceği için sadece çarpma adımını cv2.filter2D'ye devrediyoruz)
blurred_image = cv2.filter2D(gray_image, -1, kernel)

show_images([gray_image, blurred_image], ["Gri Tonlama (Grayscale)", "Bulanıklaştırma (Gaussian Blur)"], 1, 2)

# %% [markdown]
# ## HÜCRE 4: Arka Planı Ayırma (Thresholding / Eşikleme)
# Otsu'nun Binarization yöntemini kullanarak paraları arka plandan ayırıyoruz.
# Otsu yöntemi, histogramı inceleyerek eşik değerini otomatik olarak belirler.
# Sonuç siyah ve beyaz piksellerden oluşan ikili (binary) bir görüntüdür.

# %%
# Threshold (Eşikleme) işlemi (Manuel NumPy Mantığı ile). 
# Arka plan ile paraları ayırmak için görüntünün ortalama parlaklığını (mean) kullanıyoruz.
threshold_value = int(np.mean(blurred_image)) - 10 

# Yeni bir boş (siyah) resim matrisi oluşturuyoruz.
thresh_image = np.zeros_like(blurred_image)
# Arka plan siyah, paralar beyaz olsun diye "Ters (Inverse) Threshold" yapıyoruz:
# Resimdeki pikseller eşik değerinden KOYU ise (para) orayı BEYAZ (255) yap.
thresh_image[blurred_image < threshold_value] = 255
# Resimdeki pikseller eşik değerinden AÇIK ise (arka plan) orayı SİYAH (0) yap.
thresh_image[blurred_image >= threshold_value] = 0

show_images([thresh_image], ["Otsu Eşikleme Sonucu (Binary)"], 1, 1)

# %% [markdown]
# ## HÜCRE 5: Morfolojik İşlemler (Morphological Operations - Manuel)
# "Closing" (Kapatma) işlemi, sırasıyla Genişletme (Dilation) ve Aşındırma (Erosion) işlemidir.
# Bunu cv2.morphologyEx kullanmak yerine matris konvolüsyonu ile manuel yapıyoruz.
# Paranın içindeki motifleri (yazıları) birleştirmek için bu işlemi 3 kere (iterations=3) tekrarlıyoruz.

# %%
kernel_size = 5
kernel = np.ones((kernel_size, kernel_size), np.float32)

# 1. Dilation (Genişletme) - 3 İterasyon
# Matrisi dolaştırıp değdiği yerde tek bir beyaz (255) piksel bile varsa orayı beyaz yaparız.
dilated_image = thresh_image.copy()
for _ in range(3):
    dilated_32 = cv2.filter2D(dilated_image.astype(np.float32), -1, kernel)
    temp = np.zeros_like(thresh_image)
    temp[dilated_32 > 0] = 255
    dilated_image = temp

# 2. Erosion (Aşındırma) - 3 İterasyon
# Matrisi dolaştırıp SADECE tüm pikseller beyazsa orayı beyaz bırakırız.
morph_image = dilated_image.copy()
max_sum = kernel_size * kernel_size * 255  # Tüm piksellerin beyaz olması durumu
for _ in range(3):
    eroded_32 = cv2.filter2D(morph_image.astype(np.float32), -1, kernel)
    temp = np.zeros_like(thresh_image)
    # Float (küsürat) hatalarını önlemek için >= max_sum * 0.99 kullanıyoruz
    temp[eroded_32 >= max_sum * 0.99] = 255
    morph_image = temp

show_images([thresh_image, morph_image], ["Eşikleme (Öncesi)", "Morfolojik Kapatma (Manuel Sonrası)"], 1, 2)

# %% [markdown]
# ## HÜCRE 6: Kenar Çıkarma (Edge Detection - Manuel Sobel Filtresi ile)
# Canny hazır algoritması yerine, resmin X ve Y eksenindeki türevlerini (gradyanlarını)
# alan matematiksel Sobel Matrislerini kendimiz yazıp uyguluyoruz. (Kenarlar türevin zirve yaptığı yerlerdir)

# %%
# X ve Y yönleri için Sobel Türev Matrisleri (Görüntü İşleme Teorisi)
sobel_x = np.array([[-1, 0, 1],
                    [-2, 0, 2],
                    [-1, 0, 1]], dtype=np.float32)

sobel_y = np.array([[-1, -2, -1],
                    [ 0,  0,  0],
                    [ 1,  2,  1]], dtype=np.float32)

# X ve Y yönündeki türevleri al (Kenarları bul)
grad_x = cv2.filter2D(morph_image.astype(np.float32), -1, sobel_x)
grad_y = cv2.filter2D(morph_image.astype(np.float32), -1, sobel_y)

# İki yönlü türevin büyüklüğünü (Magnitude) Pisagor teoremi ile birleştir: sqrt(x^2 + y^2)
magnitude = np.sqrt(grad_x**2 + grad_y**2)

# Maksimum değer 255 olacak şekilde normalize et ve görüntü formatına (uint8) çevir
edges_image = np.uint8(255 * magnitude / np.max(magnitude))

show_images([edges_image], ["Manuel Sobel ile Kenar Bulma"], 1, 1)

# %% [markdown]
# ## HÜCRE 7: Kontur Bulma ve Çap (Alan) Hesaplama
# Resimdeki beyaz alanların (paraların) dış sınırlarını (konturlarını) buluyoruz.
# Her kontur için;
# 1. Alanına bakarak çok küçük veya çok büyük gürültüleri eliyoruz.
# 2. Daireselliğini (Circularity) kontrol edebiliriz (uzun ince şekiller para olamaz).
# 3. Minimum sarmalayan çemberi (MinEnclosingCircle) çizip ÇAPINI hesaplıyoruz.

# %%
# cv2.findContours fonksiyonu sınır noktalarını dizi olarak döndürür
contours, hierarchy = cv2.findContours(morph_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

min_coin_area = 500  # Piksel cinsinden minimum para alanı
coin_count = 0

for i, contour in enumerate(contours):
    area = cv2.contourArea(contour)
    
    # Eğer alan çok küçükse bu bir gürültüdür, atla.
    if area < min_coin_area:
        continue
        
    coin_count += 1
    
    # 1. Parayı çevreleyen en küçük daireyi bul (Merkez ve Yarıçap)
    (x, y), radius = cv2.minEnclosingCircle(contour)
    center = (int(x), int(y))
    radius = int(radius)
    diameter = radius * 2  # Çap = Yarıçap * 2
    
    # 2. Orijinal görüntü üzerine daireyi (yeşil renkle) çiz
    cv2.circle(output_image, center, radius, (0, 255, 0), 3)
    
    # 3. Paranın merkezine kırmızı bir nokta koy
    cv2.circle(output_image, center, 2, (0, 0, 255), 3)
    
    # 4. Paranın sıra numarasını ve piksel cinsinden çapını yazdır
    text = f"Para {coin_count}: {diameter}px"
    cv2.putText(output_image, text, (int(x) - 40, int(y) - 10), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
    
    print(f"Tespit Edilen {text}")

print(f"\nToplam bulunan bozuk para sayısı: {coin_count}")

# Sonuçları gösterelim
show_images([original_image, output_image], ["Orijinal", f"Bulunan Paralar (Toplam: {coin_count})"], 1, 2)

# Analizi kaydetmek isterseniz
cv2.imwrite("sonuc_resmi.jpg", output_image)
print("\nİşlem tamamlandı. Sonuç 'sonuc_resmi.jpg' olarak kaydedildi.")
