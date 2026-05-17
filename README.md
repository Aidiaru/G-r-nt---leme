# Bozuk Para Sayma ve Çap Ölçme (Görüntü İşleme Dersi Projesi)

Bu proje, Görüntü İşleme dersi kapsamında geliştirilmiştir. Derin öğrenme (Deep Learning) veya hazır makine öğrenimi algoritmaları **kullanılmamış**, temel görüntü işleme algoritmalarının matematiği mümkün olduğunca **sıfırdan NumPy matris işlemleriyle** yazılmıştır.

---

## Proje Özeti

Sisteme verilen bir bozuk para görseli üzerinde aşağıdaki işlemler sırasıyla uygulanır:
1. Görüntü gri tonlamaya çevrilir (Luma formülü ile).
2. Gauss bulanıklaştırması uygulanır (Çan Eğrisi kernel'ı manuel üretilerek).
3. Piksel eşikleme (Thresholding) ile arka plan ve paralar birbirinden ayrılır.
4. Morfolojik Kapatma (Dilation + Erosion döngüleri) ile paranın üzerindeki delikler/yazılar doldurulur.
5. Sobel türevi ile kenarlar çizilir.
6. Konturlar bulunarak her para sayılır ve piksel cinsinden çapı ölçülür.

---

## Kullanılan Teknolojiler

| Kütüphane | Kullanım Amacı |
|---|---|
| **OpenCV (`cv2`)** | Görüntü okuma/yazma, kontur bulma, görselleştirme |
| **NumPy (`numpy`)** | Tüm manuel matris/piksel matematiksel işlemleri |
| **Matplotlib** | Ara adımları görselleştirme |

---

## Algoritma Adımları

### Adım 1: Gri Tonlama (Grayscale) — Manuel
`cv2.cvtColor` **kullanılmadı.** BGR kanalları ayrılarak standart Luma formülü piksel piksel uygulandı:

```
Y = 0.299 * R + 0.587 * G + 0.114 * B
```

### Adım 2: Gaussian Blur — Manuel Kernel Üretimi
`cv2.GaussianBlur` **kullanılmadı.** Gauss Çan Eğrisi formülü ile 11×11'lik bir kernel matrisi manuel oluşturuldu, normalize edildi ve `cv2.filter2D` ile konvolüsyon uygulandı:

```
G(x,y) = exp( -(x² + y²) / (2 * σ²) )
```

### Adım 3: Eşikleme (Thresholding) — Manuel
`cv2.threshold` **kullanılmadı.** Görüntünün piksel ortalaması (mean) alınarak dinamik bir eşik değeri üretildi. NumPy mantıksal sorgularla (boolean masking) ikili (binary) görüntü elde edildi.

### Adım 4: Morfolojik Kapatma — Manuel
`cv2.morphologyEx` **kullanılmadı.** "Closing = Dilation + Erosion" ilkesi döngülerle uygulandı:

- **Dilation (3 iterasyon):** Kernel içinde en az 1 beyaz piksel varsa merkez piksel beyaz yapılır. Harfler ve boşluklar şişerek birbirine kavuşur.
- **Erosion (3 iterasyon):** Kernel içindeki tüm pikseller beyazsa merkez korunur, aksi halde siyah yapılır. Şişen bölge orijinal boyutuna döner ama aradaki delikler artık kapalıdır.

> **Not:** Bu adımda 3 iterasyon kullanılması kritik önem taşır. Az iterasyonda paranın üzerindeki yazılar (1 rakamı, TÜRK LİRASI vb.) birbirine bağlanamaz ve algoritma her deseni ayrı bir para olarak saymaya başlar.

### Adım 5: Kenar Çıkarma (Edge Detection) — Manuel Sobel
`cv2.Canny` **kullanılmadı.** X ve Y yönleri için Sobel türev matrisleri tanımlanarak görüntüye uygulandı. İki yönlü gradyan büyüklüğü Pisagor teoremi ile birleştirildi:

```
|G| = sqrt(Gx² + Gy²)
```

### Adım 6: Kontur Bulma ve Çap Ölçümü
Bu adımda topolojik bir çizge (graph) algoritması (Suzuki, 1985) gerektirdiği için `cv2.findContours` ve `cv2.minEnclosingCircle` kullanılmıştır. Her para için:
- Minimum sarmalayan çember hesaplanır.
- Çap = 2 × yarıçap (piksel cinsinden) olarak ölçülür ve görüntü üzerine yazdırılır.

---

## Nasıl Çalıştırılır?

### Gereksinimleri Yükle
```bash
pip install -r requirements.txt
```

### Kodu Çalıştır
```bash
python coin_counter.py
```

Eğer kendi bozuk para fotoğrafınızı kullanmak istiyorsanız, `coin_counter.py` dosyasının içindeki şu satırı güncelleyin:

```python
image_path = 'kendi_paraniz.jpg'
```

Dosya bulunamazsa kod otomatik olarak 5 sentetik daireden oluşan test görüntüsü üretir.

---

## VS Code / Google Colab ile Hücre Hücre Çalıştırma

Dosya, `# %%` etiketleriyle Jupyter Notebook formatında hücrelere bölünmüştür. VS Code'da her `# %%` satırının üzerinde beliren **Run Cell** butonuna tıklayarak adım adım ilerleyebilirsiniz. Tüm hücreleri çalıştırmak için `Ctrl+Shift+P` → **Jupyter: Run All Cells** komutunu kullanabilirsiniz.

---

## Detaylı Metodoloji ve Hata Analizi

Algoritmanın tasarım kararları, karşılaşılan sorunlar ve Morfolojik Kapatma iterasyon hatasının kök neden analizi için bkz: **[Proje_Raporu.md](./Proje_Raporu.md)**
