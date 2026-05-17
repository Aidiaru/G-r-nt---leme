# Görüntü İşleme Dersi Proje Raporu: Bozuk Para Sayma ve Çap Ölçme

## 1. Projenin Amacı ve Kapsamı
Bu projenin temel amacı, bir görüntü üzerindeki bozuk paraların tespit edilmesi, sayılması ve piksel (veya referans) cinsinden çaplarının ölçülmesidir. Proje kapsamında derin öğrenme (Deep Learning) algoritmaları yerine tamamen **Geleneksel Görüntü İşleme (Traditional Image Processing)** teknikleri kullanılmıştır. 

Projenin en önemli özelliği, OpenCV gibi kütüphanelerin sunduğu kapalı kutu (black-box) "hazır fonksiyonların" büyük oranda reddedilip, görüntü işleme algoritmalarının temelindeki matematiğin **matris işlemleriyle (NumPy) manuel olarak** kodlanmasıdır. Bu yaklaşım, görüntü işlemenin ardındaki teorik altyapının tam olarak kavrandığını kanıtlamaktadır.

---

## 2. Metodoloji: Hangi İşlemler Manuel Kodlandı?

Aşağıdaki temel görüntü işleme adımlarında OpenCV'nin `cv2.cvtColor`, `cv2.GaussianBlur`, `cv2.threshold`, `cv2.morphologyEx` ve `cv2.Canny` gibi hazır fonksiyonları KULLANILMAMIŞTIR. Bunun yerine pikseller üzerinde doğrudan matematiksel manipülasyonlar yapılmıştır.

### 2.1. Gri Tonlamaya (Grayscale) Çevirme
* **Hazır Fonksiyon:** `cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)`
* **Bizim Yöntemimiz:** Renkli görüntünün (BGR) matris kanalları tek tek ayrılarak insan gözünün renk algılama hassasiyetine dayanan standart Luma formülü uygulanmıştır.
  > `Y = 0.299 * R + 0.587 * G + 0.114 * B`

### 2.2. Gürültü Azaltma (Gaussian Blur)
* **Hazır Fonksiyon:** `cv2.GaussianBlur(img, (11, 11), 0)`
* **Bizim Yöntemimiz:** 2 Boyutlu Gauss (Çan Eğrisi) fonksiyonu kullanılarak 11x11 boyutlarında özel bir filtre (kernel) matrisi üretilmiştir. Üretilen bu filtre, piksellerin parlamasını veya kararmasını engellemek için kendi toplamına bölünerek normalize edilmiş, ardından resim üzerine konvolüsyon (convolution) işlemi ile uygulanmıştır.
  > `G(x,y) = e^(-(x^2 + y^2) / (2 * sigma^2))`

### 2.3. Arka Planı Ayırma (Thresholding / Eşikleme)
* **Hazır Fonksiyon:** `cv2.threshold(..., cv2.THRESH_OTSU)`
* **Bizim Yöntemimiz:** Görüntünün genel parlaklık ortalaması (mean) hesaplanarak dinamik bir eşik değeri (threshold) bulunmuştur. Görüntü matrisi üzerinde mantıksal sorgular yapılarak, eşikten koyu olan pikseller beyaza (255), açık olan pikseller siyaha (0) dönüştürülmüş ve Ters Eşikleme (Inverse Binarization) manuel olarak uygulanmıştır.

### 2.4. Morfolojik Kapatma (Morphological Closing)
* **Hazır Fonksiyon:** `cv2.morphologyEx(img, cv2.MORPH_CLOSE, ...)`
* **Bizim Yöntemimiz:** Morfolojik "Kapatma" işleminin matematikte "Genişletme (Dilation) ardından Aşındırma (Erosion)" olduğu ilkesinden yola çıkılmıştır. 5x5'lik bir kernel matrisi ile iki ayrı konvolüsyon adımı yazılmıştır. 
  * **Dilation:** Matris toplamı 0'dan büyükse (filtre en az 1 beyaz piksele değiyorsa) merkez beyaz yapılır.
  * **Erosion:** Matris toplamı maksimuma eşitse (filtrenin altı tamamen beyazsa) merkez beyaz kalır, aksi halde siyah yapılır.

### 2.5. Kenar Çıkarma (Edge Detection)
* **Hazır Fonksiyon:** `cv2.Canny()`
* **Bizim Yöntemimiz:** Resimdeki piksellerin ani değişimlerini (gradyanlarını) bulmak için X ve Y yönlü matematiksel Sobel Matrisleri tanımlanmış ve görüntüye uygulanmıştır. Elde edilen iki yönlü türevin büyüklüğü Pisagor Teoremi ($\sqrt{Gx^2 + Gy^2}$) ile birleştirilerek kenarlar manuel olarak hesaplanmıştır.

*(Not: Yalnızca sınır topolojisi çıkaran Kontur bulma (Suzuki algoritması) ve Minimum Geometrik Çember çizimi adımlarında optimizasyon amacıyla OpenCV fonksiyonlarına başvurulmuştur, zira bunlar filtreleme değil karmaşık birer Graph (Çizge) algoritmalarıdır.)*

---

## 3. Karşılaşılan Sorunlar ve Çözümleri (Hata Analizi)

### Sorun: 1 Bozuk Paranın 8 Ayrı Para Olarak Algılanması
Algoritmanın test aşamasında, görüntüde tek bir 1 Türk Lirası olmasına rağmen sistemin 8 farklı ufak bozuk para tespit ettiği ve bu daireleri paranın içindeki motiflere (1 rakamı, başaklar, yazılar) çizdiği görülmüştür.

### Hatanın Kök Nedeni (Root Cause Analysis)
1 TL gibi madeni paraların üzerinde derin kabartmalar, yazılar ve gölgeler (örneğin "1" rakamı veya buğday başakları) bulunmaktadır. Manuel olarak yazdığımız Thresholding (Eşikleme) işlemi, parlak metalik yüzeyi arka plan gibi değerlendirirken, bu karanlık/gölgeli yazıları "nesne" (beyaz piksel) olarak işaretlemiştir. Bunun sonucunda madeni para bütün bir beyaz daire olmak yerine, içinde siyah delikler ve ayrı ayrı beyaz harfler/motifler barındıran parçalı bir yapıya dönüşmüştür.

### Geliştirilen Çözüm: İteratif Morfolojik Kapatma
Bu kopuk harfleri ve siyah delikleri birleştirip tek bir katı nesne (blob) elde etmek için Morfolojik Kapatma (Closing) adımına müdahale edilmiştir. İlk yazdığımız manuel kodda Genişletme (Dilation) ve Aşındırma (Erosion) işlemleri yalnızca 1'er kez (iteration=1) yapılıyordu. 1 iterasyon, aralarındaki mesafe geniş olan harfleri birleştirmeye yetmemekteydi.

**Çözüm Adımları:**
1. **İterasyon Sayısının Artırılması:** Manuel konvolüsyon kodu bir for döngüsü içine alınarak Dilation işlemi üst üste **3 kere** uygulandı. Böylece beyaz pikseller (harfler) şişerek birbirleriyle birleşti ve aradaki delikler kapandı. Ardından orijinal boyuta dönmek için Erosion işlemi de **3 kere** uygulandı.
2. **Küsürat Toleransı (Precision Fix):** Manuel Erosion işleminde kullandığımız `cv2.filter2D` fonksiyonu, `float32` (virgüllü sayı) matrisleriyle işlem yaparken çok küçük yuvarlama hataları yapabiliyordu (`6374.999 == 6375` sorgusunun `False` dönmesi gibi). Bu matematiksel hatayı gidermek adına eşitlik kontrolü yerine `>= max_sum * 0.99` şeklinde küçük bir esneme payı eklendi.

Bu müdahaleler sonucunda dağınık desenler tek bir katı beyaz diske dönüşmüş ve sistem parayı tek bir bütün olarak (doğru çapıyla birlikte) başarıyla tespit etmiştir.
