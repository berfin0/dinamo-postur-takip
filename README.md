# Dinamo Akıllı Postür Takip Sistemi

Yapay zeka tabanlı, canlı video akışı üzerinden kullanıcının duruşunu analiz eden ve kamburluk tespit ettiğinde masaüstü bildirimi ile uyaran bir Python projesidir.

##  Özellikler

*   **Yapay Zeka Destekli:** Google MediaPipe kullanarak hassas eklem noktası tespiti.
*   **Çift Taraflı Analiz:** Göz yanılmalarını engellemek için sağ ve sol eklem ortalamasını alır.
*   **Zamanlayıcı:** Anlık hareketleri tolere eder, kesintisiz 10 saniye bozuk duruşta uyarır.
*   **Masaüstü Bildirimleri:** `plyer` kütüphanesi ile sistem tepsisinden görsel uyarı gönderir.
*   **Performans Raporu:** Program kapandığında toplam çalışma süresini ve dik duruş skorunu raporlar.

##  Kurulum ve Çalıştırma

### Gereksinimler

*   Python 3.10+ (Python 3.13 ile test edilmiştir)
*   Kamera (Webcam)

### Kurulum

1.  Bu depoyu bilgisayarınıza indirin veya klonlayın.
2.  Proje klasöründe bir terminal açın.
3.  Gerekli kütüphaneleri kurun:

```bash
pip install opencv-python numpy mediapipe plyer