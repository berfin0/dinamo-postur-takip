import cv2
import numpy as np
import mediapipe as mp
import os
import time
from plyer import notification

# Python 3.13 uyumlu kurulumlar
BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

def aci_hesapla(a, b, c):
    a = np.array(a) 
    b = np.array(b) 
    c = np.array(c) 
    radyan = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    aci = np.abs(radyan * 180.0 / np.pi)
    if aci > 180.0:
        aci = 360 - aci
    return aci

model_adi = "pose_landmarker_full.task"
if not os.path.exists(model_adi):
    print(f"HATA: {model_adi} dosyası bulunamadı!")
    exit()

options = PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_adi),
    running_mode=VisionRunningMode.VIDEO
)

# --- SAYAÇ VE ANALİTİK DEĞİŞKENLERİ ---
kambur_kare_sayaci = 0        
bildirim_gonderildi = False   
DURUS_ESIK_ACISI = 140        
HEDEF_KAMBUR_KARE_SINIRI = 300 

# Yarışma Raporu İstatistikleri
toplam_dik_kare = 0
toplam_kambur_kare = 0
toplam_gonderilen_bildirim = 0
program_baslangic_zamani = time.time()

kamera = cv2.VideoCapture(0)
print("Dinamo Analitik Postür Takip Sistemi Aktif!")

with PoseLandmarker.create_from_options(options) as landmarker:
    while True:
        ret, kare = kamera.read()
        if not ret:
            break

        kare = cv2.flip(kare, 1) 
        h, w, _ = kare.shape
        rgb_kare = cv2.cvtColor(kare, cv2.COLOR_BGR2RGB)
        mp_görüntü = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_kare)
        zaman_damgasi = int(kamera.get(cv2.CAP_PROP_POS_MSEC))
        tespit_sonucu = landmarker.detect_for_video(mp_görüntü, zaman_damgasi)

        durum = "Analiz Ediliyor..."
        renk = (255, 255, 255)

        if tespit_sonucu.pose_landmarks:
            for landmarks in tespit_sonucu.pose_landmarks:
                
                # Çift taraflı eklem analizi
                sol_kulak = [int(landmarks[7].x * w), int(landmarks[7].y * h)]
                sol_omuz = [int(landmarks[11].x * w), int(landmarks[11].y * h)]
                sol_yer = [sol_omuz[0], sol_omuz[1] + 100]
                sol_aci = aci_hesapla(sol_kulak, sol_omuz, sol_yer)

                sag_kulak = [int(landmarks[8].x * w), int(landmarks[8].y * h)]
                sag_omuz = [int(landmarks[12].x * w), int(landmarks[12].y * h)]
                sag_yer = [sag_omuz[0], sag_omuz[1] + 100]
                sag_aci = aci_hesapla(sag_kulak, sag_omuz, sag_yer)

                postur_acisi = (sol_aci + sag_aci) / 2.0

                # --- İSTATİSTİK VE DURUM KONTROLÜ ---
                if postur_acisi < DURUS_ESIK_ACISI:
                    durum = "KAMBUR (DIKKAT!)"
                    renk = (0, 0, 255) 
                    kambur_kare_sayaci += 1
                    toplam_kambur_kare += 1 # Analitik için say
                    
                    kalan_saniye = int((HEDEF_KAMBUR_KARE_SINIRI - kambur_kare_sayaci) / 30) + 1
                    if kalan_saniye > 0:
                        cv2.putText(kare, f"Uyariya: {kalan_saniye}s", (10, 120), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
                    
                    if kambur_kare_sayaci >= HEDEF_KAMBUR_KARE_SINIRI and not bildirim_gonderildi:
                        notification.notify(
                            title="🚨 Duruş Uyarısı!",
                            message="10 saniyedir duruşunuz bozuk. Lütfen dik oturun.",
                            app_name="Dinamo Postür",
                            timeout=4
                        )
                        bildirim_gonderildi = True
                        toplam_gonderilen_bildirim += 1 # Bildirim sayısını artır
                else:
                    durum = "DIK DURUS (TEBRIKLER)"
                    renk = (0, 255, 0) 
                    kambur_kare_sayaci = 0
                    bildirim_gonderildi = False
                    toplam_dik_kare += 1 # Analitik için say

                # Ekran Çizimleri
                cv2.line(kare, tuple(sol_kulak), tuple(sol_omuz), renk, 3)
                cv2.line(kare, tuple(sag_kulak), tuple(sag_omuz), renk, 3)
                cv2.line(kare, tuple(sol_omuz), tuple(sag_omuz), renk, 2)

                cv2.circle(kare, tuple(sol_kulak), 5, (255, 0, 0), -1)
                cv2.circle(kare, tuple(sag_kulak), 5, (255, 0, 0), -1)
                cv2.circle(kare, tuple(sol_omuz), 5, (255, 0, 0), -1)
                cv2.circle(kare, tuple(sag_omuz), 5, (255, 0, 0), -1)

                cv2.putText(kare, f"Denge Acisi: {int(postur_acisi)} Derece", (10, 40), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, renk, 2)

        # Arayüze anlık performans yüzdesini de ekleyelim
        toplam_analiz_kare = toplam_dik_kare + toplam_kambur_kare
        if toplam_analiz_kare > 0:
            dik_durus_yuzdesi = int((toplam_dik_kare / toplam_analiz_kare) * 100)
            cv2.putText(kare, f"Genel Skor: %{dik_durus_yuzdesi} Dik", (10, 160), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 165, 0), 2)

        cv2.putText(kare, f"Durum: {durum}", (10, 80), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, renk, 2)
        
        cv2.imshow("Dinamo Postur Takip - Analitik Mod", kare)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

# --- PROGRAM KAPANIRKEN RAPOR OLUŞTURMA ---
kamera.release()
cv2.destroyAllWindows()

toplam_sure = int(time.time() - program_baslangic_zamani)
toplam_analiz = toplam_dik_kare + toplam_kambur_kare

print("\n" + "="*40)
print("       📊 DİNAMO POSTÜR PERFORMANS RAPORU       ")
print("="*40)
print(f"⏱️ Toplam Çalışma Süresi  : {toplam_sure} saniye")
if toplam_analiz > 0:
    skor = int((toplam_dik_kare / toplam_analiz) * 100)
    print(f"🎯 Genel Dik Duruş Skoru : %{skor}")
    print(f"🟢 Sağlıklı (Dik) Kare   : {toplam_dik_kare}")
    print(f"🔴 Riskli (Kambur) Kare  : {toplam_kambur_kare}")
else:
    print("🎯 Genel Dik Duruş Skoru : Analiz verisi toplanamadı.")
print(f"🚨 Toplam Uyarı Bildirimi : {toplam_gonderilen_bildirim}")
print("="*40 + "\n")