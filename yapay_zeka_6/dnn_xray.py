# -*- coding: utf-8 -*-
"""
Yapay Zeka Teknikleri - Derin Sinir Ağı (DNN) ile Göğüs Röntgeni Sınıflandırma
Veri seti : COVID19 + PNEUMONIA + NORMAL Chest X-Ray Image Dataset (Kaggle)
Model     : Tam bağlı (Dense) derin sinir ağı (DNN)  -> MODEL_TIPI = "CNN" yapılırsa küçük bir CNN
Deney     : 3 hiperparametre tek tek değiştirilerek test edilir:
            1) Öğrenme oranı (learning rate)  2) Nöron sayısı  3) Dropout oranı

Kurulum   : pip install tensorflow pandas matplotlib scikit-learn pillow
Kullanım  : Aşağıdaki VERI_KLASORU'nu, indirdiğin klasörün adıyla değiştir ve çalıştır.
"""
import os, time, random
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             classification_report, confusion_matrix)
from sklearn.utils.class_weight import compute_class_weight

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import tensorflow as tf
tf.get_logger().setLevel("ERROR")
from tensorflow.keras import layers, models, callbacks, optimizers

# ======================================================================== AYARLAR
VERI_KLASORU = "veri"      # <-- indirdiğin veri setinin bulunduğu klasör (bu .py dosyasının yanında)
IMG = 64                   # görüntüler IMG x IMG gri tonlamalı boyuta küçültülür
MAX_PER_CLASS = None       # test için hızlı deneme: ör. 300 yaz; None = hepsi
MODEL_TIPI = "DNN"         # "DNN" (Dense) veya "CNN"
EPOCHS = 30
BATCH = 32
SEED = 42
USE_CLASS_WEIGHT = True    # sınıflar dengesizse ağırlıklandır
IMG_UZANTI = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# Temel (baseline) ayar ve denenecek değerler (her seferinde sadece 1 hiperparametre değişir)
TEMEL = dict(lr=1e-3, units=(256, 128), dropout=0.3)
DENEYLER = {
    "Öğrenme Oranı": ("lr",      [1e-2, 1e-3, 1e-4]),
    "Nöron Sayısı":  ("units",   [(64, 32), (256, 128), (512, 256)]),
    "Dropout":       ("dropout", [0.0, 0.3, 0.5]),
}

random.seed(SEED); np.random.seed(SEED); tf.keras.utils.set_random_seed(SEED)

# ======================================================================== 1) VERİYİ OKU
kok = Path(VERI_KLASORU)
if not kok.exists():
    print(f"'{VERI_KLASORU}' klasörü bulunamadı. Bu klasörde şunlar var:", [p.name for p in Path('.').iterdir()])
    raise SystemExit("VERI_KLASORU değerini kendi klasör adınla değiştir.")

# Alt klasörlerin içindeki tüm görselleri bul; sınıf adı = görselin bulunduğu klasörün adı
dosyalar = [p for p in kok.rglob("*") if p.suffix.lower() in IMG_UZANTI]
if not dosyalar:
    raise SystemExit("Klasörde hiç görsel bulunamadı. Yolu kontrol et.")
sayac = pd.Series([p.parent.name for p in dosyalar]).value_counts()
print("Bulunan sınıflar ve görsel sayıları:\n", sayac.to_string())
if len(sayac) != 3:
    print("\nUYARI: 3 sınıf bekleniyordu. Yukarıdaki klasör adlarından 3'ü sınıf değilse "
          "(ör. 'train', 'test') veriyi düzenle ya da VERI_KLASORU'nu bir alt klasöre yönlendir.")

siniflar = sorted(sayac.index.tolist())
etiket_id = {s: i for i, s in enumerate(siniflar)}

secilen, say = [], {s: 0 for s in siniflar}
random.shuffle(dosyalar)
for p in dosyalar:
    s = p.parent.name
    if MAX_PER_CLASS is None or say[s] < MAX_PER_CLASS:
        secilen.append(p); say[s] += 1

X, y, bozuk = [], [], 0
for p in secilen:
    try:
        im = Image.open(p).convert("L").resize((IMG, IMG))
        X.append(np.asarray(im, dtype="float32") / 255.0)
        y.append(etiket_id[p.parent.name])
    except Exception:
        bozuk += 1
X = np.array(X); y = np.array(y)
if bozuk: print("Okunamayan görsel sayısı:", bozuk)
print(f"\nToplam {len(X)} görsel yüklendi | boyut: {X.shape[1]}x{X.shape[2]} | sınıflar: {siniflar}")

if MODEL_TIPI == "CNN":
    X = X[..., np.newaxis]

# Örnek görseller
fig, ax = plt.subplots(len(siniflar), 4, figsize=(8, 2.2 * len(siniflar)))
for i, s in enumerate(siniflar):
    idx = np.flatnonzero(y == i)[:4]
    for j in range(4):
        a = ax[i, j]; a.axis("off")
        if j < len(idx): a.imshow(X[idx[j]].squeeze(), cmap="gray")
        if j == 0: a.set_title(s, fontsize=9, loc="left")
plt.tight_layout(); plt.savefig("orneklem_goruntuler.png", dpi=130); plt.close()

# Eğitim %70 / Doğrulama %15 / Test %15 (sınıf oranları korunarak)
X_tr, X_gec, y_tr, y_gec = train_test_split(X, y, test_size=0.30, stratify=y, random_state=SEED)
X_val, X_te, y_val, y_te = train_test_split(X_gec, y_gec, test_size=0.50, stratify=y_gec, random_state=SEED)
print(f"Eğitim: {len(X_tr)} | Doğrulama: {len(X_val)} | Test: {len(X_te)}")

cw = None
if USE_CLASS_WEIGHT:
    w = compute_class_weight("balanced", classes=np.unique(y_tr), y=y_tr)
    cw = {i: float(v) for i, v in enumerate(w)}

# ======================================================================== 2) MODEL
def model_olustur(units, dropout, lr):
    if MODEL_TIPI == "CNN":
        m = models.Sequential([
            layers.Input((IMG, IMG, 1)),
            layers.Conv2D(32, 3, activation="relu"), layers.MaxPooling2D(),
            layers.Conv2D(64, 3, activation="relu"), layers.MaxPooling2D(),
            layers.Conv2D(128, 3, activation="relu"), layers.MaxPooling2D(),
            layers.Flatten(),
            layers.Dense(units[0], activation="relu"), layers.Dropout(dropout),
            layers.Dense(len(siniflar), activation="softmax")])
    else:
        m = models.Sequential([layers.Input((IMG, IMG)), layers.Flatten()])
        for u in units:
            m.add(layers.Dense(u, activation="relu"))
            m.add(layers.Dropout(dropout))
        m.add(layers.Dense(len(siniflar), activation="softmax"))
    m.compile(optimizer=optimizers.Adam(learning_rate=lr),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return m

# ======================================================================== 3) DENEYLER
onbellek = {}
def calistir(cfg):
    anahtar = (cfg["lr"], tuple(cfg["units"]), cfg["dropout"])
    if anahtar in onbellek:
        return onbellek[anahtar]
    tf.keras.backend.clear_session(); tf.keras.utils.set_random_seed(SEED)
    m = model_olustur(cfg["units"], cfg["dropout"], cfg["lr"])
    es = callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
    t0 = time.perf_counter()
    h = m.fit(X_tr, y_tr, validation_data=(X_val, y_val), epochs=EPOCHS, batch_size=BATCH,
              class_weight=cw, callbacks=[es], verbose=0)
    sure = time.perf_counter() - t0
    tahmin = m.predict(X_te, verbose=0).argmax(axis=1)
    p, r, f, _ = precision_recall_fscore_support(y_te, tahmin, average="macro", zero_division=0)
    en_iyi = int(np.argmin(h.history["val_loss"]))
    sonuc = {
        "Eğitim Acc": h.history["accuracy"][en_iyi], "Doğrulama Acc": h.history["val_accuracy"][en_iyi],
        "Test Acc": accuracy_score(y_te, tahmin), "Precision": p, "Recall": r, "F1-Score": f,
        "Epoch": len(h.history["loss"]), "Süre (sn)": sure,
        "tahmin": tahmin, "hist": h.history, "model": m}
    onbellek[anahtar] = sonuc
    return sonuc

satirlar = []
toplam = sum(len(v) for _, v in DENEYLER.values()) - 2   # temel ayar 3 kez tekrar etmez
print(f"\n{MODEL_TIPI} deneyleri başlıyor (en fazla {toplam} farklı eğitim)...\n")
for grup, (anahtar, degerler) in DENEYLER.items():
    for d in degerler:
        cfg = dict(TEMEL); cfg[anahtar] = d
        r = calistir(cfg)
        ad = f"{d}" if anahtar != "units" else "-".join(map(str, d))
        satirlar.append({"Hiperparametre": grup, "Değer": ad, "Öğrenme Oranı": cfg["lr"],
                         "Nöron": "-".join(map(str, cfg["units"])), "Dropout": cfg["dropout"],
                         **{k: round(v, 4) if isinstance(v, float) else v
                            for k, v in r.items() if k not in ("tahmin", "hist", "model")}})
        print(f"[{grup:14s}] {ad:>9s} | Eğitim {r['Eğitim Acc']:.3f} | Doğr. {r['Doğrulama Acc']:.3f} | "
              f"Test {r['Test Acc']:.3f} | F1 {r['F1-Score']:.3f} | {r['Epoch']} epoch | {r['Süre (sn)']:.1f} sn")

sonuc = pd.DataFrame(satirlar)
sonuc.to_csv("dnn_sonuclari.csv", index=False)
print("\n=== Tüm Sonuçlar ===")
print(sonuc.drop(columns=["Öğrenme Oranı", "Nöron", "Dropout"]).to_string(index=False))

# ======================================================================== 4) EN İYİ AYAR (doğrulama başarısına göre)
en = sonuc.sort_values("Doğrulama Acc", ascending=False, kind="stable").iloc[0]   # seçim sadece doğrulama başarısına göre
en_cfg = dict(lr=float(en["Öğrenme Oranı"]), units=tuple(int(u) for u in str(en["Nöron"]).split("-")),
              dropout=float(en["Dropout"]))
print(f"\nDoğrulama başarısına göre en iyi ayar: {en_cfg}")
r = calistir(en_cfg)
print("\n=== En İyi Ayar - Test Kümesi Sınıflandırma Raporu ===")
rapor = classification_report(y_te, r["tahmin"], target_names=siniflar, digits=4, zero_division=0)
print(rapor)
open("en_iyi_rapor.txt", "w", encoding="utf-8").write(f"En iyi ayar: {en_cfg}\n\n{rapor}")

cm = confusion_matrix(y_te, r["tahmin"])
print("Karışıklık matrisi (satır: gerçek, sütun: tahmin):\n", cm)
plt.figure(figsize=(5, 4.3)); plt.imshow(cm, cmap="Blues"); plt.colorbar()
plt.xticks(range(len(siniflar)), siniflar, rotation=30); plt.yticks(range(len(siniflar)), siniflar)
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
plt.xlabel("Tahmin"); plt.ylabel("Gerçek"); plt.title("Karışıklık Matrisi (en iyi ayar)")
plt.tight_layout(); plt.savefig("karisiklik_matrisi.png", dpi=150); plt.close()

# ======================================================================== 5) GRAFİKLER
# a) En iyi ayarın eğitim eğrileri
h = r["hist"]
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(h["loss"], label="Eğitim"); ax[0].plot(h["val_loss"], label="Doğrulama"); ax[0].set_title("Loss"); ax[0].legend()
ax[1].plot(h["accuracy"], label="Eğitim"); ax[1].plot(h["val_accuracy"], label="Doğrulama"); ax[1].set_title("Accuracy"); ax[1].legend()
for a in ax: a.set_xlabel("Epoch")
plt.tight_layout(); plt.savefig("egitim_egrisi.png", dpi=150); plt.close()

# b) Her hiperparametre grubu için doğrulama accuracy eğrileri
fig, ax = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
for a, (grup, (anahtar, degerler)) in zip(ax, DENEYLER.items()):
    for d in degerler:
        cfg = dict(TEMEL); cfg[anahtar] = d
        hh = calistir(cfg)["hist"]
        a.plot(hh["val_accuracy"], label=("-".join(map(str, d)) if anahtar == "units" else str(d)))
    a.set_title(grup); a.set_xlabel("Epoch"); a.legend()
ax[0].set_ylabel("Doğrulama Accuracy")
plt.tight_layout(); plt.savefig("hiperparametre_egriler.png", dpi=150); plt.close()

# c) Test accuracy / F1 karşılaştırması
fig, ax = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
for a, grup in zip(ax, DENEYLER):
    g = sonuc[sonuc["Hiperparametre"] == grup]; x = np.arange(len(g))
    a.bar(x - 0.2, g["Test Acc"], 0.4, label="Test Accuracy"); a.bar(x + 0.2, g["F1-Score"], 0.4, label="F1-Score")
    a.set_xticks(x); a.set_xticklabels(g["Değer"]); a.set_title(grup)
    lo = max(0, min(g["Test Acc"].min(), g["F1-Score"].min()) - 0.1); a.set_ylim(lo, 1.0)
ax[0].legend(); ax[0].set_ylabel("Skor")
plt.tight_layout(); plt.savefig("hiperparametre_karsilastirma.png", dpi=150); plt.close()

print("\nKaydedilen dosyalar: dnn_sonuclari.csv, en_iyi_rapor.txt, orneklem_goruntuler.png, karisiklik_matrisi.png, "
      "egitim_egrisi.png, hiperparametre_egriler.png, hiperparametre_karsilastirma.png")
