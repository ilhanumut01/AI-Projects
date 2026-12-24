# -*- coding: utf-8 -*-
"""
Yapay Zeka Teknikleri - Optimizasyon Projesi: Kısıtlı Fiyat Optimizasyonu
Veri seti : pricing_optimization.csv (Price, Discounts, Competitor Prices, Sales Volume,
            Return Rate, Storage Cost, Elasticity Index)
Problem   : N ürünün fiyatını, toplam kârı en çoğa çıkaracak şekilde belirle (kısıtlar altında)
Algoritma : Genetik Algoritma (GA), Parçacık Sürü Optimizasyonu (PSO), Benzetilmiş Tavlama (SA)
Adillik   : Üç algoritma da aynı sayıda amaç fonksiyonu değerlendirmesi (EVALS) kullanır,
            her biri 10 bağımsız kez çalıştırılır.

Kurulum   : pip install numpy pandas matplotlib
"""
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ======================================================================== AYARLAR
DOSYA = "pricing_optimization.csv"
N_URUN = 50              # optimize edilecek ürün sayısı (karar değişkeni sayısı)
M_MIN, M_MAX = 0.7, 1.3  # fiyat çarpanı sınırları (mevcut fiyatın %70 - %130'u)
HIZMET_SEVIYESI = 0.85   # kısıt 1: toplam satış hacmi, mevcut hacmin en az %85'i olmalı
KAPASITE = 1.10          # kısıt 2: toplam satış hacmi (tedarik/depo kapasitesi), mevcut hacmin en çok %110'u olabilir
REKABET_ORANI = 1.02     # kısıt 3: ortalama (fiyat / rakip fiyatı) oranı, mevcut oranın en çok %2 üstünde
CEZA = 10.0              # kısıt ihlali ceza katsayısı
EVALS = 12000            # her algoritmanın amaç fonksiyonu değerlendirme bütçesi
CALISMA = 10             # bağımsız çalıştırma sayısı
POP = 60                 # GA popülasyonu / PSO sürü büyüklüğü
SEED = 42

# ======================================================================== 1) VERİ
df = pd.read_csv(DOSYA)
print("Veri boyutu:", df.shape)
print("Satış hacmi - fiyat korelasyonu:", round(df["Sales Volume"].corr(df["Price"]), 4),
      "(veride satış-fiyat ilişkisi yok; talep, veri setindeki esneklik değeriyle modellenecek)")

df["Etkin Fiyat"] = df["Price"] * (1 - df["Discounts"] / 100)                      # indirim sonrası fiyat
df["Birim Marj"] = df["Etkin Fiyat"] * (1 - df["Return Rate (%)"] / 100) - df["Storage Cost"]
kar_orani = (df["Birim Marj"] > 0).mean()
df = df[df["Birim Marj"] > 0]                                                      # zararına satılan ürünleri çıkar
urun = df.sample(n=N_URUN, random_state=SEED).reset_index(drop=True)
print(f"Birim marjı pozitif ürün oranı: {kar_orani:.3f} | Seçilen ürün sayısı: {len(urun)}")

P0 = urun["Etkin Fiyat"].values              # mevcut etkin fiyat
Q0 = urun["Sales Volume"].values.astype(float)   # mevcut satış hacmi
E = urun["Elasticity Index"].values          # fiyat esnekliği
R = urun["Return Rate (%)"].values / 100     # iade oranı
C = urun["Storage Cost"].values              # birim depolama maliyeti
COMP = urun["Competitor Prices"].values      # rakip fiyatı

# ======================================================================== 2) AMAÇ FONKSİYONU
def kar_ve_hacim(M):
    """M: (pop, N) fiyat çarpanları. Talep: Q = Q0 * m^(-esneklik). Kâr = Q * (net birim gelir - depolama)."""
    M = np.atleast_2d(M)
    Q = Q0 * M ** (-E)
    kar = (Q * (P0 * M * (1 - R) - C)).sum(axis=1)
    return kar, Q.sum(axis=1)

def rekabet(M):
    return np.mean(np.atleast_2d(M) * P0 / COMP, axis=1)

KAR0, HAC0 = kar_ve_hacim(np.ones(N_URUN))
KAR0, HAC0 = float(KAR0[0]), float(HAC0[0])
REK0 = float(rekabet(np.ones(N_URUN))[0])

def ihlal(M):
    kar, hac = kar_ve_hacim(M)
    v1 = np.maximum(0, HIZMET_SEVIYESI * HAC0 - hac) / HAC0
    v2 = np.maximum(0, hac - KAPASITE * HAC0) / HAC0
    v3 = np.maximum(0, rekabet(M) - REKABET_ORANI * REK0) / REK0
    return v1 + v2 + v3

def uygunluk(M):
    """Maksimize edilecek değer (kâr - ceza). Tüm algoritmalar bunu kullanır."""
    kar, _ = kar_ve_hacim(M)
    return kar - CEZA * abs(KAR0) * ihlal(M)

# Kısıtsız üst sınır: her ürün için en iyi çarpan (ince ızgara); kısıtlar yok sayılır
izgara = np.linspace(M_MIN, M_MAX, 2001)[:, None]
ust_sinir = float((Q0 * izgara ** (-E) * (P0 * izgara * (1 - R) - C)).max(axis=0).sum())

print(f"\nMevcut toplam kâr (m=1): {KAR0:,.2f} | Mevcut toplam hacim: {HAC0:,.0f}")
print(f"Kısıtsız teorik üst sınır: {ust_sinir:,.2f} (mevcuda göre +%{100*(ust_sinir/KAR0-1):.1f})")

# ======================================================================== 3) ALGORİTMALAR
rng_g = None
def kaydet(ev, best, hist):
    hist.append((ev, best))

def genetik(rng):
    PC, PM, SIGMA, ELIT, TURNUVA = 0.9, 0.10, 0.10, 2, 3
    aralik = M_MAX - M_MIN
    pop = rng.uniform(M_MIN, M_MAX, (POP, N_URUN))
    f = uygunluk(pop); ev = POP; hist = []
    kaydet(ev, f.max(), hist)
    while ev + POP - ELIT <= EVALS:
        sira = np.argsort(-f); elit = pop[sira[:ELIT]].copy(); f_elit = f[sira[:ELIT]]
        # turnuva seçimi
        aday = rng.integers(0, POP, (POP - ELIT, 2, TURNUVA))
        w1 = aday[:, 0][np.arange(POP - ELIT), np.argmax(f[aday[:, 0]], axis=1)]
        w2 = aday[:, 1][np.arange(POP - ELIT), np.argmax(f[aday[:, 1]], axis=1)]
        a, b = pop[w1], pop[w2]
        # BLX-alfa çaprazlama
        alfa = 0.3; lo = np.minimum(a, b); hi = np.maximum(a, b); d = hi - lo
        cocuk = rng.uniform(lo - alfa * d, hi + alfa * d)
        yap = rng.random((POP - ELIT, 1)) < PC
        cocuk = np.where(yap, cocuk, a)
        # Gauss mutasyonu
        mut = rng.random(cocuk.shape) < PM
        cocuk = np.clip(cocuk + mut * rng.normal(0, SIGMA * aralik, cocuk.shape), M_MIN, M_MAX)
        fc = uygunluk(cocuk); ev += POP - ELIT
        pop = np.vstack([elit, cocuk]); f = np.concatenate([f_elit, fc])
        kaydet(ev, f.max(), hist)
    return pop[np.argmax(f)], f.max(), hist

def pso(rng):
    C1, C2, W0, W1 = 1.5, 1.5, 0.9, 0.4
    aralik = M_MAX - M_MIN; vmax = 0.2 * aralik
    x = rng.uniform(M_MIN, M_MAX, (POP, N_URUN)); v = rng.uniform(-vmax, vmax, x.shape) * 0.1
    f = uygunluk(x); ev = POP; hist = []
    pbest, pf = x.copy(), f.copy()
    g = pbest[np.argmax(pf)].copy(); gf = pf.max()
    kaydet(ev, gf, hist)
    it_say = EVALS // POP - 1; it = 0
    while ev + POP <= EVALS:
        w = W0 - (W0 - W1) * it / max(1, it_say - 1)
        r1, r2 = rng.random(x.shape), rng.random(x.shape)
        v = np.clip(w * v + C1 * r1 * (pbest - x) + C2 * r2 * (g - x), -vmax, vmax)
        x = np.clip(x + v, M_MIN, M_MAX)
        f = uygunluk(x); ev += POP; it += 1
        iyi = f > pf
        pbest[iyi], pf[iyi] = x[iyi], f[iyi]
        if pf.max() > gf:
            gf = pf.max(); g = pbest[np.argmax(pf)].copy()
        kaydet(ev, gf, hist)
    return g, gf, hist

def tavlama(rng):
    T0, TSON = 0.05, 1e-5            # sıcaklık (kâr/|mevcut kâr| biriminde)
    aralik = M_MAX - M_MIN
    x = rng.uniform(M_MIN, M_MAX, N_URUN)
    f = float(uygunluk(x)[0]); ev = 1; hist = []
    best, bf = x.copy(), f
    kaydet(ev, bf, hist)
    adim_say = EVALS - 1
    alfa = (TSON / T0) ** (1 / adim_say)
    T = T0
    while ev < EVALS:
        y = x.copy()
        k = rng.integers(1, 6)                                  # her adımda 1-5 değişken oynatılır
        idx = rng.choice(N_URUN, k, replace=False)
        adim = 0.15 * aralik * max(np.sqrt(T / T0), 0.02)
        y[idx] = np.clip(y[idx] + rng.normal(0, adim, k), M_MIN, M_MAX)
        fy = float(uygunluk(y)[0]); ev += 1
        d = (fy - f) / abs(KAR0)
        if d >= 0 or rng.random() < np.exp(d / T):
            x, f = y, fy
            if f > bf:
                best, bf = x.copy(), f
        kaydet(ev, bf, hist)
        T *= alfa
    return best, bf, hist

ALGO = {"Genetik Algoritma (GA)": genetik, "Parçacık Sürü (PSO)": pso, "Benzetilmiş Tavlama (SA)": tavlama}

# ======================================================================== 4) ÇALIŞTIR
GRID = np.arange(POP, EVALS + 1, POP)                 # ortak değerlendirme sayısı ekseni
satirlar, egriler, cozumler = [], {a: [] for a in ALGO}, {}
for ad, fn in ALGO.items():
    for run in range(CALISMA):
        rng = np.random.default_rng(SEED + run)
        t0 = time.perf_counter()
        x, fbest, hist = fn(rng)
        sure = time.perf_counter() - t0
        kar, hac = kar_ve_hacim(x); kar, hac = float(kar[0]), float(hac[0])
        ih = float(ihlal(x)[0])
        ev_arr = np.array([h[0] for h in hist]); b_arr = np.array([h[1] for h in hist])
        idx = np.searchsorted(ev_arr, GRID, side="right") - 1
        egriler[ad].append(np.where(idx >= 0, b_arr[np.clip(idx, 0, None)], np.nan))
        satirlar.append({"Algoritma": ad, "Çalışma": run + 1, "Uygunluk": fbest, "Kâr": kar,
                         "Hacim": hac, "İhlal": ih, "Süre (sn)": sure, "Değerlendirme": int(ev_arr[-1])})
        if ad not in cozumler or fbest > cozumler[ad][0]:
            cozumler[ad] = (fbest, x.copy())
    print(f"{ad} tamamlandı.")

runs = pd.DataFrame(satirlar)
runs.to_csv("optimizasyon_calismalar.csv", index=False)

# ======================================================================== 5) ÖZET
ref = runs["Uygunluk"].max()                          # tüm çalışmalardaki en iyi uygunluk
hedef = (KAR0 + 0.95 * (ref - KAR0))                  # potansiyel iyileşmenin %95'i
ozet = []
for ad in ALGO:
    r = runs[runs["Algoritma"] == ad]
    e = np.array(egriler[ad])
    ulas = []
    for k in range(CALISMA):
        gec = np.flatnonzero(e[k] >= hedef)
        ulas.append(GRID[gec[0]] if len(gec) else np.nan)
    ozet.append({
        "Algoritma": ad,
        "En İyi Kâr": r["Kâr"][r["Uygunluk"].idxmax()],
        "Ortalama Kâr": r["Kâr"].mean(), "Std": r["Kâr"].std(), "En Kötü Kâr": r["Kâr"].min(),
        "İyileşme (%)": 100 * (r["Uygunluk"].mean() / KAR0 - 1),
        "Üst Sınıra Oran (%)": 100 * r["Uygunluk"].mean() / ust_sinir,
        "Uygun Çözüm": f"{int((r['İhlal'] < 1e-6).sum())}/{CALISMA}",
        "Ort. Süre (sn)": r["Süre (sn)"].mean(),
        "%95'e Ulaşma (değerlendirme)": np.nanmean(ulas) if not np.all(np.isnan(ulas)) else np.nan,
    })
ozet = pd.DataFrame(ozet).round(4)
ozet.to_csv("optimizasyon_ozet.csv", index=False)
print(f"\nMevcut kâr: {KAR0:,.2f} | Kısıtsız üst sınır: {ust_sinir:,.2f} | Değerlendirme bütçesi: {EVALS}")
print("\n=== Optimizasyon Sonuçları (10 çalıştırma) ===")
print(ozet.to_string(index=False))

# En iyi çözüm (tüm algoritmalar içinde)
en_ad = max(cozumler, key=lambda a: cozumler[a][0]); xb = cozumler[en_ad][1]
kar_b, hac_b = kar_ve_hacim(xb); print(f"\nEn iyi çözüm: {en_ad}")
print(f"Kâr: {float(kar_b[0]):,.2f} (mevcuda göre +%{100*(float(kar_b[0])/KAR0-1):.2f}) | "
      f"Hacim: {float(hac_b[0]):,.0f} (mevcut {HAC0:,.0f}, oran {float(hac_b[0])/HAC0:.3f}; izinli {HIZMET_SEVIYESI}-{KAPASITE}) | "
      f"Rekabet oranı: {float(rekabet(xb)[0]):.4f} (sınır {REKABET_ORANI*REK0:.4f})")
print("Ortalama fiyat çarpanı:", round(float(xb.mean()), 4),
      "| Fiyatı artırılan ürün sayısı:", int((xb > 1.0).sum()), "/", N_URUN)
yuksek = E > 1
print(f"Esnekliği >1 olan ürünlerde ort. çarpan: {xb[yuksek].mean():.3f} | esnekliği <=1 olanlarda: {xb[~yuksek].mean():.3f}")
pd.DataFrame({"Esneklik": E, "Mevcut Fiyat": P0, "Önerilen Çarpan": xb, "Önerilen Fiyat": P0 * xb,
              "Mevcut Hacim": Q0, "Yeni Hacim": Q0 * xb ** (-E)}).round(4).to_csv("en_iyi_cozum.csv", index=False)

# ======================================================================== 6) GRAFİKLER
ort = {a: np.nanmean(np.array(egriler[a]), axis=0) for a in ALGO}
plt.figure(figsize=(7.5, 4.8))
for a in ALGO:
    plt.plot(GRID, ort[a], label=a)
plt.axhline(KAR0, color="gray", ls=":", label="Mevcut kâr"); plt.axhline(ust_sinir, color="k", ls="--", lw=1, label="Kısıtsız üst sınır")
plt.xlabel("Amaç fonksiyonu değerlendirme sayısı"); plt.ylabel("Uygunluk (kâr - ceza)")
plt.title("Yakınsama eğrileri (10 çalıştırma ortalaması)"); plt.legend(); plt.grid(alpha=0.3)
plt.tight_layout(); plt.savefig("yakinsama.png", dpi=150); plt.close()

plt.figure(figsize=(7, 4.5))
plt.boxplot([runs[runs["Algoritma"] == a]["Kâr"] for a in ALGO])
plt.xticks([1, 2, 3], [a.split("(")[-1][:-1] for a in ALGO])
plt.axhline(KAR0, color="gray", ls=":", label="Mevcut kâr"); plt.axhline(ust_sinir, color="k", ls="--", lw=1, label="Kısıtsız üst sınır")
plt.ylabel("Toplam kâr"); plt.title("10 çalıştırmada elde edilen kâr"); plt.legend(); plt.grid(alpha=0.3)
plt.tight_layout(); plt.savefig("kar_kutu.png", dpi=150); plt.close()

plt.figure(figsize=(7, 4.5))
plt.scatter(E, xb, c=np.where(E > 1, "tab:red", "tab:blue"), s=30)
plt.axhline(1.0, color="gray", ls=":"); plt.axvline(1.0, color="gray", ls=":")
plt.xlabel("Esneklik indeksi"); plt.ylabel("Önerilen fiyat çarpanı")
plt.title(f"En iyi çözüm ({en_ad.split('(')[-1][:-1]}): esneklik - fiyat çarpanı")
plt.tight_layout(); plt.savefig("esneklik_carpan.png", dpi=150); plt.close()

print("\nKaydedilen dosyalar: optimizasyon_ozet.csv, optimizasyon_calismalar.csv, en_iyi_cozum.csv, "
      "yakinsama.png, kar_kutu.png, esneklik_carpan.png")
