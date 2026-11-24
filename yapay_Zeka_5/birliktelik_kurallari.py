# -*- coding: utf-8 -*-
"""
Yapay Zeka Teknikleri - Birliktelik Kuralı Madenciliği (Association Rule Mining)
Veri seti : basket.csv (market sepetleri, 14.963 işlem, 167 ürün) - başlıksız CSV
Algoritma : Apriori, FP-Growth, Eclat, FP-Max
Ölçütler  : Support, Confidence, Lift (+ Leverage, Conviction), çalışma süresi, bellek

Kurulum   : pip install mlxtend pandas matplotlib
"""
import time
import tracemalloc
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import Counter

try:
    # Dinamik yükleme, mlxtend kurulu olmayan ortamlarda editörün
    # "import could not be resolved" uyarısını üretmesini engeller.
    from importlib import import_module

    _preprocessing = import_module("mlxtend.preprocessing")
    _frequent_patterns = import_module("mlxtend.frequent_patterns")
    TransactionEncoder = _preprocessing.TransactionEncoder
    apriori = _frequent_patterns.apriori
    fpgrowth = _frequent_patterns.fpgrowth
    fpmax = _frequent_patterns.fpmax
    association_rules = _frequent_patterns.association_rules
except ModuleNotFoundError as exc:
    if exc.name == "mlxtend" or exc.name.startswith("mlxtend."):
        raise RuntimeError(
            "Bu program için mlxtend gereklidir. "
            "Kurmak için: python -m pip install mlxtend"
        ) from exc
    raise

DOSYA = "basket.csv"
MIN_SUP = 0.0003     # ana karşılaştırma için minimum support (yaklaşık 5 işlem)
MIN_CONF = 0.20      # ana karşılaştırma için minimum confidence
MAX_LEN = 4          # en fazla 4 ürünlük kümeler
TEKRAR = 3           # süre ölçümü için tekrar sayısı

# ------------------------------------------------------------------ 1) Veri
# Dosyada başlık satırı yok: her satır bir sepet, boş hücreler atlanır, tekrar eden ürünler silinir
ham = pd.read_csv(DOSYA, header=None, dtype=str, keep_default_na=False)
islemler = []
for satir in ham.values.tolist():
    urunler = sorted({u.strip() for u in satir if u.strip() != ""})
    if urunler:
        islemler.append(urunler)

te = TransactionEncoder()
df = pd.DataFrame(te.fit(islemler).transform(islemler), columns=te.columns_)
n_islem, n_urun = df.shape
yogunluk = df.values.sum() / (n_islem * n_urun)
uzunluk = Counter(len(t) for t in islemler)

print(f"İşlem sayısı: {n_islem} | Ürün sayısı: {n_urun} | Yoğunluk: {yogunluk:.6f}")
print("Toplam satın alınan ürün:", int(df.values.sum()))
print("En sık 5 ürün:\n", df.sum().sort_values(ascending=False).head(5).to_string())
print("Sepet uzunluğu dağılımı:", dict(sorted(uzunluk.items())))
print(f"Ortalama sepet uzunluğu: {np.mean([len(t) for t in islemler]):.2f}")

# En sık 15 ürün grafiği (mutlak ve göreli)
en_sik = df.sum().sort_values(ascending=False).head(15)
fig, ax = plt.subplots(1, 2, figsize=(14, 5))
ax[0].bar(en_sik.index, en_sik.values, color="tab:red"); ax[0].set_title("Mutlak Ürün Frekansı (ilk 15)")
ax[1].bar(en_sik.index, en_sik.values / n_islem, color="lightseagreen"); ax[1].set_title("Göreli Ürün Frekansı (ilk 15)")
for a in ax:
    a.tick_params(axis="x", rotation=75)
plt.tight_layout(); plt.savefig("urun_frekansi.png", dpi=150); plt.close()

# ------------------------------------------------------------------ 2) Eclat (kendi gerçeklememiz)
def eclat(df_bool, min_support, max_len):
    """Dikey (tid-list) formatta derinlik öncelikli Eclat. Her ürün için sepetleri bit maskesi olarak tutar."""
    n = len(df_bool)
    min_sayi = int(np.ceil(min_support * n))
    tid = {}
    for urun in df_bool.columns:
        mask = 0
        for i in np.flatnonzero(df_bool[urun].values):
            mask |= 1 << int(i)
        tid[urun] = mask
    popcount = lambda x: bin(x).count("1")
    sik = [(u, m, popcount(m)) for u, m in tid.items()]
    sik = [x for x in sik if x[2] >= min_sayi]
    sik.sort(key=lambda x: x[2])
    sonuc = []

    def ara(onek, adaylar):
        for i, (urun, mask, sayi) in enumerate(adaylar):
            yeni = onek + (urun,)
            sonuc.append((sayi / n, frozenset(yeni)))
            if len(yeni) < max_len:
                alt = []
                for urun2, mask2, _ in adaylar[i + 1:]:
                    m = mask & mask2
                    s = popcount(m)
                    if s >= min_sayi:
                        alt.append((urun2, m, s))
                if alt:
                    ara(yeni, alt)
    ara((), sik)
    return pd.DataFrame(sonuc, columns=["support", "itemsets"])

ALGORITMALAR = {
    "Apriori":   lambda d, s: apriori(d, min_support=s, use_colnames=True, max_len=MAX_LEN),
    "FP-Growth": lambda d, s: fpgrowth(d, min_support=s, use_colnames=True, max_len=MAX_LEN),
    "Eclat":     lambda d, s: eclat(d, s, MAX_LEN),
    "FP-Max":    lambda d, s: fpmax(d, min_support=s, use_colnames=True, max_len=MAX_LEN),
}

def olc(ad, sup):
    """Süreyi (TEKRAR çalıştırmanın ortalaması) ve tepe belleği döndürür."""
    sureler = []
    for _ in range(TEKRAR):
        t0 = time.perf_counter()
        sonuc = ALGORITMALAR[ad](df, sup)
        sureler.append(time.perf_counter() - t0)
    tracemalloc.start()
    ALGORITMALAR[ad](df, sup)
    _, tepe = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return sonuc, float(np.mean(sureler)), tepe / 1e6

# ------------------------------------------------------------------ 3) Ana karşılaştırma
print(f"\n=== Ana karşılaştırma: min_support={MIN_SUP}, max_len={MAX_LEN} ===")
sonuclar, satirlar = {}, []
for ad in ALGORITMALAR:
    sonuc, sure, bellek = olc(ad, MIN_SUP)
    sonuclar[ad] = sonuc
    boyut = sonuc["itemsets"].apply(len).value_counts().to_dict()
    satirlar.append({"Algoritma": ad, "Sık Küme Sayısı": len(sonuc),
                     "1'li": boyut.get(1, 0), "2'li": boyut.get(2, 0),
                     "3'lü": boyut.get(3, 0), "4'lü": boyut.get(4, 0),
                     "Süre (sn)": round(sure, 4), "Bellek (MB)": round(bellek, 2)})
ozet = pd.DataFrame(satirlar)
print(ozet.to_string(index=False))
ozet.to_csv("birliktelik_ozet.csv", index=False)

# Üç algoritma (Apriori, FP-Growth, Eclat) tüm sık kümeleri bulur; sonuçları aynı mı?
kume = {ad: set(sonuclar[ad]["itemsets"]) for ad in ["Apriori", "FP-Growth", "Eclat"]}
ayni = kume["Apriori"] == kume["FP-Growth"] == kume["Eclat"]
print("\nApriori, FP-Growth ve Eclat aynı sık kümeleri buldu mu?:", ayni)
maks = set(sonuclar["FP-Max"]["itemsets"])
print("FP-Max kümelerinin hepsi sık kümeler içinde mi?:", maks.issubset(kume["FP-Growth"]),
      f"| Maksimal küme sayısı: {len(maks)} / Tüm sık küme: {len(kume['FP-Growth'])}")

# ------------------------------------------------------------------ 4) Kurallar (3 algoritmanın ortak sık kümelerinden)
sik = sonuclar["FP-Growth"]
kurallar = association_rules(sik, metric="confidence", min_threshold=MIN_CONF)
kurallar["antecedents"] = kurallar["antecedents"].apply(lambda s: ", ".join(sorted(s)))
kurallar["consequents"] = kurallar["consequents"].apply(lambda s: ", ".join(sorted(s)))
kurallar = kurallar[["antecedents", "consequents", "support", "confidence", "lift", "leverage", "conviction"]].round(4)
kurallar = kurallar.sort_values("lift", ascending=False).reset_index(drop=True)
print(f"\n=== Kurallar (confidence >= {MIN_CONF}) === Toplam kural: {len(kurallar)}")
print("Ortalama support/confidence/lift:", kurallar[["support", "confidence", "lift"]].mean().round(4).to_dict())
print("Lift > 1 olan kural sayısı:", int((kurallar["lift"] > 1).sum()))
print("\nLift'e göre ilk 10 kural:")
print(kurallar.head(10).to_string(index=False))
kurallar.head(50).to_csv("birliktelik_kurallar_top50.csv", index=False)
print("\nSupport'a göre ilk 10 kural:")
print(kurallar.sort_values("support", ascending=False).head(10).to_string(index=False))

# Dağılım grafiği (support - lift, renk = confidence)
plt.figure(figsize=(7, 5))
sc = plt.scatter(kurallar["support"], kurallar["lift"], c=kurallar["confidence"], cmap="viridis", s=18, alpha=0.8)
plt.colorbar(sc, label="Confidence"); plt.xscale("log")
plt.xlabel("Support (log)"); plt.ylabel("Lift"); plt.title("Kurallar: Support - Lift (renk = Confidence)")
plt.tight_layout(); plt.savefig("kurallar_scatter.png", dpi=150); plt.close()

# ------------------------------------------------------------------ 5) Örnek: slayttaki gibi RHS = whole milk, supp=0.0002, conf=0.8, maxlen=4
print("\n=== Örnek (sunumdaki ayar): min_support=0.0002, min_confidence=0.8, max_len=4, sağ taraf = whole milk ===")
sik2 = fpgrowth(df, min_support=0.0002, use_colnames=True, max_len=4)
k2 = association_rules(sik2, metric="confidence", min_threshold=0.8)
k2 = k2[k2["consequents"].apply(lambda s: s == frozenset({"whole milk"}))].copy()
k2["count"] = (k2["support"] * n_islem).round().astype(int)
k2["antecedents"] = k2["antecedents"].apply(lambda s: ", ".join(sorted(s)))
k2 = k2[["antecedents", "support", "confidence", "lift", "count"]].sort_values(["lift", "support"], ascending=False).round(4)
print("Kural sayısı:", len(k2))
print(k2.head(15).to_string(index=False))
k2.to_csv("birliktelik_whole_milk_kurallari.csv", index=False)

# ------------------------------------------------------------------ 6) Support değerine göre performans
print("\n=== Minimum support'a göre çalışma süresi (sn) ===")
destekler = [0.01, 0.005, 0.001, 0.0005, 0.0003]
perf = []
for sup in destekler:
    for ad in ALGORITMALAR:
        t0 = time.perf_counter()
        r = ALGORITMALAR[ad](df, sup)
        perf.append({"min_support": sup, "Algoritma": ad, "Süre (sn)": round(time.perf_counter() - t0, 4), "Küme Sayısı": len(r)})
perf = pd.DataFrame(perf)
tablo = perf.pivot(index="min_support", columns="Algoritma", values="Süre (sn)").loc[destekler]
print(tablo.to_string())
perf.to_csv("birliktelik_performans.csv", index=False)

plt.figure(figsize=(7, 4.5))
for ad in ALGORITMALAR:
    p = perf[perf["Algoritma"] == ad]
    plt.plot(p["min_support"], p["Süre (sn)"], "o-", label=ad)
plt.xscale("log"); plt.yscale("log"); plt.gca().invert_xaxis()
plt.xlabel("Minimum support (log)"); plt.ylabel("Süre (sn, log)")
plt.title("Minimum support - çalışma süresi"); plt.legend(); plt.grid(alpha=0.3)
plt.tight_layout(); plt.savefig("birliktelik_sure.png", dpi=150); plt.close()

print("\nKaydedilen dosyalar: birliktelik_ozet.csv, birliktelik_kurallar_top50.csv, birliktelik_whole_milk_kurallari.csv, "
      "birliktelik_performans.csv, urun_frekansi.png, kurallar_scatter.png, birliktelik_sure.png")
