# ml-classification-benchmark

Tablo verisi üzerinde sınıflandırma problemleri için tekrarlanabilir bir model karşılaştırma çalışması. Aynı protokol iki veri setine uygulanır: lojistik regresyondan gradient boosting ve XGBoost'a kadar on sınıflandırıcı; ön işleme, dengesizlik yönetimi, 5 katlı çapraz doğrulama, hiperparametre ayarı ve hold-out değerlendirmesi ile.

## Veri setleri

| Görev | Kaynak | Örnek sayısı | Hedef | Not |
|---|---|---|---|---|
| Öğrenci performansı | [UCI id=320](https://archive.ics.uci.edu/dataset/320/student+performance) | 395 | `G3 >= 10` → geçti | Veri `ucimlrepo` ile indirilir |
| Ergen ruh sağlığı | Teen Mental Health Dataset (CSV) | 1200 | `depression_label` | Pozitif sınıf yalnızca 31 örnek (%2.6) |

Ergen ruh sağlığı CSV dosyası repoya dahil değildir. Kullanmak için `data/` klasörüne koyun.

## Yöntem

1. **Veri hazırlama.** Sayısal değişkenler medyan ile doldurulup `RobustScaler` ile ölçeklenir. Kategorik değişkenler sabit değerle doldurulup one-hot kodlanır. Tüm adımlar sklearn `ColumnTransformer` içinde tanımlıdır.
2. **Dengesizlik.** SMOTE, pipeline içinde yalnızca eğitim katlarına uygulanır. Ölçekleme ve kodlama da aynı şekilde yalnızca eğitim katlarına fit edilir.
3. **Çapraz doğrulama.** Stratified 5 katlı CV ile ROC-AUC, PR-AUC, kesinlik, duyarlılık ve F1 (ortalama ± standart sapma) hesaplanır.
4. **Hold-out ve ayarlama.** Verinin %20'si test için ayrılır. Dört model (Logistic Regression, Random Forest, XGBoost, SVM) yalnızca eğitim verisi üzerinde GridSearch ile ayarlanır. Ardından üç modelin soft voting topluluğu kurulur.
5. **Eşik seçimi.** Karar eşiği (Youden J) yalnızca eğitim verisinin out-of-fold tahminlerinden seçilir ve test setine olduğu gibi uygulanır.

## Veri sızıntısına karşı önlemler

- Öğrenci verisinde `G1` ve `G2` dönem notları çıkarılmıştır. Bu notlar `G3` ile neredeyse aynı bilgiyi taşıdığı için modeli kopyaya dönüştürürdü.
- Hiçbir ön işleme, SMOTE veya eşik seçimi test verisini görmez.
- Metrik seçimi dengesizliğe göre yapılmıştır. Ergen ruh sağlığı verisinde doğruluk yanıltıcıdır (%97.4 de "depresyon yok" tahmin etmekle elde edilir), bu yüzden PR-AUC birincil sıralama ölçütüdür.

## Kurulum

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Kullanım

```bash
python main.py student
python main.py mental-health --data data/Teen_Mental_Health_Dataset.csv
```

Çıktılar `results/<görev>/` altına yazılır:

- `cross_validation.csv`: 5 katlı CV sonuçları (ortalama ve standart sapma)
- `holdout_test.csv`: hold-out test metrikleri ve kullanılan eşikler
- `roc_pr_curves.png`: ROC ve Precision-Recall eğrileri
- `confusion_matrices.png`: her model için karmaşıklık matrisi

### Ön çalışma: notebook sonuçları (5 katlı CV + SMOTE)

Bu sonuçlar projenin ilk notebook çalışmasından gelmektedir. Karar eşiği tüm veri üzerinde seçildiği için kesinlik ve F1 değerleri iyimser olabilir. PR-AUC bu çalışmada hesaplanmamıştır. Bu sonuçlar yukarıdaki hold-out protokolüyle doğrudan karşılaştırılamaz.

| Model | ROC-AUC | Kesinlik | Duyarlılık | F1 |
|---|---|---|---|---|
| Neural Network | 0.9780 | 0.2439 | 0.9677 | 0.3896 |
| SVM | 0.9763 | 0.2344 | 0.9677 | 0.3774 |
| ExtraTrees | 0.9601 | 0.1667 | 0.9355 | 0.2829 |
| XGBoost | 0.9589 | 0.2180 | 0.9355 | 0.3537 |
| Gradient Boosting | 0.9254 | 0.1656 | 0.8387 | 0.2766 |
| Voting Classifier | 0.9205 | 0.1898 | 0.8387 | 0.3095 |

## Sınırlılıklar

- Ergen ruh sağlığı verisinde yalnızca 31 pozitif örnek vardır. Hold-out test kümesinde birkaç pozitif kalır, bu yüzden tek bir bölünmenin metrikleri oynaktır. Bu nedenle çapraz doğrulama sonuçları da raporlanır.
- Bu çalışma bir makine öğrenmesi karşılaştırmasıdır. Klinik tanı veya karar desteği için kullanılamaz.
- Hold-out ayarı tek bir bölünme üzerinde yapılmıştır. İç içe çapraz doğrulama, daha sağlam bir tahmin için bir sonraki adım olabilir.

## Kaynaklar

- Cortez, P., & Silva, A. (2008). *Using Data Mining to Predict Secondary School Student Performance.*
- Chawla, N. V., et al. (2002). *SMOTE: Synthetic Minority Over-sampling Technique.* JAIR.
- Youden, W. J. (1950). *Index for rating diagnostic tests.* Cancer.
- Scikit-learn, imbalanced-learn ve XGBoost belgeleri.
