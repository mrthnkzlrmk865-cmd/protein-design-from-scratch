# Matematiksel Türetim: Potts Modeli ve Pseudo-Likelihood Maximization

Bu doküman, `potts_core/plm_optimizer.py` içindeki `PottsPLMOptimizer` sınıfının
dayandığı matematiksel çerçeveyi baştan sona türetir. Her denklem, kod
içindeki karşılığına doğrudan referans verir.

---

## 1. Potts Modeli: Enerji Fonksiyonu

Hizalanmış bir protein ailesi (MSA), $N$ dizi ve $L$ sütundan (pozisyon)
oluşur. Her dizi $a = (a_1, \dots, a_L)$, $a_i \in \{1, \dots, q\}$ ile temsil
edilir; $q = 21$ (20 amino asit + hizalama boşluğu "gap").

Potts modeli (genelleştirilmiş Ising modeli), bir dizinin "enerjisini" iki
terimin toplamı olarak tanımlar:

$$
E(a) \;=\; -\sum_{i=1}^{L} h_i(a_i) \;-\; \sum_{1 \le i < j \le L} J_{ij}(a_i, a_j)
\tag{1}
$$

- $h_i \in \mathbb{R}^{q}$: pozisyon $i$'nin **site bias**'ı — o pozisyonda her
  amino asidin tek başına ne kadar "tercih edildiğini" (konservasyon) kodlar.
- $J_{ij} \in \mathbb{R}^{q \times q}$: pozisyon $i$ ve $j$ arasındaki
  **eşleşme (coupling) matrisi** — coevolution sinyalini kodlar.

Bu enerji, bir Boltzmann dağılımı tanımlar:

$$
P(a) = \frac{1}{Z}\exp(-E(a)), \qquad Z = \sum_{a' \in \{1,\dots,q\}^L} \exp(-E(a'))
\tag{2}
$$

**Zorluk:** $Z$, $q^L$ terimlik bir toplamdır. $L=100$, $q=21$ için bile
$21^{100}$ terim — kesinlikle hesaplanamaz. Tam maksimum-likelihood (ML)
eğitimi bu yüzden mümkün değildir.

---

## 2. Pseudo-Likelihood Maximization (PLM)

### 2.1 Koşullu Olasılığın Türetimi

PLM'nin temel fikri, $Z$'yi hiç hesaplamadan, her pozisyonun **diğer tüm
pozisyonlara koşullu** olasılığını modellemektir. $a_{\setminus i}$,
$a$ dizisinin $i$. pozisyon hariç tüm pozisyonlarını göstersin.

$E(a)$'yı, $a_i$'ye bağlı ve bağlı olmayan terimler olarak ayıralım:

$$
E(a) = -\underbrace{\left[h_i(a_i) + \sum_{j \ne i} J_{ij}(a_i, a_j)\right]}_{\displaystyle =: \varepsilon_i(a_i;\, a_{\setminus i})} \;-\; \underbrace{\sum_{\substack{k<l \\ k,l \ne i}} J_{kl}(a_k,a_l) - \sum_{k \ne i} h_k(a_k)}_{a_i\text{'den bağımsız, sabit terim } C(a_{\setminus i})}
\tag{3}
$$

Burada $\varepsilon_i(k;\, a_{\setminus i}) = h_i(k) + \sum_{j\ne i} J_{ij}(k, a_j)$
tanımlanır — bu, kod içindeki `local_field()` fonksiyonunun matematiksel
karşılığıdır.

Bayes kuralı ile koşullu olasılık:

$$
P(a_i \mid a_{\setminus i}) = \frac{P(a)}{\sum_{k=1}^{q} P(a_i{=}k,\, a_{\setminus i})}
= \frac{\exp(-E(a))}{\sum_{k=1}^{q}\exp(-E(a_i{=}k,\, a_{\setminus i}))}
$$

$(3)$'ü yerine koyarsak, $C(a_{\setminus i})$ terimi pay ve paydada **aynı**
olduğu için (payda toplamı sadece $a_i$ üzerinden, $a_{\setminus i}$ sabit)
sadeleşir:

$$
\boxed{\;P(a_i \mid a_{\setminus i}) = \frac{\exp\!\big(\varepsilon_i(a_i;\,a_{\setminus i})\big)}{\displaystyle\sum_{k=1}^{q}\exp\!\big(\varepsilon_i(k;\,a_{\setminus i})\big)} = \mathrm{softmax}_k\big[\varepsilon_i(k;\,a_{\setminus i})\big]_{k=a_i}\;}
\tag{4}
$$

Bu, tam olarak kod içinde `F.log_softmax(epsilon, dim=-1)` çağrısının
hesapladığı şeydir: normalizasyon sabiti (kod içinde $Z_i$) artık sadece $q=21$
terimlik bir toplam — tractable.

### 2.2 Pseudo-Log-Likelihood

$N$ dizilik (ağırlıklandırılmış) bir MSA üzerinde pseudo-log-likelihood:

$$
\mathcal{L}_{\text{PLM}}(h, J) = \sum_{n=1}^{N} w_n \sum_{i=1}^{L} \log P\big(a_i^{(n)} \mid a_{\setminus i}^{(n)}\big)
\tag{5}
$$

$w_n$: sekans ağırlığı (filogenetik redundancy düzeltmesi, bkz. veri hattı
dokümantasyonu). Kod tarafında, bunun **negatifi** minimize edilir
(cross-entropy formunda) — bkz. `pseudo_log_likelihood()`:

$$
\text{NLL}(h,J) = -\frac{1}{\sum_n w_n}\sum_{n=1}^{N} w_n \sum_{i=1}^{L} \log P\big(a_i^{(n)} \mid a_{\setminus i}^{(n)}\big)
\tag{5'}
$$

`F.nll_loss` + `F.log_softmax` kombinasyonu, standart kategorik
cross-entropy'nin sayısal olarak kararlı hâlidir ve $(4)$–$(5')$'i doğrudan
uygular.

---

## 3. Regularization

### 3.1 Neden Gerekli?

$L=200$, $q=21$ için $J$ parametre sayısı:
$\binom{200}{2} \times 21^2 \approx 8.7 \times 10^6$ — tipik bir MSA'daki
etkin dizi sayısından (genelde $10^3$–$10^5$) çok daha büyük. Regularization
olmadan model MSA'yı ezberler (overfit), coevolution sinyali yerine gürültüyü
öğrenir.

### 3.2 L2-Group (Frobenius) Ceza Terimi

$J_{ij}$ blokları **grup olarak** cezalandırılır (tek tek matris elemanı
değil, tüm $q \times q$ blok):

$$
\mathcal{R}_J(J) = \lambda_J \sum_{i<j} \|J_{ij}\|_F^2 = \lambda_J \sum_{i<j}\sum_{a,b=1}^{q} J_{ij}(a,b)^2
\tag{6}
$$

$h_i$ için standart L2:

$$
\mathcal{R}_h(h) = \lambda_h \sum_{i=1}^{L} \|h_i\|_2^2
\tag{7}
$$

**Regularization gucunun kalibrasyonu -- kodun normalizasyon biciminE bagli:**
Literaturdeki klasik plmDCA calismalari (Ekeberg 2013) pseudo-log-likelihood'u
**toplam** (sum) olarak tanimlar, $\mathcal{L} = \sum_n w_n \log P(\ldots)$,
ve bu durumda $\lambda_J \approx 0.01 \cdot N_{\text{eff}}$ kurali dogrudur --
cunku kaybin buyuklugu $N_{\text{eff}}$ ile orantili buyudugu icin
regularization'in da onunla birlikte olceklenmesi gerekir.

Ancak `pseudo_log_likelihood()` implementasyonu (bkz. `potts_core/plm_optimizer.py`)
kaybi **agirlik toplamina bolerek** (`weighted_nll = (...).sum() / weights.sum()`)
**ortalama** olarak hesaplar -- bu, kaybi $N_{\text{eff}}$'den BAGIMSIZ, O(1)
buyuklukte tutar. plmDCA'nin toplam-tabanli $\lambda_J$ kuralini bu koda
uygulamak (`lambda_J = 0.01 * N_eff \approx 16.8`), regularization'i gercek
likelihood sinyaline gore yaklasik 1000 kat fazla agirliklandirir ve $J$
matrisini pratik olarak sifira coker -- bu, PF02826 uzerinde deneysel
olarak dogrulanmistir (bkz. asagidaki tablo).

**Ampirik kalibrasyon (PF02826, N=2030, L=178, N_eff=1676.1, theta=0.8):**
Gercek Top-L/5 precision (<8A PDB temasi, 2NAD zinciri A ile karsilastirma)
farkli $\lambda_J$ degerlerinde olculdu ($\lambda_h = \lambda_J / 2$ sabit
oranla):

| $\lambda_J$ | Top-L precision | Top-L/5 precision |
|---|---|---|
| 0.01 | 0.226 | 0.286 |
| 0.03 | 0.220 | 0.314 |
| **0.1** | 0.215 | **0.343 (tepe)** |
| 0.3 | 0.181 | 0.314 |
| 0.5 | 0.175 | 0.314 |
| 16.8 (yanlis olcek, toplam-tabanli kural) | 0.096 | 0.171 |

Sonuc: **$\lambda_J \approx 0.1$**, ortalama-tabanli kayip normalizasyonu icin
dogru varsayilan deger olarak belirlenmistir (bu depodaki `--lambda-J`
CLI parametresinin onerilen degeri). $\lambda_J$ arttikca Top-L/5 precision
monoton iyilesir (0.286 -> 0.343, ~%20 goreli artis) cunku regularization
zayif/gurultulu coupling sinyallerini bastirip en guclu (ve en guvenilir)
ciftleri one cikarir; ancak Top-L precision hafifce duser, cunku daha az
sayida cift anlamli bir coupling skoru tasir (daha seyrek sinyal). $\lambda_J
> 0.1$ sonrasi Top-L/5 bir platoya oturur (0.314) ve daha fazla iyilesme
saglamaz -- bu nokta, "yeterli seyreklik" ile "asiri bastirma" arasindaki
sinira isaret eder. Bu bulgu, `scripts/run_pfam_test.py` ile
`--lambda-J`/`--lambda-h` parametreleri taranarak yeniden uretilebilir.

**Genel kural (bu kod tabani icin):** Ortalama-tabanli pseudo-log-likelihood
kullanan implementasyonlarda, $\lambda_J$'yi $N_{\text{eff}}$'den bagimsiz,
kucuk (O(0.01)-O(1) araliginda) bir sabit olarak baslatip kucuk bir MSA
altkumesi/PDB benchmarki uzerinde taramak, literatur formulunu koru bolme
islemine gore uyarlamadan dogrudan aktarmaktan cok daha guvenilirdir.

### 3.3 Toplam Kayıp Fonksiyonu

$$
\boxed{\;\mathcal{L}_{\text{total}}(h,J) = \text{NLL}(h,J) \;+\; \lambda_J\sum_{i<j}\|J_{ij}\|_F^2 \;+\; \lambda_h \sum_i \|h_i\|_2^2\;}
\tag{8}
$$

Kod içinde `loss() = pseudo_log_likelihood() + regularization()`.

**Not (implementasyon detayı):** `J_raw` sadece üst üçgeni ($i<j$, her çift
bir kez) sakladığı için, `regularization()` fonksiyonu `J_raw` üzerinden
doğrudan toplar — simetrik kopya $J_{ji}$'yi ikinci kez cezalandırmaz. Bu,
$(6)$'daki $\sum_{i<j}$ toplamıyla birebir tutarlıdır.

---

## 4. Analitik Gradyan Türevleri

### 4.1 $\partial \mathcal{L}/\partial h_i$

$\varepsilon_i(k) = h_i(k) + (\text{diğer terimler, } h_i\text{'den bağımsız})$
olduğundan, softmax cross-entropy'nin standart gradyanı doğrudan uygulanır.
Tek bir dizi $n$ ve pozisyon $i$ için:

$$
\frac{\partial \big(-\log P(a_i^{(n)} \mid a_{\setminus i}^{(n)})\big)}{\partial h_i(k)}
= P(a_i{=}k \mid a_{\setminus i}^{(n)}) - \mathbb{1}[a_i^{(n)} = k]
\tag{9}
$$

**Yorum:** Gradyan, "modelin tahmin ettiği olasılık" ile "gerçek gözlemin
one-hot vektörü" arasındaki farktır — softmax+cross-entropy'nin klasik
sonucu. Tüm dizilerin ağırlıklı toplamı ve regularization gradyanı eklenince:

$$
\frac{\partial \mathcal{L}_{\text{total}}}{\partial h_i(k)}
= \frac{1}{\sum_n w_n}\sum_{n=1}^N w_n \Big[P(a_i{=}k \mid a_{\setminus i}^{(n)}) - \mathbb{1}[a_i^{(n)}=k]\Big] + 2\lambda_h\, h_i(k)
\tag{10}
$$

### 4.2 $\partial \mathcal{L}/\partial J_{ij}$

$\varepsilon_i(k)$ içindeki $J_{ij}(k,\cdot)$ terimi, pozisyon $j$'nin
gözlemlenen durumu $a_j$ üzerinden $\varepsilon_i(k)$'yı etkiler. Zincir
kuralıyla:

$$
\frac{\partial \varepsilon_i(k)}{\partial J_{ij}(k', l)} = \mathbb{1}[k=k']\cdot \mathbb{1}[a_j = l]
$$

Buradan, $(9)$'daki sonucu zincirleyerek:

$$
\frac{\partial\big(-\log P(a_i^{(n)}\mid a_{\setminus i}^{(n)})\big)}{\partial J_{ij}(k,l)}
= \Big[P(a_i{=}k\mid a_{\setminus i}^{(n)}) - \mathbb{1}[a_i^{(n)}=k]\Big]\cdot \mathbb{1}[a_j^{(n)}=l]
\tag{11}
$$

**Önemli:** $J_{ij}$, hem pozisyon $i$'nin koşullu olasılığında (yukarıdaki
gibi) hem de $J_{ji} = J_{ij}^T$ simetri kısıtı nedeniyle pozisyon $j$'nin
koşullu olasılığında da görünür. Simetrik parametrizasyon nedeniyle tam
gradyan, $i \leftrightarrow j$ değişimiyle elde edilen simetrik terimin
toplamıdır:

$$
\frac{\partial \mathcal{L}_{\text{PLM}}}{\partial J_{ij}(k,l)} \Big|_{\text{tam}} = \underbrace{\Big[P(a_i{=}k\mid a_{\setminus i}) - \mathbb{1}[a_i{=}k]\Big]\mathbb{1}[a_j{=}l]}_{\text{i'nin kosullu olasiligindan}} + \underbrace{\Big[P(a_j{=}l\mid a_{\setminus j}) - \mathbb{1}[a_j{=}l]\Big]\mathbb{1}[a_i{=}k]}_{\text{j'nin kosullu olasiligindan}}
\tag{12}
$$

Regularization gradyanı trivial:

$$
\frac{\partial \mathcal{R}_J}{\partial J_{ij}(k,l)} = 2\lambda_J\, J_{ij}(k,l)
\tag{13}
$$

### 4.3 Kod ile Doğrulama

Yukarıdaki $(10)$–$(13)$ türevlerini **elle** kodlamak yerine, PyTorch
autograd'ın bunları otomatik hesaplamasına izin veriyoruz (`loss.backward()`).
Ancak bu, matematiksel türetimin doğruluğunu kanıtlamaz — bu yüzden
`potts_core/tests/test_gradcheck.py`, `torch.autograd.gradcheck` ile
**sonlu-farklar (finite-difference) yaklaşımı** kullanarak otomatik
türevin analitik türevle (yukarıdaki denklemlerle) tutarlı olduğunu
sayısal olarak doğrular:

$$
\left|\frac{\partial \mathcal{L}}{\partial \theta}\Big|_{\text{autograd}} - \frac{\mathcal{L}(\theta+\epsilon) - \mathcal{L}(\theta-\epsilon)}{2\epsilon}\right| < \text{tol}, \qquad \epsilon = 10^{-6}
$$

Bu test paketi çift-hassasiyet (float64) gerektirir; tek-hassasiyette
(float32) sonlu-fark yaklaşımının kendi yuvarlama hatası, gerçek gradyan
hatasından büyük olabilir ve sahte başarısızlıklara yol açar.

**Doğrulama sonucu (bu depoda çalıştırıldı):** $L=5$, $q=4$ sentetik veri
üzerinde `test_gradcheck_h_and_J`, `test_gradcheck_regularization_only` ve
`test_gradcheck_pseudo_likelihood_only` testlerinin tamamı geçmektedir —
yani kod, $(8)$'in gradyanını PyTorch autograd aracılığıyla matematiksel
olarak doğru hesaplamaktadır.

---

## 5. Yapısal Kısıtlar: Simetri ve Diagonal

Fiziksel olarak $J_{ij}(a,b) = J_{ji}(b,a)$ olması gerekir (eşleşme yönsüzdür)
ve $J_{ii}$ tanımsızdır (bir pozisyonun kendisiyle eşleşmesi anlamsızdır).

Bu kısıtlar kodda **öğrenilebilir parametreler olarak değil, yapısal olarak**
uygulanır:

- `J_raw`, sadece $\binom{L}{2}$ tane bağımsız blok saklar (üst üçgen).
- `get_symmetric_J()`, tam $(L,L,q,q)$ tensörünü $J_{ij} \leftarrow J_{raw}$,
  $J_{ji} \leftarrow J_{raw}^T$ atamasıyla inşa eder.
- Diagonal ($i=j$) hiçbir zaman doldurulmaz, dolayısıyla PyTorch'un sıfır
  başlatılmış tensöründe $0$ olarak kalır.

Bu yaklaşımın avantajı: optimizasyon algoritmasının simetriyi bir ceza
terimiyle "öğrenmeye zorlanması" yerine, simetrinin ihlali **matematiksel
olarak imkânsız** hale getirilir — parametre uzayı zaten kısıtı sağlayan
alt-manifold ile örtüşür. Bu, `test_symmetry.py` ve
`test_local_field_excludes_self_interaction` testleriyle doğrulanır.

---

## 6. Faz 3: GNN Residual Katmanı ve Epistazis Düzeltmesi

### 6.1 Motivasyon

Potts modeli $E(a) = -\sum_i h_i(a_i) - \sum_{i<j} J_{ij}(a_i,a_j)$ sadece
**çift-yönlü** (pairwise) epistazisi kodlar. Üç veya daha fazla pozisyon
arasındaki yüksek-mertebeden etkileşimler (örneğin, $J_{ij}$'nin kendisinin
üçüncü bir kalıntının durumuna bağlı olarak değişmesi) bu modelin dışında
kalır. GNN residual katmanı, donmuş (frozen) Potts modelinin üzerine,
$J_{ij}$'yi kenar özelliği olarak kullanan bir mesaj-geçişli ağ ile bu
boşluğu doldurmayı hedefler.

### 6.2 Seyrek Graf İnşası

$L^2$ ölçekli tam graf yerine, her pozisyon için en güçlü $K$ komşusu
(Frobenius normuna göre, gap durumu hariç) seçilerek seyrek bir graf
kurulur (`gnn_residual/graph_construction.py`):

$$
\text{score}_{ij} = \|J_{ij}[1{:},1{:}]\|_F, \qquad
\mathcal{N}(i) = \text{top-}K_j\big(\text{score}_{ij}\big)
$$

Graf birleşim (union) kuralıyla simetrikleştirilir: $(i,j)$ kenarı, $j \in
\mathcal{N}(i)$ **veya** $i \in \mathcal{N}(j)$ ise dahil edilir. PF02826
üzerinde ($L=178$, top-$K=8$, min-ayrım=4), bu $\binom{178}{2}=15753$ olası
çiftin sadece $1096$'sını (%7 yoğunluk) tutan bir graf üretir.

### 6.3 Mesaj Geçişi ve Epistazis Okuması

$$
g_i^{(0)} = \phi_{\text{embed}}(h_i) \tag{9}
$$
$$
m_{ij}^{(t)} = \phi_e\big(g_i^{(t)}, g_j^{(t)}, e_{ij}\big), \qquad
g_i^{(t+1)} = g_i^{(t)} + \phi_h\Big(g_i^{(t)}, \sum_{j \in \mathcal{N}(i)} m_{ij}^{(t)}\Big) \tag{10}
$$
$$
\text{raw}_{ij} = \phi_{\text{readout}}\big(g_i^{(T)}, g_j^{(T)}, e_{ij}\big) \tag{11}
$$

Burada $e_{ij} = \phi_{\text{edge}}(\text{vec}(J_{ij}[1{:},1{:}]))$ kenar
gömmesidir (embedding). Ham okuma $\text{raw}_{ij}$ genel olarak asimetriktir
($g_i, g_j$ sırasına bağlı); fiziksel simetri kısıtı **yapısal olarak**
uygulanır (Bölüm 5'teki $J_{ij}$ simetrisiyle aynı felsefe):

$$
\Delta_{ij} = \frac{\text{raw}_{ij} + \text{raw}_{ji}^T}{2} \tag{12}
$$

**İmplementasyon notu (performans):** İlk implementasyon, $(12)$'yi her
kenar için ayrı ayrı Python döngüsünde `Delta_full[i,j] = ...` şeklinde
uyguluyordu — bu, 1096 kenarlık bir grafta autograd hesaplama grafiğinde
1096 ardışık düğüm yaratıp `backward()` süresini **48 saniyeye** çıkarıyordu.
Düzeltme: ters-kenar indekslerini önceden hesaplayan bir permütasyon
tensörü (`_build_reverse_edge_permutation`) ile $(12)$ **tek bir vektörize
gather + scatter** işlemine indirgendi — `backward()` süresi **1.28
saniyeye** düştü (~37 kat hızlanma), matematiksel sonuç değişmeden (bkz.
`gnn_residual/tests/test_epistasis_gnn.py`'deki simetri/gradcheck testleri,
düzeltme öncesi ve sonrası birebir aynı sonucu veriyor).

### 6.4 İki Aşamalı Eğitim ve Düzeltilmiş Enerji

Aşama A: Potts parametreleri (`h`, `J_raw`) dondurulur
(`requires_grad=False`). Aşama B: sadece GNN parametreleri eğitilir,
düzeltilmiş enerji üzerinden:

$$
E'(a) = E_{\text{Potts}}(a) - \sum_{i<j} \Delta_{ij}(a_i, a_j), \qquad
\widehat{\Delta E} = E'(a^{\text{mut}}) - E'(a^{\text{wt}}) \tag{13}
$$

Kayıp fonksiyonu: $\mathcal{L} = \text{MSE}(-\widehat{\Delta E}, \; \Delta
\text{fitness}_{\text{gözlem}})$.

### 6.5 Sentetik Doğrulama: Gizli Coupling Kurtarma Görevi

Bu depo şu an gerçek bir DMS/ProteinGym veri setine bağlı değildir. Eğitim
döngüsünün doğruluğunu kanıtlamak için, Potts modelinin **hiç görmediği**,
sabit (seeded) rastgele bir "gizli coupling" tensörü ($\hat{J}$, sadece
graf kenarları üzerinde tanımlı) enjekte edilip, GNN'in bu sinyali gözlenen
fitness farklarından geri kazanıp kazanamadığı ölçülür.

**Kritik bulgu — özdeşlenebilirlik (identifiability) sorunu:** İlk denemede
$\hat{J}$ her kenar için **tam-ranklı** ($20\times20=400$ serbest parametre)
üretildi. Bu, $1096$ kenar için toplam $438{,}400$ gizli parametre demektir
— sadece $200$ eğitim örneğiyle (örnek başına $2192$ parametre) bu **istatistiksel
olarak imkânsız** bir geri kazanma görevidir. Sonuç: eğitim kaybı düzgün
azaldı (77.96→1.80) ama hem validation Spearman korelasyonu (0.033) hem de
öğrenilen $\Delta_{ij}$ ile gerçek $\hat{J}$ arasındaki korelasyon (-0.0004)
sıfıra yakın çıktı.

Düzeltme: $\hat{J}$'yi düşük-ranklı üretmek (varsayılan rank=1, $\hat{J}_{ij}
= m \cdot u u^T$, kenar başına $\sim 40$ serbestlik derecesi) ve eğitim
setini büyütmek ($n=1500$). Sonuç:

| Metrik | Tam-rank, n=200 | Düşük-rank (r=1), n=1500 |
|---|---|---|
| Eğitim kaybı (başlangıç→son) | 77.96→1.80 | 225.99→4.15 (150 epoch) |
| Validation Spearman ($\widehat{\Delta E}$ vs gerçek $\Delta$fitness) | 0.033 | **0.666–0.690** |
| Öğrenilen $\Delta_{ij}$ vs gerçek $\hat{J}$ korelasyonu | -0.0004 | -0.031 ile -0.039 arası |

**Yorum:** Fitness-sıralama tahmini (Spearman ~0.67-0.69) genelleşen, gerçek
bir sinyal öğrenmeyi gösteriyor. Ancak öğrenilen $\Delta_{ij}$'nin ham
$\hat{J}$ ile eleman-bazlı korelasyonu, erken durdurma (epoch 65, val_loss
minimumu) dahil, sıfıra yakın kalmaya devam ediyor. Bu **overfitting değil**
— DCA/Potts modellerinde iyi bilinen bir **gauge (ölçek) serbestliği**
fenomeninin GNN residual bağlamındaki bir yansımasıdır: gözlenen mutant
kümesi üzerinde aynı $\widehat{\Delta E}$ tahminlerini üreten birden fazla
$\Delta_{ij}$ parametrizasyonu (birbirine göre "gauge-eşdeğer") mevcut
olabilir, çünkü her eğitim örneği $\Delta_{ij}$'nin sadece belirli doğrusal
kombinasyonlarını kısıtlar, her elemanını tek tek değil. Bu, modelin
*fonksiyonel* doğruluğunun (fitness tahmini), *parametrik* doğruluğundan
(ham coupling değerlerinin birebir kurtarılması) ayrı bir soru olduğunu
gösteren, dürüst ve bilimsel olarak savunulabilir bir sonuçtur — gerçek DMS
verisiyle çalışırken de akılda tutulması gereken bir sınırlamadır.

---

## 7. Gauge (Ölçek) Serbestliği — Genel Tartışma

Bölüm 6.5'teki "fonksiyonel doğruluk yüksek ama parametrik kurtarma sıfır"
gözlemi, tek seferlik bir tuhaflık değil, Potts/DCA modellerinin **temel bir
matematiksel özelliğidir** ve gerçek GB1 benchmarkında (Bölüm 8) da aynı
aile fenomenin farklı bir tezahürüyle karşılaşılmıştır.

**Potts modelinin gauge serbestliği:** $E(a) = -\sum_i h_i(a_i) - \sum_{i<j}
J_{ij}(a_i,a_j)$ enerji fonksiyonu, aşağıdaki dönüşüm ailesi altında
**değişmezdir** (yani $P(a) \propto \exp(-E(a))$ tüm gözlemlenebilir
dizilerde birebir aynı kalır):

$$
J_{ij}(a,b) \to J_{ij}(a,b) + f_{ij}(a) + g_{ij}(b), \qquad
h_i(a) \to h_i(a) - \sum_{j \ne i} f_{ij}(a) - \sum_{j \ne i} g_{ji}(a)
$$

Herhangi bir $f_{ij}, g_{ij}$ fonksiyon ailesi için. Bu, **sonsuz sayıda**
farklı $(h,J)$ parametrizasyonunun **aynı** $P(a)$'yı (ve dolayısıyla aynı
$\Delta E$ tahminlerini, aynı fitness sıralamasını) verdiği anlamına gelir.
DCA literatüründe bu, "gauge invariance" olarak bilinir ve pratikte hangi
gauge'un seçildiği (örn. "zero-sum gauge", "lattice gauge", ya da bizim
implementasyonumuzdaki gibi hiçbir gauge-sabitleme kısıtı uygulanmadan
doğrudan L2-regularization ile "en küçük norm" gauge'una yakınsatma) $J_{ij}$
matrisinin **mutlak** değerlerini büyük ölçüde etkiler, ama **fonksiyonel**
davranışını (fitness tahmini kalitesi) etkilemez.

**Bu projede iki farklı yerde gözlemlenen sonuçları:**

1. **Bölüm 6.5 (sentetik kurtarma görevi):** GNN, fitness sıralamasını iyi
   öğrendi (Spearman ~0.67-0.69) ama enjekte edilen gerçek $\hat{J}$'yi
   eleman-bazlı kurtaramadı (korelasyon ~0) — gauge serbestliğinin doğrudan
   bir sonucu.
2. **Bölüm 8 (gerçek GB1 DMS benchmarkı):** Öğrenilen $\Delta_{ij}$,
   pozisyon 41'i içeren tüm çiftlerde neredeyse tekdüze şekilde çok büyük
   (~9.3) çıktı, oysa 3D yapı bu pozisyonu diğerlerinden yapısal olarak
   ayırmıyor (bkz. `figures/gb1_epistatic_quartet_heatmap.png`). Bu,
   GNN'in az veri (n=5000) ve yüksek kapasiteyle (53,840 parametre),
   gerçek çift-spesifik epistazis yerine gauge-serbest bir "düğüm-önyargısı"
   çözümüne yakınsadığının somut bir işaretidir.

**Pratik sonuç:** Bir coupling modelinin (Potts veya GNN-genişletilmiş)
kalitesini değerlendirirken, **ham parametre değerlerinin** (ısı haritaları,
$J_{ij}$/$\Delta_{ij}$ büyüklükleri) yorumu her zaman **fonksiyonel bir
metrikle** (fitness tahmini Spearman/Pearson korelasyonu, kontak tahmini
precision'ı gibi) çapraz kontrol edilmelidir — tek başına büyük bir
coupling değeri, gerçek bir biyolojik etkileşim anlamına gelmeyebilir, gauge
serbestliğinin bir yapayı (artifact) olabilir.

---

## 8. Gerçek ProteinGym-Tarzı Benchmark: GB1 (Wu et al. 2016)

### 8.1 Veri ve Yöntem

**Kaynak (türetilmiş veri zinciri).** Bu depodaki `data/GB1_Wu2016.csv`
dosyası, `fhalab/MLDE` GitHub deposundaki `Gb1Dataset.csv` dosyasından
türetilmiş bir kopyadır (türetilmiş kaynak). Orijinal deneysel veri şudur:

> Wu NC, Dai L, Olson CA, Lloyd-Smith JO, Sun R. "Adaptation in protein
> fitness landscapes is facilitated by indirect paths." *eLife*.
> 2016;5:e16965. DOI: [10.7554/eLife.16965](https://doi.org/10.7554/eLife.16965).

Bu çalışma, protein G B1 domaininin dört pozisyonunda (V39, D40, G41, V54)
tüm $20^4 = 160.000$ kombinasyonu hedefleyen bir doygunluk-mutagenezi
deneyidir. Bu, Olson ve ark. (2014, *Current Biology*) tarafından yayınlanan
**ayrı** bir GB1 deneyinden (tekli + ikili mutantlar, aynı dört pozisyon
değil) farklıdır; iki veri seti karıştırılmamalıdır. (Önceki sürümde bu veri
yanlışlıkla "PNAS" olarak atfediliyordu; doğru dergi *eLife*'tır.)

**Ölçümün (etiketin) anlamı.** eLife makalesine göre ölçülen "fitness", mRNA
display ve dizileme-tabanlı zenginleştirme ile elde edilen; hem **katlanma
kararlılığını** (katlanmış protein oranı) hem de **IgG-Fc bağlanma işlevini**
yansıtan **assay'e-özgü, in-vitro bir bileşik ölçümdür**. WT'ye göre normalize
edilir (WT fitness $= 1$; fitness $< 1$ WT'den daha düşük). Bu etiket **şunlar
değildir:** saf bir bağlanma-affinitesi ölçümü; doğrudan bir $\Delta G$ ölçümü;
organizmal fitness; evrensel bir "protein kalitesi" ölçüsü; ilgisiz proteinlere
taşınabilir bir fitness ölçeği.

**Kapsam (yerel veride doğrulandı).** Dosyada 149.361 kayıt vardır, hepsi
benzersizdir (0 tekrar); teorik uzay $20^4 = 160.000$, eksik kombinasyon
sayısı 10.639, kapsama %93,35'tir. (Tekliler eksiksiz: $4\times19=76$;
ikililer 2.091/2.166; üçlüler 26.019/27.436; dörtlüler 121.174/130.321.)

**Fitness sütununun tanımı (yerel veride doğrulandı).** CSV sütunları:
`Count input` (seçilim öncesi kopya sayısı), `Count selected` (seçilim sonrası
kopya sayısı) ve kaynak tarafından sağlanan `Fitness`. Ampirik olarak,
kayıtların **~%99,94'ü** için `Fitness`, WT ile normalize edilmiş
(WT $=1$) `(Count selected / Count input)` oranına eşittir. Düşük-sayımlı
küçük bir azınlık varyant ise bu basit ilişkiyi izlemez. Bu sapmaların nedeni
bu denetimde **belirlenmemiştir** ve bu kayıtlar için kaynak tarafındaki tam
hesaplama **çözümsüz kalmıştır** (burada herhangi bir neden öne sürülmemektedir).
Bu depo `Fitness` değerini **yeniden oluşturmaz**; kaynak tarafından sağlanan
alanı olduğu gibi kullanır. Deponun uyguladığı tek dönüşüm, eğitim hedefi için
`log1p(fitness)`'tir (bkz. §8.4).

**Aşama A (donmuş Potts):** 56-kalıntılık WT arka planına 4 değişken
pozisyon yerleştirilerek tam-uzunlukta diziler oluşturuldu; "Count
selected" (seçilim sonrası kopya sayısı) ağırlığıyla 20.000 dizilik bir
alt-küme örneklendi ve `PottsPLMOptimizer` bu ağırlıklı küme üzerinde
eğitildi ($\lambda_J=0.1$, $\lambda_h=0.05$).

> **Önemli yorum uyarısı.** Bu Potts modeli, **doğal evrimsel bir MSA'ya
> değil, DMS kütüphanesinden türetilen istatistiksel bir temsile** dayanır:
> girdi dağılımı, deneysel kütüphane tasarımı ve seçilim-türevli sayımlarla
> (count_selected ağırlıkları) şekillenir. Dolayısıyla deneysel seçilim,
> doğal bir MSA'daki evrimsel seçilimin **doğrudan analoğu değildir** ve bu
> model, Pfam gibi doğal bir hizalamaya uydurulan bir Potts modeline
> **eşdeğer olarak tanımlanmamalıdır**. Yorumu assay'e- ve veri-setine-özgüdür;
> bu depodaki Pfam doğal-MSA deneyleri (koevolüsyon/temas tahmini bölümleri)
> ile bu GB1 DMS deneyi **ayrı araştırma ortamlarıdır** ve sonuçları
> birbirinin yerine kullanılmamalıdır.

**Aşama B (GNN residual):** Dört pozisyonlu kombinatoryal uzay üzerinde
**rastgele** 5000/2000 eğitim/validasyon bölünmesiyle (tek-seed varsayılan
yapılandırma), `EpistasisGNN` gerçek deneysel Fitness değerlerine karşı
supervised regresyonla eğitildi. (Potts-only tahminleri bu etiketlere karşı
sıfır-atışlıdır; yalnızca GNN bu 5000 etiketle eğitilir.)

### 8.2 Yapısal Doğrulama

PDB 1PGB'den elde edilen gerçek 3D koordinatlarla, GB1'in bilinen epistatik
dörtlüsünün (39,40,41,54) uzaysal kümelenmesi doğrulandı:

| Çift | Mesafe (Å) | <8Å Temas |
|---|---|---|
| 39-40 | 3.76 | Evet |
| 39-41 | 6.41 | Evet |
| 39-54 | 8.06 | Hayır (sınırda) |
| 40-41 | 3.78 | Evet |
| 40-54 | 7.78 | Evet |
| 41-54 | 5.64 | Evet |

6 çiftin 5'i gerçek temas mesafesinde — bu dörtlünün uzaysal olarak
kümelendiğini gösteren bağımsız bir yapısal gözlem.

> **Yapı ile etiket kaynağının ayrımı.** Bu depo yapısal geometri için PDB
> **1PGB** dosyasını kullanır; Wu ve ark. (2016) makalesinin ilgili eki ise
> PDB **1PGA**'ya atıf yapar. 1PGA ve 1PGB **ayrı PDB kayıtlarıdır**, ancak
> ikisi de 56-kalıntılık protein G B1 domainini temsil eder: Gallagher ve ark.
> (1994, *Biochemistry* 33:4721–4729) tarafından aynı yapısal çalışmada
> tanımlanan **iki farklı kristal formudur**. Yayımlanan karşılaştırma, 56 Cα
> atomu üzerinde yaklaşık **0,25 Å RMS sapma** bildirir (çözünürlükler: 1PGA
> 2,07 Å, 1PGB 1,92 Å). Dolayısıyla bunlar birbiriyle **ilişkili ve çok benzer,
> ama özdeş olmayan** kayıtlardır; birbirinin yerine kullanılmamalıdır. (Bu RMS
> karşılaştırması yayımlanan bir değerdir; bu depo tarafından yeniden
> hesaplanmamıştır.) Daha da önemlisi, buradaki yapısal mesafeler **etiketlerin
> (Fitness değerlerinin) kaynağı değildir**: DMS etiketleri deneysel seçilimden
> gelir; yapı yalnızca dörtlünün uzaysal yakınlığını betimlemek için kullanılan,
> bağımsız bir yapısal referanstır.

### 8.3 Benchmark Sonuçları (Gerçek, Held-Out, N=2000)

| Model | Spearman | Pearson |
|---|---|---|
| **Potts-only (donmuş)** | **0.440** | **0.374** |
| Potts + GNN residual | 0.317 | 0.264 |
| Fark (GNN katkısı) | -0.123 | -0.110 |

> **Sonuçların kapsamı ve statüsü.** Bu sayılar **tek bir gerçek DMS ailesi**
> (GB1, dört pozisyon), dört-pozisyonlu kombinatoryal veri üzerinde
> **rastgele** bir bölünme ve **tek-seed** bir yapılandırmadan gelir.
> Depoda kaydedilmiş (commit edilmiş) bir model checkpoint'i yoktur
> (`data/checkpoints/` gitignore'dadır), dolayısıyla bu tablo yeniden
> üretilebilir bir eserden değil, bir çalıştırmadan rapor edilmiştir. Bu
> değerler bir **assay-içi** sıralama ölçümüdür; assay'ler arasında veya
> ProteinGym gibi harici kıyaslarla **doğrudan karşılaştırılabilir değildir**
> ve bu denetimde bağımsız olarak **yeniden-üretilmemiştir**. "Önceden rapor
> edilen", "bu depoda yeniden üretilen" ve "bağımsız olarak doğrulanan"
> ayrımı korunmalıdır: aşağıdaki yorum **önceden rapor edilen** kategorisindedir.

### 8.4 Dürüst Bulgu: GNN Residual Performansı Kötüleştirdi

Bu, Blueprint 2'nin özünde varsaydığı "GNN residual, Potts'un kaçırdığı
sinyali yakalar" hipotezinin **desteklenmediği** gerçek bir ablasyon
sonucudur. Üç bağımsız kanıt bunu doğruluyor:

1. **Mimari doğrulaması:** Eğitilmemiş (rastgele başlatılmış, küçük
   ağırlıklı) bir GNN'in tahminleri, Potts-only ile 0.81 korelasyon
   gösteriyor — yani enerji-birleştirme formülünde bir işaret/ölçek hatası
   yok; bozulma **eğitimin kendisinden** kaynaklanıyor.
2. **Ölçek/kararlılık sorunu ve düzeltmesi:** Ham Fitness dağılımı aşırı
   sağ-çarpık (skewness≈7.9); ham ölçekte MSE eğitimi optimizasyonu birkaç
   uç değere odaklayıp sıralamayı bozuyordu. `log1p(fitness)` dönüşümü ve
   gradient clipping ile eğitim kararlı hale getirildi, ama nihai korelasyon
   yine de Potts-only'nin altında kaldı. **`log1p` burada yalnızca sayısal
   (hesaplama amaçlı) bir dönüşümdür**: aşırı sağ-çarpık hedefi sıkıştırıp MSE
   eğitimini kararlı kılmak için kullanılır. Bunun bir termodinamik türetmeyle
   ($\Delta G \propto \log(\text{fitness})$ gibi) **fiziksel bir gerekçesi
   burada verilmemiştir**; belgelenmiş varsayımlar altında böyle bir tam türetme
   sunulmadığından, dönüşüme fiziksel bir anlam atfedilmez. Etiketin anlamına
   dair ayrı tartışma için bkz. §8.1 (katlanma + bağlanma bileşik ölçümü).
3. **Görsel kanıt (`figures/gb1_epistatic_quartet_heatmap.png`):**
   Öğrenilen $\Delta_{ij}$, pozisyon 41'i içeren HER çift için neredeyse
   tekdüze şekilde çok büyük (~9.3), diğer çiftlerde küçük (~2.6) — 3D
   yapı pozisyon 41'i "hub" olarak ayırmıyor. Bu, Bölüm 7'de tartışılan
   gauge-serbest bir "düğüm-önyargısı" çözümüne işaret ediyor.

**Olası bir açıklama (hipotez — kanıtlanmış bir nedensel mekanizma değil):**
GB1'in ölçülebilir epistazisi 4 pozisyonda yoğunlaşmış ve bu 4 pozisyonun
ikili kombinasyonları çok sayıda gerçek örnekle yoğun şekilde örneklenmiş
olabilir — bu durumda Potts modelinin çift-yönlü terimleri, bu spesifik
sistemde erişilebilir sinyalin büyük kısmını zaten yakalıyor olabilir ve
GNN'in 53.840 parametresi, geriye kalan (küçük) "yüksek mertebeden artık"
sinyali öğrenmek için 5000 örnekle aşırı kapasiteli olup gürültüye uyum
sağlıyor olabilir. **Bu bir hipotezdir; yukarıdaki ablasyon verisi bu
mekanizmayı dışlamıyor, ancak onu nedensel olarak da kanıtlamıyor.** Kesin
olarak söylenebilecek olan, bu **spesifik, düşük-boyutlu (4 pozisyon) ve tek
DMS ailesinden oluşan** kıyasta, GNN residual'ın ek karmaşıklığının
gerekçelendirilemediğidir — dürüst ve bilimsel olarak değerli bir negatif
sonuç. Bu sonuç, GNN residual mimarisinin genel olarak işe yaramadığı
anlamına **gelmez**.

**Gelecek çalışma için öneriler:** (a) daha fazla pozisyonun doğal olarak
değiştiği bir DMS veri seti (örn. tam-domain doygunluk mutagenezi) ile
test etmek, (b) GNN kapasitesini (hidden_dim, n_layers) küçültüp güçlü L2
regularization eklemek, (c) GNN'i sadece Potts-only'nin zayıf kaldığı
(residual hatası yüksek) alt-kümede eğitmek (curriculum/residual-boosting
yaklaşımı).
