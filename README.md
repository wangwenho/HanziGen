<div align="center">

![logo](./assets/logo.svg)

# 字生字：漢字字型生成與補全系統

![Release](https://img.shields.io/github/v/release/wangwenho/HanziGen?style=for-the-badge&labelColor=6A5C4D&color=edebe5)
[![ICCE-Taiwan 2026](https://img.shields.io/static/v1?style=for-the-badge&label=ICCE-Taiwan%202026&message=Published&labelColor=6A5C4D&color=edebe5)](https://doi.org/10.1109/ICCE-Taiwan71481.2026.11652402)
![License](https://img.shields.io/github/license/wangwenho/HanziGen?style=for-the-badge&labelColor=6A5C4D&color=edebe5)

</div>

字生字（HanziGen）是一套基於深度學習的漢字生成系統，整合了字型分析、模型訓練、缺字生成到字型封裝的完整流程，以協助設計師加速字型開發與補全。其核心方法發表於 2026 IEEE ICCE-Taiwan 論文：[HanziGen: Supervised High-Fidelity Chinese Font Generation via Latent Diffusion Models](https://doi.org/10.1109/ICCE-Taiwan71481.2026.11652402)。

> [!IMPORTANT]
> v2 沿用了論文架構，並調整了模型設定與使用介面，詳細變更請參考 [GitHub Releases](https://github.com/wangwenho/HanziGen/releases) 或[更新日誌](./CHANGELOG.md)。若想重現論文結果，請改用 [v1.3.0](https://github.com/wangwenho/HanziGen/tree/v1.3.0)。

![pipeline](./assets/pipeline.svg)

---

## 🏗️ 方法概述

本專案以潛在擴散模型（Latent Diffusion Model, LDM）生成字形，從**目標字型**（待補字型）學習風格，並以**參考字型**（預設為 Jigmo）提供字形結構，生成風格一致的缺字。

![concept](./assets/concept.svg)

模型由向量量化自編碼器（VQ-VAE）與 U-Net 組成，VQ-VAE 將字形影像壓縮至離散潛在空間，U-Net 於該空間中加入與去除雜訊。

### 第一階段：訓練 VQ-VAE

將字形影像編碼為離散潛在向量，再重建原始影像，訓練目標如下：

$$
\mathcal{L}_{\text{VQ}}=\|\mathbf{x}-\hat{\mathbf{x}}\|_2^2+\|\text{sg}[\mathbf{z}_e]-\mathbf{z}_q\|_2^2+\beta\|\text{sg}[\mathbf{z}_q]-\mathbf{z}_e\|_2^2.
$$

### 第二階段：訓練 LDM

以訓練完成的 VQ-VAE 分別編碼參考字形與目標字形，將參考向量與加入雜訊後的目標向量串接後輸入 U-Net 預測雜訊，訓練目標為最小化預測誤差：

$$
\mathcal{L}_{\text{LDM}}=\mathbb{E}_{\mathbf{z}_0,\mathbf{c},\epsilon,t}\left[\|\epsilon-\epsilon_\theta([\mathbf{z}_t \| \mathbf{c}],t)\|_2^2\right].
$$

### 推論階段：生成字形

從高斯雜訊出發，以參考字形為條件，透過 DDIM 演算法逐步去除雜訊，再由解碼器還原為目標風格的字形影像。

![architecture](./assets/architecture.svg)

---

## ✨ 生成樣本

下圖為三種風格目標字型的生成結果，每組由上至下依序為參考字形、生成字形與目標字形（目標字型未收錄的字以虛線叉號標示）。

<!-- TODO: 樣本圖與限制圖目前是 v1.3.0 的結果，發佈前重繪 -->

![samples](./assets/samples-1.svg)

![samples](./assets/samples-2.svg)

---

## 🚀 使用說明

> [!IMPORTANT]
>
> - 每套目標字型都需要獨立訓練模型
> - 目標字型需自行準備，參考字型會自動下載
> - 本專案不提供模型權重

### 1. 建置環境

此步驟將下載本專案並安裝相關套件。

> [!IMPORTANT]
>
> - **套件管理**：[uv](https://docs.astral.sh/uv/#installation)
> - **作業系統**：Linux、Windows 或 macOS
> - **顯示卡**：NVIDIA 顯示卡（建議 8 GB VRAM 以上）或 Apple Silicon
> - **驅動程式**：NVIDIA 驅動程式 580 以上

```bash
git clone https://github.com/wangwenho/HanziGen.git
cd HanziGen
uv sync
```

後續指令皆於 `HanziGen/` 資料夾執行。

**產出**：`.venv/` 虛擬環境

<details>
<summary>其他硬體</summary>

請依硬體修改 [`pyproject.toml`](./pyproject.toml) 的 `default-groups`，再執行 `uv sync`。

| 硬體 | `default-groups` |
| :-- | :-- |
| NVIDIA RTX 20 至 50 系列、GTX 16 系列 | `["dev", "cu130"]`（預設） |
| NVIDIA GTX 900、10 系列、V100 | `["dev", "cu126"]` |
| Apple Silicon Mac（macOS 14 以上） | `["dev", "cu130"]`（預設） |
| 無 NVIDIA 顯示卡（訓練極慢） | `["dev", "cpu"]` |

</details>

---

### 2. 建置專案

此步驟將產生設定檔並下載參考字型 [Jigmo](https://kamichikoichi.github.io/jigmo/)。

```bash
uv run hanzigen init --config configs/my-project.yaml
```

> [!TIP]
> 設定檔名即為專案名稱，輸出位於 `outputs/my-project/`。參數可用指令旗標暫時覆寫，例如 `--ldm.batch-size 8`，完整說明見 `uv run hanzigen <指令> --help`。

**產出**：`configs/my-project.yaml`、`data/fonts/jigmo/`

<details>
<summary>範例輸出</summary>

```
init       wrote configs/my-project.yaml
jigmo      downloading to data/fonts/jigmo
jigmo      ready in data/fonts/jigmo
init       next: set font.target in configs/my-project.yaml, then uv run hanzigen analyze --config configs/my-project.yaml
```

</details>

---

### 3. 準備字型

此步驟將指定目標字型。請建立 `data/fonts/<target-font>/`（`<target-font>` 為自訂名稱），並將待補字型之 `.ttf` 或 `.otf` 字型檔放入其中（多檔案字型請全部放入），再將資料夾路徑填入 `configs/my-project.yaml`，此為唯一必填設定。

```
data/fonts/<target-font>/
└── <target-font>.ttf
```

```yaml
font:
  target: data/fonts/<target-font>
```

> [!CAUTION]
> 目標字型的授權需允許修改與再發布。僅支援靜態字型，不支援可變字型與字型集（`.ttc`），同一資料夾亦不可混放不同字重。

**產出**：設定完成的 `configs/my-project.yaml`

<details>
<summary>參數說明</summary>

| 設定 | 預設 | 說明 |
| :-- | :-- | :-- |
| `font.target` | `data/fonts/<target-font>` | 目標字型的資料夾 |
| `font.reference` | `data/fonts/jigmo` | 參考字型的資料夾（提供字形結構） |

</details>

---

### 4. 分析缺字

此步驟將統計目標字型在各字集的收錄與缺字情形，作為填寫 `generate.charsets` 的依據。

```bash
uv run hanzigen analyze --config configs/my-project.yaml
```

> [!TIP]
> `generate.charsets` 預設為 Unihan Core 2020，可填入多份清單。內建字集位於 [`data/charsets/`](./data/charsets/)，自訂清單置於 `data/charsets/custom/`，每行一字。

**產出**：`outputs/my-project/analyze/`

<details>
<summary>參數說明</summary>

| 設定 | 預設 | 說明 |
| :-- | :-- | :-- |
| `generate.charsets` | `[data/charsets/unicode/core2020/all.txt]` | 欲補齊的字集清單（可填多個） |

</details>

<details>
<summary>範例輸出</summary>

表格列出所有內建字集的覆蓋情形（以下僅節錄），名稱相對於 `data/charsets/`，填入設定檔時需加上此路徑。`generate.charsets` 該行則是依目前設定計算的待生成字數。

```
analyze    851Gkktt_005.ttf: 4,437 Chinese characters, 4,437 to learn from
analyze    reference Jigmo.ttf, Jigmo2.ttf, Jigmo3.ttf: 102,998 Chinese characters
╭────────────────────────────────┬─────────┬─────────┬────────┬───────────┬───────────┬───────────╮
│                                │  target │  target │ target │ reference │ reference │ reference │
│ charset (data/charsets/)       │ covered │ missing │      % │   covered │   missing │         % │
├────────────────────────────────┼─────────┼─────────┼────────┼───────────┼───────────┼───────────┤
│ tw/moe/l1.txt                  │   3,229 │   1,579 │    67% │     4,808 │         0 │      100% │
│ tw/moe/l2.txt                  │     449 │   5,884 │     7% │     6,333 │         0 │      100% │
│ unicode/core2020/all.txt       │   4,429 │  16,291 │    21% │    20,720 │         0 │      100% │
╰────────────────────────────────┴─────────┴─────────┴────────┴───────────┴───────────┴───────────╯
analyze    generate.charsets (data/charsets/unicode/core2020/all.txt): 20,720 characters, 16,291 to draw
analyze    next: to draw others, put data/charsets/<charset> in generate.charsets
analyze    done -> outputs/my-project/analyze
```

</details>

---

### 5. 訓練 VQ-VAE

此步驟將訓練 VQ-VAE，使其能壓縮與還原字形影像。訓練字與驗證字自動分割，字形影像於訓練時即時產生。訓練期間可另開終端機執行 `uv run hanzigen ui`，於 <http://127.0.0.1:5000> 檢視損失曲線與預覽圖（步驟 6 亦同）。

```bash
uv run hanzigen train-vqvae --config configs/my-project.yaml
```

> [!WARNING]
> RTX 30 系列以前的顯示卡，請先將 `vqvae.precision` 與 `ldm.precision` 改為 `32-true`。顯示記憶體不足時，可調低 `batch_size`，或開啟 `hardware.save_memory`（僅影響訓練，速度較慢）。

**產出**：`outputs/my-project/vqvae/`

<details>
<summary>參數說明</summary>

| 設定 | 預設 | 說明 |
| :-- | :-- | :-- |
| `vqvae.batch_size` | `8` | 每一步訓練的字數（多張顯示卡時為總數） |
| `vqvae.epochs` | `100` | 訓練週期數 |
| `vqvae.lr` | `0.001` | 起始學習率 |
| `vqvae.min_lr` | `1.0e-06` | 最終學習率（依 cosine 排程遞減） |
| `vqvae.grad_clip` | `1.0` | 梯度範數上限（`0` 為不裁剪） |
| `vqvae.precision` | `bf16-mixed` | 訓練精度（`bf16-mixed`、`16-mixed`、`32-true`，RTX 30 系列以前請用 `32-true`） |
| `vqvae.seed` | `2027` | 訓練的隨機種子（影響初始權重、資料順序與雜訊） |
| `vqvae.preview_every` | `10` | 預覽圖的儲存間隔（週期數） |
| `vqvae.commitment_cost` | `0.25` | commitment loss 的權重（上式的 β） |

</details>

<details>
<summary>範例輸出</summary>

```
vqvae      1/2  loss 1.6841  val 0.0133  1m20s
vqvae      2/2  loss 0.0093  val 0.0078  1m13s
vqvae      done -> outputs/my-project/vqvae/model  (best val loss 0.0078 at epoch 2 of 2)
```

</details>

<details>
<summary>共用參數</summary>

`data` 與 `hardware` 為訓練及後續步驟共用，其中 `data.image_size` 與 `data.padding` 於訓練後不可修改。

| 設定 | 預設 | 說明 |
| :-- | :-- | :-- |
| `data.image_size` | `512` | 字形影像的邊長（像素，須為 64 的倍數） |
| `data.padding` | `0.1` | 字形四周的留白比例（出現超出畫布警告時調高） |
| `data.split_ratios` | `[0.8, 0.2]` | 訓練字與驗證字的比例 |
| `data.split_seed` | `2027` | 資料分割的隨機種子 |
| `hardware.accelerator` | `auto` | 運算裝置（`auto`、`cuda`、`mps`、`cpu`） |
| `hardware.devices` | `[0]` | NVIDIA 顯示卡的編號（多張僅用於訓練） |
| `hardware.save_memory` | `false` | 節省訓練 VRAM 的開關（訓練較慢） |
| `hardware.compile` | `false` | U-Net 編譯加速的開關（需 gcc，不支援原生 Windows） |
| `hardware.num_workers` | `4` | 影像產生與外框擷取的行程數 |

</details>

---

### 6. 訓練 LDM

此步驟將訓練字形生成模型，定期計算 LPIPS 並保留最佳版本。

```bash
uv run hanzigen train-ldm --config configs/my-project.yaml
```

> [!NOTE]
> 中斷後重新執行即可接續。訓練設定與先前不同時會停止，不覆蓋已有的結果。

**產出**：`outputs/my-project/ldm/`

<details>
<summary>參數說明</summary>

| 設定 | 預設 | 說明 |
| :-- | :-- | :-- |
| `ldm.batch_size` | `16` | 每一步訓練的字數（多張顯示卡時為總數） |
| `ldm.epochs` | `200` | 訓練週期數 |
| `ldm.lr` | `0.0003` | 起始學習率 |
| `ldm.min_lr` | `1.0e-06` | 最終學習率（依 cosine 排程遞減） |
| `ldm.grad_clip` | `1.0` | 梯度範數上限（`0` 為不裁剪） |
| `ldm.precision` | `bf16-mixed` | 訓練精度（同 `vqvae.precision`） |
| `ldm.seed` | `2027` | 訓練的隨機種子（影響初始權重、資料順序與雜訊） |
| `ldm.preview_every` | `10` | 預覽圖的儲存間隔（週期數） |
| `ldm.score_every` | `10` | LPIPS 的計算間隔（週期數） |
| `ldm.score_batch_size` | `16` | 計算 LPIPS 時每次生成的字數 |
| `ldm.sample_steps` | `50` | 預覽圖與 LPIPS 的 DDIM 步數 |
| `ldm.train_timesteps` | `1000` | 擴散過程的總步數 |
| `ldm.beta_start` | `0.00085` | 雜訊排程的起始值（sigmoid） |
| `ldm.beta_end` | `0.012` | 雜訊排程的結束值 |

</details>

<details>
<summary>範例輸出</summary>

```
ldm        1/2  loss 0.1220  val 0.0632  0m30s
ldm        2/2  loss 0.0534  val 0.0498  lpips 0.3236  1m28s
ldm        done -> outputs/my-project/ldm/model  (best val lpips 0.3236 at epoch 2 of 2)
```

</details>

---

### 7. 評估模型

此步驟將生成未參與訓練的驗證字與相同數量的訓練字，並與原字比對計算 PSNR、SSIM、LPIPS 與 FID，作為模型品質依據。兩組分數差距越大，代表模型對未見過的字表現越差。

```bash
uv run hanzigen evaluate --config configs/my-project.yaml
```

> [!NOTE]
> 驗證字同時用於挑選最佳模型，分數略偏樂觀。字數少於 `evaluate.fid_features` 時，FID 僅能比較同一批字。

**產出**：`outputs/my-project/evaluate/`

<details>
<summary>參數說明</summary>

| 設定 | 預設 | 說明 |
| :-- | :-- | :-- |
| `evaluate.batch_size` | `16` | 每次生成的字數 |
| `evaluate.sample_steps` | `50` | 生成時的 DDIM 步數 |
| `evaluate.seed` | `2027` | 生成雜訊的隨機種子 |
| `evaluate.fid_features` | `2048` | FID 的特徵維度（`64`、`192`、`768`、`2048`） |

</details>

<details>
<summary>範例輸出</summary>

```
evaluate   887 validation and 887 training glyphs on NVIDIA GeForce RTX 3090
evaluate   val    LPIPS 0.0912  PSNR 15.34  SSIM 0.8910  FID 5.16
evaluate   train  LPIPS 0.0198  PSNR 24.61  SSIM 0.9635  FID 1.36
evaluate   warning: FID from fewer glyphs than the 2048 features: compare it only on the same number of glyphs
evaluate   done -> outputs/my-project/evaluate
```

</details>

---

### 8. 生成缺字

此步驟將依 `generate.charsets`，生成目標字型缺少的字。

```bash
uv run hanzigen generate --config configs/my-project.yaml
```

> [!TIP]
> 已生成的影像會保留。對結果不滿意時，刪除該字的 PNG 後再次執行，即可重新生成。隨機種子相同時結果幾乎不變，請一併更換 `generate.seed`。

**產出**：`outputs/my-project/generate/`

<details>
<summary>參數說明</summary>

| 設定 | 預設 | 說明 |
| :-- | :-- | :-- |
| `generate.batch_size` | `16` | 每次生成的字數 |
| `generate.sample_steps` | `50` | 生成時的 DDIM 步數 |
| `generate.seed` | `2027` | 生成雜訊的隨機種子 |
| `generate.missing_only` | `true` | 只生成缺字（`false` 時生成字集內所有字） |

</details>

<details>
<summary>範例輸出</summary>

```
generate   76 to draw, 0 already there
generate   drawing on NVIDIA GeForce RTX 3090
generate   done -> outputs/my-project/generate
generate   next: to redraw a glyph, change generate.seed and delete its PNG in outputs/my-project/generate
```

</details>

---

### 9. 擷取外框

此步驟將沿筆畫邊緣擷取生成影像的外框，輸出為 SVG。

```bash
uv run hanzigen vectorize --config configs/my-project.yaml
```

> [!TIP]
> PNG 可直接用影像軟體修改，再次執行時只重描修改過的字；變更 `vectorize` 參數則全部重描。

**產出**：`outputs/my-project/vectorize/`

<details>
<summary>參數說明</summary>

| 設定 | 預設 | 說明 |
| :-- | :-- | :-- |
| `vectorize.threshold` | `128` | 筆畫判定的灰階門檻（低於此值為筆畫） |
| `vectorize.speck_size_px` | `4.0` | 雜點的移除門檻（像素） |
| `vectorize.tolerance_px` | `0.5` | 外框與影像邊緣的最大誤差（像素） |

</details>

<details>
<summary>範例輸出</summary>

```
vectorize  76 to trace, 0 up to date
vectorize  done -> outputs/my-project/vectorize
```

</details>

---

### 10. 封裝字型

此步驟將缺字併入目標字型的副本，原字型檔不受影響。新字型沿用原格式與分檔方式，超出字數上限時另增檔案，授權檔（如有）一併複製。

```bash
uv run hanzigen package --config configs/my-project.yaml
```

> [!TIP]
> 封裝完成後，可搭配本專案作者開發的 VS Code 擴充套件 [Arglyph](https://github.com/wangwenho/Arglyph) 檢查新字型，支援瀏覽全部字符、放大檢視外框，以及免安裝預覽文字。分享新字型前，請確認原字型的授權。
>
> 目標字型原有的字預設保留。開啟 `package.replace_existing` 後，`vectorize/` 內的外框會覆蓋原字，包含先前以 `generate.missing_only: false` 生成者。

**產出**：`outputs/my-project/package/my-font.ttf`（目標字型為 `.otf` 時是 `my-font.otf`）

<details>
<summary>參數說明</summary>

| 設定 | 預設 | 說明 |
| :-- | :-- | :-- |
| `package.family_name` | `my-font` | 新字型的名稱與檔名（不可使用原授權的保留名稱） |
| `package.curve_error_units` | `1.0` | 曲線的最大誤差（字型單位，僅適用 `.ttf`） |
| `package.replace_existing` | `false` | 以生成的字形覆蓋目標字型原有的字 |

</details>

<details>
<summary>範例輸出</summary>

```
package    done -> outputs/my-project/package/my-font.ttf  (76 characters added)
package    next: check the license of the original font before sharing the new one
```

</details>

---

### 一鍵執行

首次使用建議逐步執行，確認各步驟的結果。熟悉流程後，完成步驟 1 至 4 即可用下列指令依序執行步驟 5 至 10。

```bash
uv run hanzigen run --config configs/my-project.yaml
```

> [!NOTE]
> 已完成的訓練與評估會自動略過，中斷後重新執行即可接續。

**產出**：`outputs/my-project/`

<details>
<summary>輸出結構</summary>

```
outputs/my-project/
├── analyze/          覆蓋率與缺字清單
├── splits/           訓練字與驗證字
├── vqvae/            第一階段
│   ├── model/        生成時使用的模型
│   ├── checkpoints/  接續訓練用的檢查點
│   └── previews/     訓練中的預覽圖
├── ldm/              第二階段，結構同 vqvae/
├── evaluate/         評估結果
├── generate/         生成的 PNG
├── vectorize/        外框 SVG
└── package/          新字型
```

</details>

---

## ⚠️ 模型限制

筆畫繁複或結構特殊的漢字可能出現筆畫斷裂、變形或結構錯誤（如下圖），正式使用前建議逐字檢查。目前僅支援漢字，不含假名、拉丁字母與符號。

![fail_cases](./assets/limitations.svg)

---

## 📚 參考資料

本專案開發期間參考下列學術論文、網路文章與書目。

### 學術論文

- Ronneberger, O. et al. (2015). [U-Net: Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597), _arXiv:1505.04597_.
- van den Oord, A. et al. (2017). [Neural Discrete Representation Learning](https://arxiv.org/abs/1711.00937), _arXiv:1711.00937_.
- Ho, J. et al. (2020). [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239), _arXiv:2006.11239_.
- Song, J. et al. (2020). [Denoising Diffusion Implicit Models](https://arxiv.org/abs/2010.02502), _arXiv:2010.02502_.
- Rombach, R. et al. (2021). [High-Resolution Image Synthesis with Latent Diffusion Models](https://arxiv.org/abs/2112.10752), _arXiv:2112.10752_.

### 網路文章

- 蘇煒翔（2014）。[關於「南去經三國，東來過五湖」](https://blog.justfont.com/2014/12/jfbook-example/)。justfont Blog。
- 蘇煒翔（2015）。[字型下載之前，先看看字型是怎麼製作的](https://blog.justfont.com/2015/07/check-this-out-b4-downloading-fonts/)。justfont Blog。
- Ruby（2018）。[字型版權通識課：保護方式與產業現況](https://blog.justfont.com/2018/10/copyright-course-1/)。justfont Blog。
- 蘇煒翔（2019）。[有種志業，叫做字型設計](https://blog.justfont.com/2019/01/typedesigners-talk/)。justfont Blog。
- 姜呈穎（2023）。[下載字型前先看｜為什麼會缺字？](https://blog.justfont.com/2023/06/charactersets)。justfont Blog。

### 相關書目

- Graphic 社編輯部、卵形｜葉忠宜（統籌．設計）（2016–2020）。Typography 字誌 系列（Issue 01–06）。臉譜出版。
- 柯志杰、蘇煒翔（2019）。字型散步 Next：從台灣日常出發，無所不在的中文字型學。臉譜出版。

### 線上資源

- [justfont](https://justfont.com/)：台灣的字型設計與教育推廣品牌。
- [Google Fonts](https://fonts.google.com/)：Google 提供的免費字型資源庫。
- [BabelMap Online](https://www.babelstone.co.uk/Unicode/babelmap.html)：線上 Unicode 字元編碼查詢工具。
- [Unicode 區段](https://zh.wikipedia.org/wiki/Unicode區段)：維基百科上關於 Unicode 區段的介紹。

---

## 🙏 特別感謝

本專案的完成仰賴開源社群與創作者的貢獻，特此致謝。

### 字型資源

- [Jigmo](https://kamichikoichi.github.io/jigmo/)：參考字型。
- [851ゴチカクット](https://pm85122.onamae.jp/851Gkktt.html)：目標字型範例一。
- [851テガキカクット](https://pm85122.onamae.jp/851H_kktt.html)：目標字型範例二。
- [851チカラヅヨク](https://pm85122.onamae.jp/851ch-dz.html)：目標字型範例三。

### 字集資源

- [jf7000 當務字集](https://justfont.com/jf7000)：jf7000 字集。
- [Unihan 字集](https://www.unicode.org/charts/unihan.html)：Unihan 字集。

### 開發工具

- [uv](https://docs.astral.sh/uv/)、[PyTorch](https://pytorch.org/)、[Lightning](https://lightning.ai/)、[diffusers](https://huggingface.co/docs/diffusers)、[MLflow](https://mlflow.org/)、[fontTools](https://github.com/fonttools/fonttools)

---

## 📖 專案引用

若本專案有助於您的研究，歡迎引用本論文：

```bibtex
@inproceedings{wang2026hanzigen,
  author    = {Wang, Wen-Ho and Su, Po-Chyi},
  booktitle = {2026 IEEE International Conference on Consumer Electronics - Taiwan (ICCE-Taiwan)},
  title     = {HanziGen: Supervised High-Fidelity Chinese Font Generation via Latent Diffusion Models},
  year      = {2026},
  pages     = {915--916},
  month     = jul,
  publisher = {IEEE},
  doi       = {10.1109/ICCE-Taiwan71481.2026.11652402}
}
```

---

## 📜 授權條款

本專案採用 Apache License 2.0，詳見[授權條款](./LICENSE)。

> [!NOTE]
> 部分引用資源（如 jf7000 字集）另有授權條款（如 CC BY-SA 4.0），使用時請遵循其規範。
