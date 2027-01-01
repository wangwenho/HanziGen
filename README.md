<div align="center">

![logo](./assets/logo.svg)

# 字生字：漢字字型生成與補全系統

![Release](https://img.shields.io/github/v/release/wangwenho/HanziGen?style=for-the-badge&labelColor=C1B8AA&color=edebe5)
[![ICCE-Taiwan 2026](https://img.shields.io/static/v1?style=for-the-badge&label=ICCE-Taiwan%202026&message=Published&labelColor=C1B8AA&color=edebe5)](https://doi.org/10.1109/ICCE-Taiwan71481.2026.11652402)
![License](https://img.shields.io/github/license/wangwenho/HanziGen?style=for-the-badge&labelColor=C1B8AA&color=edebe5)

</div>

字生字（HanziGen）是一套基於深度學習的漢字生成系統，整合了字型分析、模型訓練、缺字生成到字型封裝的完整流程，以協助設計師加速字型開發與補全。其核心方法發表於 2026 IEEE ICCE-Taiwan 論文：[HanziGen: Supervised High-Fidelity Chinese Font Generation via Latent Diffusion Models](https://doi.org/10.1109/ICCE-Taiwan71481.2026.11652402)。

---

## 🖼️ 生成樣本

下圖為三套不同風格字型的生成結果。每組由上而下依序為參考字形、生成字形與目標字形，虛線叉號表示目標字型未收錄該字。

<!-- TODO: 樣本圖與限制圖目前是 v1.3.0 的結果，發佈前重繪 -->

![samples](./assets/samples-1.svg)

![samples](./assets/samples-2.svg)

---

## ⚠️ 生成限制

本系統僅能生成漢字，尚不支援假名、拉丁字母與符號。筆畫繁複或結構特殊的字容易出現斷筆、變形或結構錯誤，如下圖部件繁多的字例，正式使用前建議逐字檢查。

![fail_cases](./assets/limitations.svg)

---

## 🔬 方法概述

本專案採用潛在擴散模型（Latent Diffusion Model, LDM）生成字形：從待補字的**目標字型**學習風格，並由**參考字型**提供字形結構，藉此生成風格一致的缺字。

![concept](./assets/concept.svg)

模型由向量量化自編碼器（VQ-VAE）與 U-Net 組成。VQ-VAE 負責將字形影像壓縮至離散潛在空間，U-Net 則在該空間中學習預測並去除雜訊。

### 第一階段：訓練 VQ-VAE

將字形影像編碼為離散潛在向量，再重建原始影像，實作於 [`vqvae.py`](./src/hanzigen/training/vqvae.py)，訓練目標如下：

$$
\mathcal{L}_{\text{VQ}}=\|\mathbf{x}-\hat{\mathbf{x}}\|_2^2+\|\text{sg}[\mathbf{z}_e]-\mathbf{z}_q\|_2^2+\beta\|\text{sg}[\mathbf{z}_q]-\mathbf{z}_e\|_2^2.
$$

### 第二階段：訓練 LDM

以訓練完成的 VQ-VAE 分別編碼參考字形與目標字形，將參考向量與加噪後的目標向量串接，輸入 U-Net 預測雜訊並最小化預測誤差，實作於 [`ldm.py`](./src/hanzigen/training/ldm.py)：

$$
\mathcal{L}_{\text{LDM}}=\mathbb{E}_{\mathbf{z}_0,\mathbf{c},\epsilon,t}\left[\|\epsilon-\epsilon_\theta([\mathbf{z}_t \| \mathbf{c}],t)\|_2^2\right].
$$

### 推論階段：生成字形

從高斯雜訊出發，以參考字形為條件，透過 DDIM 演算法逐步去噪，最後由解碼器還原為目標風格的字形影像，去噪過程實作於 [`diffusion.py`](./src/hanzigen/models/diffusion.py)。

![architecture](./assets/architecture.svg)

---

## 🚀 使用說明

每套待補字型皆需訓練專屬模型，參考字型則由程式自動下載。文中的範例輸出僅示意格式，實際數字因字型與設定而異。

![pipeline](./assets/pipeline.svg)

### 1. 建置環境

此步驟將下載本專案並安裝相關套件，請先安裝 [Git](https://git-scm.com/) 與 [uv](https://docs.astral.sh/uv/#installation)。

```bash
git clone https://github.com/wangwenho/HanziGen.git
cd HanziGen
uv sync
```

> [!IMPORTANT]
>
> - **作業系統**：Linux、Windows 或 macOS 14 以上
> - **運算裝置**：Apple Silicon，或 NVIDIA 顯示卡，建議 8 GB VRAM 以上；RTX 30 系列以前的顯示卡或僅用 CPU 時，請依硬體設定修改後重新執行 `uv sync`
> - **驅動程式**：NVIDIA 驅動需 580 以上版本

**產出**：`.venv/` 虛擬環境

<details>
<summary>硬體設定</summary>

| 硬體 | `vqvae.precision`、`ldm.precision` | [`pyproject.toml`](./pyproject.toml) 的 `default-groups` |
| :-- | :-- | :-- |
| RTX 30 系列以上、Apple Silicon | `bf16-mixed` | `["dev", "cu130"]` |
| RTX 20、GTX 16 系列 | `32-true` | `["dev", "cu130"]` |
| GTX 900、10 系列 | `32-true` | `["dev", "cu126"]` |
| 僅 CPU，訓練極慢 | `bf16-mixed` | `["dev", "cpu"]` |

</details>

---

### 2. 建置專案

此步驟將產生設定檔並下載參考字型 [Jigmo](https://kamichikoichi.github.io/jigmo/)。

```bash
uv run hanzigen init --config configs/my-project.yaml
```

> [!TIP]
> 設定檔名即專案名稱，處理另一套字型時請另建設定檔；`data` 各項為各步驟共用，訓練後不可修改。

**產出**：`configs/my-project.yaml`、`data/fonts/jigmo/`

<details>
<summary>參數說明</summary>

| 設定 | 預設 | 說明 |
| :-- | :-- | :-- |
| `data.image_size` | `512` | 字形影像的邊長像素，須為 64 的倍數 |
| `data.padding` | `0.1` | 字形四周的留白比例，出現超出畫布警告時調高 |
| `data.split_ratios` | `[0.9, 0.1]` | 訓練字與驗證字的比例 |
| `data.split_seed` | `2027` | 資料分割的隨機種子 |
| `hardware.accelerator` | `auto` | 運算裝置，可選 `auto`、`cuda`、`mps`、`cpu` |
| `hardware.devices` | `[0]` | NVIDIA 顯示卡的編號，多張僅用於訓練 |
| `hardware.save_memory` | `false` | 節省訓練 VRAM 的開關，開啟後訓練較慢 |
| `hardware.compile` | `false` | 模型編譯加速的開關，需 gcc 且不支援原生 Windows |
| `hardware.num_workers` | `4` | 影像產生與外框擷取的行程數 |

</details>

<details>
<summary>範例輸出</summary>

```
init       done: configs/my-project.yaml
jigmo      downloading to data/fonts/jigmo
jigmo      done: data/fonts/jigmo
init       next: set font.target in configs/my-project.yaml, then uv run hanzigen analyze --config configs/my-project.yaml
```

</details>

---

### 3. 準備字型

此步驟將指定目標字型。

將待補字型檔放入 `data/fonts/` 下的新資料夾：

```
data/fonts/<target-font>/
└── <target-font>.ttf
```

於 `configs/my-project.yaml` 填入該資料夾路徑：

```yaml
font:
  target: data/fonts/<target-font>
```

> [!CAUTION]
> 資料夾內僅能放置一套字型，格式須為靜態 `.ttf` 或 `.otf`，不支援可變字型。

**產出**：設定完成的 `configs/my-project.yaml`

<details>
<summary>參數說明</summary>

| 設定 | 預設 | 說明 |
| :-- | :-- | :-- |
| `font.target` | `data/fonts/<target-font>` | 目標字型的資料夾 |
| `font.reference` | `data/fonts/jigmo` | 參考字型的資料夾，提供字形結構 |

</details>

---

### 4. 分析缺字

此步驟將統計目標字型在各字集的收錄與缺字情形，作為填寫 `generate.charsets` 的依據。

```bash
uv run hanzigen analyze --config configs/my-project.yaml
```

> [!TIP]
> 字集越大，生成時間越長，請依分析結果調整 `generate.charsets`。

將欲補齊的字集路徑填入 `configs/my-project.yaml`：

```yaml
generate:
  charsets:
    - data/charsets/tw/jf7000/base.txt
```

自訂字集請直接編輯 `data/charsets/custom/example/all.txt`，一行一字，再填入其路徑。

**產出**：`outputs/my-project/analyze/`

<details>
<summary>參數說明</summary>

| 設定 | 預設 | 說明 |
| :-- | :-- | :-- |
| `generate.charsets` | `[data/charsets/unicode/core2020/all.txt]` | 欲補齊的字集清單，可填多個 |

</details>

<details>
<summary>內建字集</summary>

| 資料夾 | 內容 |
| :-- | :-- |
| `tw/` | 教育部字表、Big5、jf7000 |
| `hk/` | Big5、香港增補字符集 |
| `cn/` | GB 2312、通用規範漢字表 |
| `jp/` | 常用漢字、人名用漢字、JIS |
| `kr/` | KS X 1001、教育用漢字 |
| `unicode/` | Unihan 各區段與 Unihan Core 2020 |
| `topics/` | 千字文、化學元素、疊字 |
| `custom/` | 自訂清單 |

</details>

<details>
<summary>範例輸出</summary>

```
analyze    851Gkktt_005.ttf: 4,437 Chinese characters, 4,437 to learn from
analyze    reference Jigmo.ttf, Jigmo2.ttf, Jigmo3.ttf: 102,998 Chinese characters
╭────────────────────────────────┬─────────┬─────────┬────────┬───────────┬───────────┬───────────╮
│                                │  target │  target │ target │ reference │ reference │ reference │
│ charset (data/charsets/)       │ covered │ missing │      % │   covered │   missing │         % │
├────────────────────────────────┼─────────┼─────────┼────────┼───────────┼───────────┼───────────┤
│ tw/big5/l1.txt                 │   3,362 │   2,039 │    62% │     5,401 │         0 │      100% │
│ tw/jf7000/base.txt             │   3,596 │   2,777 │    56% │     6,373 │         0 │      100% │
│ unicode/core2020/all.txt       │   4,429 │  16,291 │    21% │    20,720 │         0 │      100% │
╰────────────────────────────────┴─────────┴─────────┴────────┴───────────┴───────────┴───────────╯
analyze    generate.charsets (data/charsets/unicode/core2020/all.txt): 20,720 characters, 16,291 to draw
analyze    done: outputs/my-project/analyze
analyze    next: to draw others, put data/charsets/<charset> in generate.charsets
```

</details>

---

### 5. 訓練 VQ-VAE

此步驟將訓練 VQ-VAE，使其能壓縮與還原字形影像。訓練中斷後，重新執行相同指令即可接續；訓練期間可另開終端機執行 `uv run hanzigen mlflow`，於 <http://127.0.0.1:5000> 檢視損失曲線與預覽圖。在 Linux 上使用 NVIDIA 顯示卡且裝有 gcc 時，可開啟 `hardware.compile` 加快訓練。

```bash
uv run hanzigen train-vqvae --config configs/my-project.yaml
```

> [!CAUTION]
> 訓練開始後，字型、`data` 與訓練參數不可修改，需更改時請刪除 `outputs/my-project/` 後重新訓練，`batch_size` 與 `precision` 除外。顯示記憶體不足時，請開啟 `hardware.save_memory` 或降低 `vqvae.batch_size`，重新執行相同指令即可接續。

**產出**：`outputs/my-project/vqvae/`

<details>
<summary>參數說明</summary>

| 設定 | 預設 | 說明 |
| :-- | :-- | :-- |
| `vqvae.batch_size` | `8` | 每一步訓練的字數，多張顯示卡時為總數 |
| `vqvae.epochs` | `100` | 訓練週期數 |
| `vqvae.lr` | `0.001` | 起始學習率 |
| `vqvae.min_lr` | `1.0e-06` | 最終學習率，依 cosine 排程遞減 |
| `vqvae.grad_clip` | `1.0` | 梯度範數上限，`0` 為不裁剪 |
| `vqvae.precision` | `bf16-mixed` | 訓練精度，可選 `bf16-mixed`、`16-mixed`、`32-true` |
| `vqvae.seed` | `2027` | 訓練的隨機種子，影響初始權重、資料順序與雜訊 |
| `vqvae.preview_every` | `10` | 預覽圖的儲存週期間隔 |
| `vqvae.commitment_cost` | `0.25` | commitment loss 的權重，即第一階段公式中的 β |

</details>

<details>
<summary>範例輸出</summary>

```
vqvae      on NVIDIA GeForce RTX 3090
vqvae      3,993 to train on, 444 to validate
vqvae      previews in outputs/my-project/vqvae/previews, curves: uv run hanzigen mlflow
vqvae      1/2  loss 1.6841  val 0.0133  1m20s
vqvae      2/2  loss 0.0093  val 0.0078  1m13s
vqvae      latent shift 0.1113, scale 2.8126
vqvae      done: outputs/my-project/vqvae/model  (best val loss 0.0078 at epoch 2 of 2)
```

</details>

---

### 6. 訓練 LDM

此步驟將訓練字形生成模型，定期計算 LPIPS 並保留最佳版本的權重。訓練中斷後，重新執行相同指令即可接續，損失曲線與預覽圖的檢視方式同步驟 5。在 Linux 上使用 NVIDIA 顯示卡且裝有 gcc 時，可開啟 `hardware.compile` 加快訓練。

```bash
uv run hanzigen train-ldm --config configs/my-project.yaml
```

> [!CAUTION]
> 訓練開始後修改訓練參數，需刪除 `outputs/my-project/ldm/` 後重新訓練，`batch_size` 與 `precision` 除外。顯示記憶體不足時，請開啟 `hardware.save_memory` 或降低 `ldm.batch_size`，重新執行相同指令即可接續。

**產出**：`outputs/my-project/ldm/`

<details>
<summary>參數說明</summary>

| 設定 | 預設 | 說明 |
| :-- | :-- | :-- |
| `ldm.batch_size` | `16` | 每一步訓練的字數，多張顯示卡時為總數 |
| `ldm.epochs` | `200` | 訓練週期數 |
| `ldm.lr` | `0.0003` | 起始學習率 |
| `ldm.min_lr` | `1.0e-06` | 最終學習率，依 cosine 排程遞減 |
| `ldm.grad_clip` | `1.0` | 梯度範數上限，`0` 為不裁剪 |
| `ldm.precision` | `bf16-mixed` | 訓練精度，選項同 `vqvae.precision` |
| `ldm.seed` | `2027` | 訓練的隨機種子，影響初始權重、資料順序與雜訊 |
| `ldm.preview_every` | `10` | 預覽圖的儲存週期間隔 |
| `ldm.score_every` | `10` | LPIPS 的計算週期間隔 |
| `ldm.score_batch_size` | `16` | 計算 LPIPS 時每次生成的字數 |
| `ldm.sample_steps` | `50` | 預覽圖與 LPIPS 的 DDIM 步數 |
| `ldm.train_timesteps` | `1000` | 擴散過程的總步數 |
| `ldm.beta_start` | `0.00085` | sigmoid 雜訊排程的起始值 |
| `ldm.beta_end` | `0.012` | 雜訊排程的結束值 |

</details>

<details>
<summary>範例輸出</summary>

```
ldm        on NVIDIA GeForce RTX 3090
ldm        3,993 to train on, 444 to validate
ldm        previews in outputs/my-project/ldm/previews, curves: uv run hanzigen mlflow
ldm        1/2  loss 0.1220  val 0.0632  0m30s
ldm        2/2  loss 0.0534  val 0.0498  lpips 0.3236  1m28s
ldm        done: outputs/my-project/ldm/model  (best val lpips 0.3236 at epoch 2 of 2)
```

</details>

---

### 7. 評估品質

此步驟將生成全部驗證字與相同數量的訓練字，並與原字比對計算 PSNR、SSIM、LPIPS 與 FID，作為模型品質依據。兩組分數差距越大，代表模型對未見過的字表現越差。

```bash
uv run hanzigen evaluate --config configs/my-project.yaml
```

> [!TIP]
> 分數僅供參考，實際效果請比對 `evaluate/val/` 內的生成字與目標字。

**產出**：`outputs/my-project/evaluate/`

<details>
<summary>參數說明</summary>

| 設定 | 預設 | 說明 |
| :-- | :-- | :-- |
| `evaluate.batch_size` | `16` | 每次生成的字數 |
| `evaluate.sample_steps` | `50` | 生成時的 DDIM 步數 |
| `evaluate.seed` | `2027` | 生成雜訊的隨機種子 |
| `evaluate.fid_features` | `2048` | FID 的特徵維度，可選 `64`、`192`、`768`、`2048` |

</details>

<details>
<summary>範例輸出</summary>

```
evaluate   on NVIDIA GeForce RTX 3090
evaluate   444 validation and 444 training glyphs
evaluate   val    LPIPS 0.0912  PSNR 15.34  SSIM 0.8910  FID 5.16
evaluate   train  LPIPS 0.0198  PSNR 24.61  SSIM 0.9635  FID 1.36
evaluate   warning: FID from fewer glyphs than the 2048 features: compare it only on the same number of glyphs
evaluate   done: outputs/my-project/evaluate
```

</details>

---

### 8. 生成缺字

此步驟將依步驟 4 填入的 `generate.charsets`，生成目標字型缺少的字。

```bash
uv run hanzigen generate --config configs/my-project.yaml
```

> [!TIP]
> 個別字不理想時，請更換 `generate.seed`、刪除該字的 PNG 後重新執行。

**產出**：`outputs/my-project/generate/`

<details>
<summary>參數說明</summary>

| 設定 | 預設 | 說明 |
| :-- | :-- | :-- |
| `generate.batch_size` | `16` | 每次生成的字數 |
| `generate.sample_steps` | `50` | 生成時的 DDIM 步數 |
| `generate.seed` | `2027` | 生成雜訊的隨機種子 |
| `generate.missing_only` | `true` | 只生成缺字，`false` 時生成字集內所有字 |

</details>

<details>
<summary>範例輸出</summary>

```
generate   76 to draw, 0 already there
generate   on NVIDIA GeForce RTX 3090
generate   done: outputs/my-project/generate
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
> 個別字可直接修改 PNG，再次執行時只重描修改過的字。

**產出**：`outputs/my-project/vectorize/`

<details>
<summary>參數說明</summary>

| 設定 | 預設 | 說明 |
| :-- | :-- | :-- |
| `vectorize.threshold` | `128` | 灰階門檻，低於此值判定為筆畫 |
| `vectorize.speck_size_px` | `4.0` | 雜點移除門檻，單位為像素 |
| `vectorize.tolerance_px` | `0.5` | 外框與影像邊緣的最大誤差，單位為像素 |

</details>

<details>
<summary>範例輸出</summary>

```
vectorize  76 to trace, 0 up to date
vectorize  done: outputs/my-project/vectorize
```

</details>

---

### 10. 封裝字型

此步驟將缺字併入目標字型的副本，原字型檔不受影響。新字型沿用原格式與分檔方式，超出字數上限時另增檔案，若有授權檔也一併複製。

```bash
uv run hanzigen package --config configs/my-project.yaml
```

> [!CAUTION]
> 分享新字型前，請確認原字型授權允許修改與再發布。

**產出**：`outputs/my-project/package/my-font.ttf`，目標字型為 `.otf` 時輸出 `my-font.otf`

<details>
<summary>參數說明</summary>

| 設定 | 預設 | 說明 |
| :-- | :-- | :-- |
| `package.family_name` | `my-font` | 新字型的名稱與檔名，不可使用原授權的保留名稱 |
| `package.curve_error_units` | `1.0` | 曲線的最大誤差，以字型單位計，僅適用 `.ttf` |
| `package.replace_existing` | `false` | 以生成字形覆蓋目標字型原有的字，需搭配 `generate.missing_only: false` |

</details>

<details>
<summary>範例輸出</summary>

```
package    done: outputs/my-project/package/my-font.ttf  (76 characters added)
package    next: check the license of the original font before sharing the new one
```

</details>

封裝完成後，可搭配本專案作者開發的 VS Code 擴充套件 [Arglyph](https://github.com/wangwenho/Arglyph) 檢查新字型，支援瀏覽全部字符、放大檢視外框，以及免安裝預覽文字。

---

### 一鍵執行

首次使用建議逐步執行，以確認各步驟的結果。熟悉流程後，完成步驟 1 至 4，即可用下列指令依序執行步驟 5 至 10。

```bash
uv run hanzigen build --config configs/my-project.yaml
```

> [!TIP]
> 中斷後重新執行相同指令即可接續，已完成的訓練與評估會自動略過。

**產出**：`outputs/my-project/`

<details>
<summary>輸出結構</summary>

```
outputs/my-project/
├── analyze/     覆蓋率與缺字清單
├── splits/      訓練字與驗證字
├── vqvae/       第一階段的模型、檢查點與預覽圖
├── ldm/         第二階段的模型、檢查點與預覽圖
├── evaluate/    評估結果
├── generate/    生成的 PNG
├── vectorize/   外框 SVG
└── package/     新字型
```

</details>

---

## 📚 參考資料

本專案開發期間參考下列學術論文；欲進一步認識字型，可參閱延伸閱讀。

### 學術論文

- Ronneberger, O. et al., 2015. [U-Net: Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597). _MICCAI 2015_.
- van den Oord, A. et al., 2017. [Neural Discrete Representation Learning](https://arxiv.org/abs/1711.00937). _NeurIPS 2017_.
- Ho, J. et al., 2020. [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239). _NeurIPS 2020_.
- Song, J. et al., 2021. [Denoising Diffusion Implicit Models](https://arxiv.org/abs/2010.02502). _ICLR 2021_.
- Rombach, R. et al., 2022. [High-Resolution Image Synthesis with Latent Diffusion Models](https://arxiv.org/abs/2112.10752). _CVPR 2022_.

### 延伸閱讀

- 蘇煒翔，2014。[關於「南去經三國，東來過五湖」](https://blog.justfont.com/2014/12/jfbook-example/)。justfont blog。
- 蘇煒翔，2015。[字型下載之前，先看看字型是怎麼製作的](https://blog.justfont.com/2015/07/check-this-out-b4-downloading-fonts/)。justfont blog。
- Ruby，2018。[字型版權通識課：保護方式與產業現況](https://blog.justfont.com/2018/10/copyright-course-1/)。justfont blog。
- 蘇煒翔，2019。[有種志業，叫做字型設計](https://blog.justfont.com/2019/01/typedesigners-talk/)。justfont blog。
- 姜呈穎，2023。[下載字型前先看｜為什麼會缺字？](https://blog.justfont.com/2023/06/charactersets)。justfont blog。

---

## 🙏 致謝名單

本專案的完成仰賴開源社群與創作者的貢獻，特此致謝。

### 字型資源

- [Jigmo](https://kamichikoichi.github.io/jigmo/)：參考字型。
- [851ゴチカクット](https://pm85122.onamae.jp/851Gkktt.html)：目標字型範例一。
- [851テガキカクット](https://pm85122.onamae.jp/851H_kktt.html)：目標字型範例二。
- [851チカラヅヨク](https://pm85122.onamae.jp/851ch-dz.html)：目標字型範例三。
- [日花](https://store.justfont.com/font/lithue)：專案主視覺使用字型。

### 其他資源

- [jf7000 當務字集](https://justfont.com/jf7000)：justfont 整理的繁體中文常用字集。
- [Unihan 字集](https://www.unicode.org/charts/unihan.html)：Unicode 收錄的漢字資料。
- [教育部異體字字典](https://dict.variants.moe.edu.tw/)：臺灣教育部的漢字字形資料。
- [justfont](https://justfont.com/)：台灣的字型設計與教育推廣品牌。
- [Google Fonts](https://fonts.google.com/)：Google 提供的免費字型資源庫。

內建字集的來源與授權見[字集聲明](./data/charsets/NOTICE.md)。

---

## 🎓 論文引用

論文中的實驗結果取自 [v1.3.0](https://github.com/wangwenho/HanziGen/tree/v1.3.0)，v2 沿用相同方法並調整了模型設定，重現論文請使用該版本。若本專案有助於您的研究，歡迎引用本論文：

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
