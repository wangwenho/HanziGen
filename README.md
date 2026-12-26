<div align="center">

![logo](./assets/logo.svg)

# 字生字：漢字字型生成與補全系統

![Stars](https://img.shields.io/github/stars/wangwenho/HanziGen?style=for-the-badge&labelColor=c1b8aa&color=edebe5&logo=github&logoColor=black)
![License](https://img.shields.io/github/license/wangwenho/HanziGen?style=for-the-badge&labelColor=c1b8aa&color=edebe5&logo=apache&logoColor=black)
![Release](https://img.shields.io/github/v/release/wangwenho/HanziGen?style=for-the-badge&labelColor=c1b8aa&color=edebe5&logo=semver&logoColor=black)
[![ICCE-Taiwan 2026](https://img.shields.io/static/v1?style=for-the-badge&label=ICCE-Taiwan%202026&message=Published&labelColor=c1b8aa&color=edebe5&logo=ieee&logoColor=black)](https://doi.org/10.1109/ICCE-Taiwan71481.2026.11652402)

</div>

## 📌 專案簡介

本專案為論文〈[HanziGen: Supervised High-Fidelity Chinese Font Generation via Latent Diffusion Models](https://doi.org/10.1109/ICCE-Taiwan71481.2026.11652402)〉的官方實作，該論文已發表於 2026 IEEE ICCE-Taiwan。

> [!IMPORTANT]
> 目前的 v2 版本沿用論文的方法（VQ-VAE 與潛在擴散的兩階段訓練、拼接參考字形作為條件、DDIM 取樣），但在網路大小、超參數、前處理與使用介面上已有調整，論文中的實驗數據不適用於 v2。如需完整復現論文，請使用 [v1.3.0](https://github.com/wangwenho/HanziGen/tree/v1.3.0)。

本系統整合字型分析、模型訓練、缺字生成與字型打包等自動化流程，協助設計師加速字型的開發與補全。

![pipeline](./assets/pipeline.svg)

> [!NOTE]
> 各版本的更新內容請參閱 [GitHub Releases](https://github.com/wangwenho/HanziGen/releases) 或[更新日誌](./CHANGELOG.md)

### 方法概述

本專案以潛在擴散模型（Latent Diffusion Model, LDM）作為圖像生成核心，透過兩階段訓練降低運算成本並學習目標字型的風格，再藉由參考字型的結構引導，生成風格一致的缺字。文中的**目標字型**是你要補字的字型，**參考字型**則用來提供每個字的結構（預設為 Jigmo）。

![concept](./assets/concept.svg)

> [!IMPORTANT]
>
> - 本專案並非通用生成模型，每一套目標字型都需要獨立訓練
> - 本專案不提供字型檔案，請自行準備目標字型（參考字型會自動下載）
> - 本專案不提供權重檔案，請依照使用說明自行訓練模型

---

## 🏗️ 模型架構

本專案的潛在擴散模型由向量量化自編碼器（VQ-VAE）與 U-Net 兩大元件組成，VQ-VAE 負責將高解析度的字形圖像壓縮至離散的潛在空間，同時保留字體的風格與結構特徵，U-Net 則在此空間中進行加噪與去噪，生成高品質且風格一致的字形圖像。

### 第一階段：訓練 VQ-VAE

訓練 VQ-VAE 將字形圖像編碼為離散潛在向量，再重建回原始圖像，訓練目標如下：

$$
\mathcal{L}_{\text{VQ}}=\|\mathbf{x}-\hat{\mathbf{x}}\|_2^2+\|\text{sg}[\mathbf{z}_e]-\mathbf{z}_q\|_2^2+\beta\|\text{sg}[\mathbf{z}_q]-\mathbf{z}_e\|_2^2.
$$

### 第二階段：訓練 LDM

利用預訓練的 VQ-VAE 將參考字形圖像與目標字形圖像分別編碼為離散潛在向量，再將參考向量與加噪後的目標向量拼接，輸入 U-Net 預測雜訊，訓練目標是讓預測誤差最小：

$$
\mathcal{L}_{\text{LDM}}=\mathbb{E}_{\mathbf{z}_0,\mathbf{c},\epsilon,t}\left[\|\epsilon-\epsilon_\theta([\mathbf{z}_t \| \mathbf{c}],t)\|_2^2\right].
$$

### 推論階段：生成字形

推論時從高斯雜訊出發，以參考字形為條件，透過 DDIM 演算法在潛在空間中逐步去噪，最後由解碼器還原出目標風格的字形圖像。

![architecture](./assets/architecture.svg)

---

## ✨ 生成樣本

下圖是字生字在三種不同風格目標字型上的生成結果，每組樣本由上至下依序為參考字形、模型生成結果與目標字形（目標字型未收錄的字以虛線叉號標示）。

<!-- TODO: 樣本圖與限制圖目前是 v1.3.0 的結果，發佈前重繪 -->

![samples](./assets/samples-1.svg)

![samples](./assets/samples-2.svg)

---

## 🚀 使用說明

| 步驟 | 指令 | 產出 |
| :-- | :-- | :-- |
| [1. 安裝環境](#1-安裝環境) | `uv sync` | 虛擬環境 |
| [2. 初始化專案](#2-初始化專案) | `uv run hanzigen init` | 設定檔、參考字型 |
| [3. 準備字型](#3-準備字型) | 修改設定檔 | 指定目標字型 |
| [4. 分析缺字](#4-分析缺字) | `uv run hanzigen analyze` | 覆蓋率與缺字清單 |
| [5. 訓練 VQ-VAE](#5-訓練-vq-vae) | `uv run hanzigen train-vqvae` | 第一階段模型 |
| [6. 訓練 LDM](#6-訓練-ldm) | `uv run hanzigen train-ldm` | 第二階段模型 |
| [7. 評估模型](#7-評估模型) | `uv run hanzigen evaluate` | 評估指標 |
| [8. 生成缺字](#8-生成缺字) | `uv run hanzigen generate` | 缺字圖像 |
| [9. 描繪外框](#9-描繪外框) | `uv run hanzigen vectorize` | SVG 外框 |
| [10. 打包字型](#10-打包字型) | `uv run hanzigen package` | 新字型檔 |

> [!TIP]
> 完成步驟 1 到 3 之後，也可以用 `uv run hanzigen run` [一次執行完整流程](#一次執行完整流程)。

---

### 1. 安裝環境

此步驟將下載本專案並安裝所需套件，請先安裝 [uv](https://docs.astral.sh/uv/#installation)，並確認電腦符合以下需求。

> [!IMPORTANT]
>
> - **作業系統**：Linux（已測試）、Windows 與 macOS（尚未測試）
> - **顯示卡**：NVIDIA 顯示卡，建議 8 GB VRAM 以上
> - **驅動程式**：580 以上
> - **編譯器**：Linux 與 WSL 需要 gcc（`sudo apt install build-essential`），如果沒有安裝或使用原生 Windows，請將設定檔的 `hardware.compile` 改為 `false`

```bash
git clone https://github.com/wangwenho/HanziGen.git
cd HanziGen
uv sync
```

之後的指令都在 `HanziGen/` 資料夾中以 `uv run hanzigen` 執行，不需要另外啟用虛擬環境。

**產出**：`.venv/` 虛擬環境

<details>
<summary>其他硬體的設定方式</summary>

預設安裝 CUDA 13.0 版的 PyTorch，適用於 NVIDIA RTX 與 GTX 16 系列，Apple Silicon Mac 也不需要修改。其他硬體請先修改 `pyproject.toml` 的 `default-groups`，再執行 `uv sync`。

| 硬體 | `default-groups` |
| :-- | :-- |
| NVIDIA RTX、GTX 16 系列（預設） | `["dev", "cu130"]` |
| NVIDIA GTX 900／10 系列、V100 | `["dev", "cu126"]` |
| 沒有 NVIDIA 顯示卡（訓練非常慢） | `["dev", "cpu"]` |

修改後 uv 會一併更新 `uv.lock`，日後要更新專案時，請先執行 `git checkout pyproject.toml uv.lock` 還原，`git pull` 之後再改一次。

</details>

---

### 2. 初始化專案

此步驟將產生設定檔並下載參考字型 [Jigmo](https://kamichikoichi.github.io/jigmo/)，設定檔的檔名就是專案名稱，之後的輸出都會放在 `outputs/my-project/`。

```bash
uv run hanzigen init --config configs/my-project.yaml
```

設定檔會列出所有參數與預設值，各參數的說明放在用到它的步驟中，任何參數也都能用旗標臨時覆蓋，例如 `--ldm.batch-size 8`。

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

此步驟將指定**目標字型**，也就是你要補字的那套字型。請把字型檔（`.ttf` 或 `.otf`）放進 `data/fonts/<target-font>/`，分成多個分卷的字型就把各分卷一起放入，再到 `configs/my-project.yaml` 填入資料夾路徑，其中 `<target-font>` 請換成自己取的名稱，這是唯一必須修改的設定。

```
data/fonts/<target-font>/
└── <target-font>.ttf
```

```yaml
font:
  target: data/fonts/<target-font>
```

> [!CAUTION]
>
> - 請確認目標字型的授權條款允許修改與再發布
> - 僅支援靜態字型，不支援可變字型與字型集（`.ttc`）

**產出**：設定完成的 `configs/my-project.yaml`

<details>
<summary>設定</summary>

| 設定 | 預設值 | 說明 |
| :-- | :-- | :-- |
| `font.target` | `data/fonts/<target-font>` | 目標字型的資料夾 |
| `font.reference` | `data/fonts/jigmo` | 參考字型的資料夾，提供每個字的結構 |

</details>

---

### 4. 分析缺字

此步驟將比對目標字型與各個字集，統計已收錄與缺少的字數，你可以依照結果，把想補的字集清單填入 `generate.charsets`（預設為 Unihan Core 2020），自訂清單則放在 `data/charsets/custom/`，一行一個字。

```bash
uv run hanzigen analyze --config configs/my-project.yaml
```

**產出**：`outputs/my-project/analyze/`

<details>
<summary>設定與範例輸出</summary>

```yaml
generate:
  charsets:
    - data/charsets/tw/moe/l1.txt
    - data/charsets/jp/joyo/all.txt
```

```
╭──────────────────────────────┬─────────┬─────────┬────────┬───────────┬───────────┬───────────╮
│                              │  target │  target │ target │ reference │ reference │ reference │
│ charset                      │ covered │ missing │      % │   covered │   missing │         % │
├──────────────────────────────┼─────────┼─────────┼────────┼───────────┼───────────┼───────────┤
│ data/charsets/tw/moe/l1.txt  │   3,229 │   1,579 │    67% │     4,808 │         0 │      100% │
│ data/charsets/tw/moe/l2.txt  │     449 │   5,884 │     7% │     6,333 │         0 │      100% │
╰──────────────────────────────┴─────────┴─────────┴────────┴───────────┴───────────┴───────────╯
```

</details>

---

### 5. 訓練 VQ-VAE

此步驟將訓練負責壓縮與還原字形圖像的 VQ-VAE，訓練字與驗證字會自動劃分，字形圖像則在訓練時即時渲染。

```bash
uv run hanzigen train-vqvae --config configs/my-project.yaml
```

訓練期間可以另開一個終端機執行以下指令，在瀏覽器開啟 <http://127.0.0.1:5000> 查看損失曲線與預覽圖。

```bash
uv run hanzigen ui
```

**產出**：`outputs/my-project/model/vqvae/`

<details>
<summary>設定與範例輸出</summary>

| 設定 | 預設值 | 說明 |
| :-- | :-- | :-- |
| `vqvae.batch_size` | `8` | 每一步訓練的字數（多張顯示卡時為總數） |
| `vqvae.epochs` | `100` | 訓練週期數 |
| `vqvae.lr` | `0.001` | 起始學習率 |
| `vqvae.min_lr` | `1.0e-06` | 最終學習率，以 cosine 排程下降 |
| `vqvae.grad_clip` | `1.0` | 梯度範數上限，`0` 表示不裁剪 |
| `vqvae.precision` | `bf16-mixed` | 訓練精度，可填 `bf16-mixed`、`16-mixed` 或 `32-true`，RTX 30 系列之前的顯示卡請用 `32-true` |
| `vqvae.seed` | `2027` | 初始權重、資料順序與雜訊的隨機種子 |
| `vqvae.preview_every` | `10` | 每幾個週期存一次預覽圖 |
| `vqvae.commitment_cost` | `0.25` | commitment loss 的權重（上式的 β） |

```
vqvae      1/2  loss 1.7028  val 0.0140  1m23s
vqvae      2/2  loss 0.0106  val 0.0083  1m13s
vqvae      done: best val loss 0.0083 at epoch 2 of 2 -> outputs/my-project/model/vqvae
```

</details>

<details>
<summary>資料與硬體設定</summary>

`data` 與 `hardware` 由訓練與之後的步驟共用，`data.img_size` 與 `data.padding` 在訓練後就不能修改。

| 設定 | 預設值 | 說明 |
| :-- | :-- | :-- |
| `data.img_size` | `512` | 字形圖像的邊長（像素），必須是 64 的倍數 |
| `data.padding` | `0.1` | 字形四周的留白比例，出現超出畫布的警告時再調大 |
| `data.split_ratios` | `[0.8, 0.2]` | 訓練字與驗證字的比例 |
| `data.split_seed` | `2027` | 劃分訓練字與驗證字的隨機種子 |
| `hardware.accelerator` | `auto` | 運算裝置，可填 `auto`、`cuda`、`mps` 或 `cpu` |
| `hardware.devices` | `[0]` | 使用的 NVIDIA 顯示卡編號，訓練會用全部，其他步驟只用第一張（多張顯示卡尚未在實機測試） |
| `hardware.save_memory` | `false` | 顯存不足時開啟，VQ-VAE 的訓練會變慢 |
| `hardware.compile` | `true` | 編譯 U-Net 以加快 LDM 訓練，需要編譯器 |
| `hardware.num_workers` | `4` | 渲染字形與描繪外框的行程數 |

</details>

---

### 6. 訓練 LDM

此步驟將訓練字形生成模型，訓練過程中會定期計算 LPIPS，並保留分數最好的版本。

```bash
uv run hanzigen train-ldm --config configs/my-project.yaml
```

同樣可以用 `uv run hanzigen ui` 查看損失曲線、LPIPS 與預覽圖。

**產出**：`outputs/my-project/model/ldm/`

<details>
<summary>設定與範例輸出</summary>

| 設定 | 預設值 | 說明 |
| :-- | :-- | :-- |
| `ldm.batch_size` | `16` | 每一步訓練的字數（多張顯示卡時為總數） |
| `ldm.epochs` | `200` | 訓練週期數 |
| `ldm.lr` | `0.0003` | 起始學習率 |
| `ldm.min_lr` | `1.0e-06` | 最終學習率，以 cosine 排程下降 |
| `ldm.grad_clip` | `1.0` | 梯度範數上限，`0` 表示不裁剪 |
| `ldm.precision` | `bf16-mixed` | 訓練精度，同 `vqvae.precision` |
| `ldm.seed` | `2027` | 初始權重、資料順序與雜訊的隨機種子 |
| `ldm.preview_every` | `10` | 每幾個週期存一次預覽圖 |
| `ldm.score_every` | `10` | 每幾個週期計算一次 LPIPS |
| `ldm.score_batch_size` | `16` | 計算分數時一次生成的字數 |
| `ldm.sample_steps` | `50` | 預覽圖與分數使用的 DDIM 步數 |
| `ldm.timesteps` | `1000` | 擴散加噪的總步數 |
| `ldm.beta_start` | `0.00085` | sigmoid 雜訊排程第一步的雜訊量 |
| `ldm.beta_end` | `0.012` | 最後一步的雜訊量 |

```
ldm        1/2  loss 0.1202  val 0.0634  0m38s
ldm        2/2  loss 0.0532  val 0.0504  lpips 0.3321  0m35s
ldm        done: best val lpips 0.3321 at epoch 2 of 2 -> outputs/my-project/model/ldm
```

</details>

---

### 7. 評估模型

此步驟將生成模型沒有學過的驗證字，與原字比對後計算 PSNR、SSIM、LPIPS 與 FID，用來判斷模型是否可用。

```bash
uv run hanzigen evaluate --config configs/my-project.yaml
```

**產出**：`outputs/my-project/evaluate/`

<details>
<summary>設定與範例輸出</summary>

| 設定 | 預設值 | 說明 |
| :-- | :-- | :-- |
| `evaluate.batch_size` | `16` | 每次生成的字數 |
| `evaluate.sample_steps` | `50` | DDIM 步數 |
| `evaluate.seed` | `2027` | 隨機種子 |
| `evaluate.fid_features` | `2048` | FID 使用的特徵維度，可填 `64`、`192`、`768` 或 `2048` |

```
evaluate   885 validation glyphs on NVIDIA GeForce RTX 3090
evaluate   LPIPS 0.3321  PSNR 9.12  SSIM 0.7222  FID 233.16
evaluate   done -> outputs/my-project/evaluate
```

</details>

---

### 8. 生成缺字

此步驟將生成目標字型缺少的字，已經生成的圖像會保留，想重畫某個字時，刪掉它的 PNG 再執行一次即可。

```bash
uv run hanzigen generate --config configs/my-project.yaml
```

**產出**：`outputs/my-project/glyphs/png/`

<details>
<summary>設定與範例輸出</summary>

| 設定 | 預設值 | 說明 |
| :-- | :-- | :-- |
| `generate.charsets` | `[data/charsets/unicode/core2020/all.txt]` | 想補的字集清單，可以填多個 |
| `generate.batch_size` | `16` | 每次生成的字數 |
| `generate.sample_steps` | `50` | DDIM 步數 |
| `generate.seed` | `2027` | 隨機種子 |

```
generate   76 to draw, 0 already there
generate   drawing on NVIDIA GeForce RTX 3090
generate   done -> outputs/my-project/glyphs/png
```

</details>

---

### 9. 描繪外框

此步驟將沿著生成圖像的筆畫邊緣描出 SVG 外框。

```bash
uv run hanzigen vectorize --config configs/my-project.yaml
```

**產出**：`outputs/my-project/glyphs/svg/`

<details>
<summary>設定與範例輸出</summary>

| 設定 | 預設值 | 說明 |
| :-- | :-- | :-- |
| `vectorize.threshold` | `128` | 灰階低於此值視為筆畫 |
| `vectorize.speck_size_px` | `4.0` | 移除小於此大小（像素）的雜點 |
| `vectorize.tolerance_px` | `0.5` | 外框與圖像邊緣的最大誤差（像素） |

```
vectorize  76 to trace, 0 up to date
vectorize  done -> outputs/my-project/glyphs/svg
```

</details>

---

### 10. 打包字型

此步驟將生成的字併入目標字型的副本，原本的字型檔不會被修改。新字型沿用目標字型的格式（`.ttf` 或 `.otf`）與分卷，放不下的字會另外分卷，目標字型旁若有授權檔，也會複製到同一個資料夾。

```bash
uv run hanzigen package --config configs/my-project.yaml
```

**產出**：`outputs/my-project/fonts/my-font.ttf`（目標字型為 `.otf` 時是 `my-font.otf`）

<details>
<summary>設定與範例輸出</summary>

| 設定 | 預設值 | 說明 |
| :-- | :-- | :-- |
| `package.family_name` | `my-font` | 新字型的名稱與檔名，不能使用原字型授權保留的名稱 |
| `package.curve_error_units` | `1.0` | `.ttf` 曲線的最大誤差（字型單位），`.otf` 不需要 |

```
package    76 characters added -> outputs/my-project/fonts/my-font.ttf
package    check the license of the original font before sharing the new one
```

</details>

---

### 一次執行完整流程

此指令將依序執行步驟 5 到 10，已經完成的訓練與評估會自動略過，中斷後重新執行同一個指令即可接續，執行期間同樣可以用 `uv run hanzigen ui` 查看訓練狀態。

```bash
uv run hanzigen run --config configs/my-project.yaml
```

### 輸出資料夾

```
outputs/my-project/
├── analyze/     覆蓋率與缺字清單
├── splits/      訓練字與驗證字
├── train/       檢查點與預覽圖
├── model/       訓練完成的模型
├── evaluate/    評估結果
├── glyphs/      生成的 PNG 與 SVG
└── fonts/       新字型
```

---

## ⚠️ 模型限制

遇到筆畫繁複或結構特殊的漢字時，生成結果可能出現筆畫斷裂、變形或結構錯誤（如下圖），正式使用前建議逐字檢查。目前只生成漢字，不包含假名、拉丁字母與符號。

![fail_cases](./assets/limitations.svg)

---

## 📚 參考資料

本專案開發期間，參考了多篇學術論文、網路文章及相關書目，特此彙整以供參考。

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

本專案得以完成，仰賴眾多開源社群、創作者及社群夥伴的無私貢獻，特此致謝。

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

若本專案對您的研究有所幫助，歡迎引用此論文：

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

## 📜 授權條款

本專案採用 Apache License 2.0 授權條款，詳細內容請參閱 [授權條款](./LICENSE)。

> [!NOTE]
>
> - 本專案所引用的部分資源（如 jf7000 字集）可能受其原始授權條款（如 CC BY-SA 4.0）約束，使用時請遵循其原始規範
