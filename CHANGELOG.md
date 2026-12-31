# 更新日誌

## v2.0.0

- 2027 年 1 月　 日

---

## v1.3.0

- 2026 年 9 月 10 日

### 📚 論文引用

- 本專案論文 [HanziGen: Supervised High-Fidelity Chinese Font Generation via Latent Diffusion Models](https://doi.org/10.1109/ICCE-Taiwan71481.2026.11652402) 已正式收錄於 [IEEE Xplore](https://ieeexplore.ieee.org/abstract/document/11652402)。
- README 開頭新增 ICCE-Taiwan 論文收錄 badge 與 DeepWiki badge，並於文末新增 BibTeX 引用區塊。
- 新增 [`CITATION.cff`](./CITATION.cff) 引用檔，供 GitHub「Cite this repository」與其他工具使用。
- 更新 [`pyproject.toml`](./pyproject.toml) 版本號至 1.3.0。

## v1.2.0

- 2026 年 7 月 11 日

### ✨ 新增功能

- 新增一鍵式管線腳本（[`pipeline.sh`](./scripts/sh/pipeline.sh) 與 [`pipeline.bat`](./scripts/bat/pipeline.bat)），可自動執行從字型分析、模型訓練、字形生成到向量化的完整專案流程。

### 🔧 改進項目

- 將專案套件管理工具從 Conda（`requirements.txt`）遷移至 [uv](https://docs.astral.sh/uv/)（[`pyproject.toml`](./pyproject.toml) / [`uv.lock`](./uv.lock)），以提升套件解析速度並簡化環境管理流程。
- 修改 README 文件中建置環境段落的內容。

### 🐛 問題修復

- 將 scipy 套件版本鎖定為 1.16.2，以避免在部分環境中出現與 clean-fid 套件的相容性問題。

## v1.1.2

- 2026 年 2 月 14 日

### 🔧 改進項目

- 將專案副標題更改為「漢字字型生成與補全系統」。
- 重新繪製 README 文件中所有示意圖（主視覺、模型架構與生成樣本等）。
- 調整 README 文件中部分段落的內容與排版。

## v1.1.1

- 2025 年 10 月 14 日

### 🐛 問題修復

- 將 `.bat` 與 `.sh` 腳本中的完成與錯誤提示訊息移至 `.py` 檔案，避免在部分終端機環境下執行時出現錯誤。

## v1.1.0

- 2025 年 10 月 11 日

### ✨ 新增功能

- 新增 VQ-VAE 與 LDM 模型的接續訓練功能（透過 `RESUME` 腳本參數啟用）。
- 新增 VQ-VAE 與 LDM 模型的混合精度訓練功能（透過 `USE_AMP` 腳本參數啟用）。
- 新增 VQ-VAE 訓練階段的即時字形樣本生成功能（透過 `IMG_SAVE_INTERVAL` 決定生成樣本儲存週期間隔）。
- 支援最新版本的 [Jigmo](https://kamichikoichi.github.io/jigmo/) 字型（該版本已完整涵蓋 [Unicode 17.0](https://www.unicode.org/charts/PDF/Unicode-17.0/) 漢字字集）。
- 新增 Windows 平台的專用腳本（`.bat` 格式腳本）與相關使用說明。

### 🔧 改進項目

- 更新 Unihan 字集至 Unicode 17.0（包含 `ext_c.txt`、`ext_e.txt`、`ext_j.txt` 等 Unihan 字集文件）。
- 改進 `prepare_dataset` 腳本，使其具備自動清理 `data/` 資料夾的功能。
- 改進腳本執行時的終端機提示訊息。
- 調整字形生成樣本的檔案儲存結構。
- 調整 TensorBoard 日誌的檔案儲存結構。
- 將 `extract_charset` 腳本更名為 `split_dataset`。
- 將 `RANDOM_SEED` 腳本參數更名為 `SPLIT_RANDOM_SEED`。
- 完善 README 文件內容。

### 📦 支援套件

- 更新 Python 支援至 3.13。
- 更新 clean-fid 支援至 0.1.25。
- 更新 tensorboard 支援至 2.20.0。
- 更新 torch 支援至 2.7.1。

---

## v1.0.0

- 2025 年 5 月 11 日

### ✨ 新增功能

- 釋出並開源字生字（HanziGen）v1.0.0 原始碼。
