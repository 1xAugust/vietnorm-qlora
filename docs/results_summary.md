# Tổng hợp Kết quả Thực nghiệm Đã Xác minh (Issues #11 – #15)

Mọi số liệu dưới đây được sinh trên Google Colab NVIDIA Tesla T4 (`Python 3.12.12`, `PyTorch 2.9.0+cu126`, `CUDA 12.6`, `Transformers 4.57.6`, `TRL 0.29.1`, `PEFT 0.18.1`, `BitsAndBytes 0.49.2`) và đã xác minh CRC / SHA-256 / tái tính CPU byte-for-byte trên toàn bộ các run. Raw dataset và raw predictions không được đưa lên repository công khai.

## 1. Thông số Huấn luyện QLoRA 1k / 3k / 5k (Issue #14, commit `43843a5`)

- Cấu hình bất biến: [benchmarks/v1-l4/experiment_14_config.json](../benchmarks/v1-l4/experiment_14_config.json)
- Tham số: `18,464,768` trainable FP32 / `1,562,179,072` tổng logic (`1.1820%`), 392 tensor LoRA FP32 mỗi run (`lora_B` 196/196 khác 0).

| Subset Train | Run ID | Steps (2 ep) | Train Loss | Dev Loss (Ep 1 -> Ep 2) | Peak VRAM (Alloc / Res) | Train / Total Time (s) |
|---:|---|---:|---:|---:|---:|---:|
| `1,000` | `t4-qlora-1000-20261214T185207Z-66d739` | `250` | `0.278603` | `0.337886` -> `0.316298` | `2,024.75 / 2,690 MiB` | `1,741.51 / 1,863.98` |
| `3,000` | `t4-qlora-3000-20261214T194556Z-0fa8f3` | `750` | `0.199364` | `0.250074` -> `0.225516` | `2,024.75 / 3,146 MiB` | `4,635.67 / 4,769.07` |
| `5,000` | `t4-qlora-5000-20261215T035214Z-a948a1` | `1,250` | `0.168424` | `0.201334` -> `0.181027` | `2,024.22 / 2,830 MiB` | `6,854.84 / 6,955.44` |

## 2. Kết quả Đánh giá Protocol Khóa `v1-l4` (Issues #11, #12, #15)

### Held-out Test (`N = 1,045`, `D_baseline = 2,404`, `13,493` gold tokens)

| Hệ thống | EM ↑ | Exact Count | CER ↓ | ERR (v2) ↑ | $D_s$ ↓ | Prec. | Recall | Thời gian (s) | Peak VRAM (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Identity (`#11`) | `0.000000` | `0` | `0.099024` | `0.000000` | `2,404` | `null` | `0.000000` | CPU | — |
| Untuned Qwen (`#12`) | `0.025837` | `27` | `0.347757` | `-1.413894` | `5,803` | `0.054809` | `0.108569` | `1,287.396` | `1,472 / 1,572` |
| QLoRA 1k (`ckpt-250`) | `0.407656` | `426` | `0.058118` | `0.485441` | `1,237` | `0.630755` | `0.586938` | `1,258.045` | `1,472 / 1,648` |
| QLoRA 3k (`ckpt-750`) | `0.543541` | `568` | `0.037551` | `0.641847` | `861` | `0.772328` | `0.694260` | `1,267.066` | `1,472 / 1,648` |
| **QLoRA 5k (`ckpt-1250`)** | **`0.589474`** | **`616`** | **`0.033049`** | **`0.688020`** | **`750`** | **`0.792243`** | **`0.739185`** | **`1,256.151`** | **`1,472 / 1,648`** |

### Dev (`N = 1,050`, `D_baseline = 2,424`)

- **Untuned Qwen:** `EM=0.022857` (24), `CER=0.302770`, `ERR=-1.307756`, `D_s=5,594`, `Prec=0.053485`, `Rec=0.100660`, `1,077.096s`.
- **QLoRA 1k:** `EM=0.440000` (462), `CER=0.068083`, `ERR=0.412129`, `D_s=1,425`, `Prec=0.596861`, `Rec=0.596122`, `1,291.473s`.
- **QLoRA 3k:** `EM=0.542857` (570), `CER=0.035818`, `ERR=0.629950`, `D_s=897`, `Prec=0.764355`, `Rec=0.686469`, `1,324.732s`.
- **QLoRA 5k:** `EM=0.589524` (619), `CER=0.030796`, `ERR=0.685644`, `D_s=762`, `Prec=0.793421`, `Rec=0.746287`, `1,307.132s`.

## 3. Phân nhóm Lỗi trên Test (không chứa raw text)

- **QLoRA 1k:** exact `426`, under_norm_unchanged `35`, partial_fix `289`, over_norm/regressed `295`, drift_risk `6`; bảo toàn số `154/154`, tên riêng `60/68 (+2 spurious)`, dấu câu `424/426`.
- **QLoRA 3k:** exact `568`, under_norm_unchanged `35`, partial_fix `279`, over_norm/regressed `163`, drift_risk `4`; bảo toàn số `154/154`, tên riêng `66/68 (+1 spurious)`, dấu câu `426/426`.
- **QLoRA 5k:** exact `616`, under_norm_unchanged `25`, partial_fix `263`, over_norm/regressed `141`, drift_risk `2`; bảo toàn số `153/154`, tên riêng `67/68 (+2 spurious)`, dấu câu `426/426`.
- Chuyển đổi cặp: `1k -> 3k` sửa thêm `162` và hỏng `20`; `3k -> 5k` sửa thêm `79` và hỏng `31`; `1k -> 5k` sửa thêm `213` và hỏng `23`.
