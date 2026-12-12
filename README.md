# Điều khiển HVAC tòa nhà thông minh

Bài tập lớn môn Nhập môn Học máy, xây dựng trên starter kit của cuộc thi
[NeurIPS 2026 Smart Buildings](https://www.kaggle.com/competitions/neurips-2026-smart-buildings/).

Bài toán: một policy duy nhất điều khiển hệ thống HVAC (bộ xử lý không khí, hộp VAV, vòng nước nóng)
của nhiều tòa nhà và nhiều kiểu thời tiết, cân bằng giữa tiện nghi, chi phí năng lượng và phát thải carbon.
Điểm là trung bình trị tuyệt đối của reward mỗi bước trên các kịch bản, **càng thấp càng tốt**.
Mô tả đầy đủ về đề bài, action, observation và cách chấm: [docs/competition-overview.md](docs/competition-overview.md).

## 1. Cấu trúc thư mục

```
smart_buildings/
  baselines/            các policy (baseline của starter kit và của nhóm)
  smart_control/        simulator
  team/rl/              wrapper Gym, mã hóa observation cho PPO, phần mở rộng CtrlX
  buildings/ weather/ training_scenarios/   dữ liệu 30 kịch bản
  evaluate.py           chạy đánh giá policy
scripts/
  kit/                  đóng gói mã nguồn để nộp Kaggle
  tuning/               so sánh và tối ưu tham số
  analysis/             chẩn đoán năng lượng, nhận dạng hệ thống
  ppo/                  huấn luyện và xuất mô hình PPO
kits/                   các gói zip đã nộp (bằng chứng), xem kits/README.md
docs/                   báo cáo thử nghiệm và thiết kế
report/                 báo cáo LaTeX và số liệu JSON
notebooks/              notebook huấn luyện PPO và nộp các controller so sánh
kaggle_submission.ipynb notebook nộp bài
score_leaderboard.py    tính điểm từ thư mục kết quả
check_scales.py         kiểm tra hệ số chuẩn hóa reward
baseline_returns.json   reward của các baseline
```

## 2. Các policy

| File trong `smart_buildings/baselines/` | Cách hoạt động |
|---|---|
| `transfer_policy.py` | Điểm vào khi nộp bài, chọn policy bằng `SUBMISSION_POLICY` và `SUBMISSION_VARIANT` |
| `sg_pomdp_policy.py` | **Bản đang chọn.** SG-POMDP-MPC: theo dõi nhiệt và số người theo đồ thị không gian của zone, hồi nhiệt riêng từng zone, giá trị Bellman và bộ giải liên tục cho các AHU |
| `hbd_policy.py` | Hybrid Heat-Balance Dispatch: mô hình vật lý hộp xám cho từng zone, chọn điểm vận hành theo chi phí, chia chế độ theo khí hậu |
| `dual_max_policy.py` | Chuỗi A4 đến A14: điều khiển từng zone theo dual-max, trim & respond cho AHU, hạ nhiệt khi tòa nhà trống |
| `band_pid_policy.py` | A3: giám sát theo dải tiện nghi, PID và làm mượt action |
| `supervisory_pid.py` | PID có lớp giám sát |
| `demand_recovery_policy.py` | A2: chỉ hồi nhiệt khi có nhu cầu |
| `pid.py`, `pid_plus.py`, `bang_bang.py`, `fixed_setpoint.py`, `all_off.py` | Baseline của starter kit |

Các controller so sánh khác được nộp bằng notebook riêng trong `notebooks/`:

| Notebook | Controller |
|---|---|
| `submit_pid_water_kaggle.ipynb` | `pid_water` |
| `submit_ppo_kaggle.ipynb` | PID + PPO |
| `submit_kac_kaggle.ipynb` | KAC |
| `submit_sadr_v14_kaggle.ipynb`, `submit_sadr_sh_kaggle.ipynb` | SADR v14, SADR + SH |
| `submit_ctrlx_sh_kaggle.ipynb`, `submit_ctrlx_flowmix_kaggle.ipynb` | CtrlX + SH, CtrlX + FlowMix |

## 3. Kết quả trên Kaggle

| Phiên bản | Điểm |
|---|---:|
| PID (mốc) | 0.06753 |
| A1 | 0.03904 |
| A4 | 0.02660 |
| A5 | 0.01489 |
| A9 | 0.01380 |
| A14 | 0.01350 |
| Safe-HBD v4 | 0.00942 |
| SG-POMDP-MPC (tốt nhất) | 0.00937 |

Bảng đầy đủ và gói zip tương ứng: [kits/README.md](kits/README.md).
Phân tích từng bước: [docs/experiment-insights.md](docs/experiment-insights.md).

## 4. Cài đặt

Cần Python 3.12.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .
```

Linux hoặc macOS: `python3.12 -m venv .venv && source .venv/bin/activate && pip install -e .`

Phần PPO cần thêm: `pip install -e ".[learned,rl]"`.

Mọi lệnh dưới đây chạy từ thư mục gốc của repo.

## 5. Chạy đánh giá

```powershell
# Thử nhanh một ngày (không so được với điểm 30 ngày)
python -m smart_buildings.evaluate --policies transfer --buildings building_train_1 --weathers fairbanks_1 --steps 288

# Đủ 30 kịch bản, mỗi kịch bản 8640 bước
python -m smart_buildings.evaluate --policies transfer --results-dir results/my_run

# Tính điểm
python score_leaderboard.py results/my_run --policy transfer
```

Để đổi policy được đánh giá, sửa `SUBMISSION_POLICY` (`sg_pomdp`, `hbd`, `a4`, `a3`) và `SUBMISSION_VARIANT`
trong `transfer_policy.py`. Tên `a3`, `a4` và các variant giữ nguyên như khi nộp bài.

## 6. Nộp bài lên Kaggle

1. Chọn policy trong `transfer_policy.py`.
2. Đóng gói: `python scripts/kit/build_kaggle_kit.py --output kits/<tên>-kit.zip`.
   Bỏ `--output` thì file là `kits/<policy>-kit.zip` và **ghi đè** gói cùng tên.
3. Tải file zip lên thành một Kaggle Dataset.
4. Mở `kaggle_submission.ipynb` trên Kaggle, gắn dữ liệu cuộc thi và Dataset vừa tạo, chỉ gắn một gói.
   Notebook ưu tiên Dataset có slug `sg-pomdp-kit-data`, sau đó `hbd-kit-data`.
5. Chạy notebook, kiểm tra dòng `Submission:` in đúng policy rồi nộp.

## 7. Công cụ thử nghiệm

Đặt `PYTHONPATH` trước khi chạy (PowerShell: `$env:PYTHONPATH = "."`).

```powershell
# So sánh nhiều policy trên cùng kịch bản
python scripts/tuning/run_ablation.py --policies hbd:default sg_pomdp:default --scenarios dev10 --steps 2016 --workers 6

# Tối ưu tham số A8 (chiến lược tiến hóa)
python scripts/tuning/optimize_a8.py --generations 20 --workers 4

# Tối ưu tham số HBD (cần: pip install optuna)
python scripts/tuning/tune_hbd_optuna.py --regime both --steps 1008 --trials 20 --workers 6

# Chẩn đoán
python scripts/analysis/diagnose_devices.py --variant a5 --workers 6
python scripts/analysis/diagnose_gas.py --variant a6b --workers 3
python scripts/analysis/diagnose_energy.py
python scripts/analysis/sysid_probe.py --scenarios building_train_2/denver_8
```

Dựng notebook CtrlX + FlowMix từ notebook Kaggle gốc (phiên bản `376764167`, cần tải về trước):

```powershell
python scripts/kit/build_ctrlx_notebook.py <notebook_gốc.ipynb> <notebook_xuất.ipynb>
```

Script `scripts/tuning/tune_sadr_notebook.py` phục vụ tinh chỉnh notebook SADR, xem `--help`.

PPO:

```powershell
python -m scripts.ppo.train_ppo --help
python -m scripts.ppo.evaluate_ppo --help
```

Notebook huấn luyện trên Kaggle: `notebooks/train_ppo_kaggle.ipynb`; gói mã nguồn cho nó được tạo bằng
`python scripts/ppo/build_ppo_bundle.py`.

## 8. Tài liệu

| File | Nội dung |
|---|---|
| [report/README.md](report/README.md) | Báo cáo cuối kỳ và nguồn số liệu |
| [docs/rl-progress.md](docs/rl-progress.md) | Nhật ký phát triển theo thời gian (dùng đường dẫn cũ) |
| [docs/competition-overview.md](docs/competition-overview.md) | README gốc của starter kit |
| [docs/experiment-insights.md](docs/experiment-insights.md) | Kết quả và phân tích A3 đến A14 |
| [docs/version-checklist.md](docs/version-checklist.md) | Theo dõi từng phiên bản |
| [docs/a1-results.md](docs/a1-results.md) | Kết quả và lý do thiết kế A1 |
| [docs/a2-architecture.md](docs/a2-architecture.md) | Kiến trúc A2 |
| [docs/proposed-architecture.md](docs/proposed-architecture.md) | Kiến trúc đề xuất ban đầu |

## Giấy phép

Apache License 2.0 (xem `LICENSE`). Simulator dựa trên Smart Buildings Simulator của Google (xem `NOTICE`).
