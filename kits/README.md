# Các gói đã dùng để nộp Kaggle

Mỗi file zip là một bản mã nguồn đóng gói để tải lên Kaggle Dataset, được giữ lại làm bằng chứng.
Không sửa các file này. Điểm: càng thấp càng tốt.

| File | Phiên bản (policy / variant) | Điểm Kaggle |
|---|---|---:|
| `a1-kit.zip` | A1, supervisory PID | 0.03904 (1) |
| `a2-kit.zip`, `a2.zip` | A2, hồi nhiệt theo nhu cầu | 0.07872 (1) |
| `a3-kit.zip` | `a3` / `a1_like` | 0.03910 |
| `a4-kit.zip` | `a4` / `smooth` | 0.02660 |
| `a5-kit.zip` | `a4` / `a5` | 0.01489 |
| `a6-kit.zip` | `a4` / `a6` | 0.01477 |
| `a6b-kit.zip` | `a4` / `a6b` | 0.01449 |
| `a8-kit.zip` | `a4` / `a8` | 0.01415 |
| `a9-kit.zip` | `a4` / `a9` | 0.01380 |
| `a10-kit.zip` | `a4` / `a10` | 0.01418 |
| `a14-kit.zip` | `a4` / `a14_wk` | 0.01350 |
| `hbd-kit.zip` | `hbd` / `default` (Safe-HBD v4) | 0.00942 |
| `sg_pomdp-kit.zip` | `sg_pomdp` / `default` | **0.00937** |

(1) Gói không có `KAGGLE_SOURCE.json`, nên việc gắn điểm với đúng file zip này dựa trên tên file.

Các gói từ `a3` trở đi có `KAGGLE_SOURCE.json`, ghi policy, variant, commit và mã sha256 của từng file.
Bên trong các gói dùng đường dẫn và tên file cũ (`a3_policy.py`, `a4_policy.py`), nay là
`band_pid_policy.py` và `dual_max_policy.py`.
