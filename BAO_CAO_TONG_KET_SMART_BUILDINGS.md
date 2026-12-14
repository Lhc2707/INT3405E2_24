# BÁO CÁO KỸ THUẬT TỔNG KẾT DỰ ÁN: ĐIỀU KHIỂN TỐI ƯU HỆ THỐNG HVAC TÒA NHÀ THÔNG MINH ĐA KHÍ HẬU (`V0` $\rightarrow$ `V9`)

- **Cuộc thi / Bài toán:** NeurIPS 2026 Smart Buildings Competition — *Zero-Shot Generalizable HVAC Control* (`INT3405E2_24`)
- **Nhánh phát triển:** `cuong` ([starter-kit/](file:///c:/Users/Admin/Desktop/INT3405E2_24/starter-kit))
- **Ràng buộc triển khai thực tế:** Suy luận `100%` Offline, thuần `NumPy` + thư viện chuẩn Python (không phụ thuộc GPU/PyTorch khi chấm điểm), độ trễ `< 1.0 ms/bước` trên tòa nhà lớn nhất 85 phòng, `guarded_steps = 0` tuyệt đối, tổng quát hóa zero-shot sang **30 kịch bản tòa nhà ẩn** trên Kaggle.
- **Thành tựu nổi bật trên Kaggle Leaderboard:** Kéo mức phạt trung bình từ các bộ điều khiển công nghiệp chuẩn (`PID + Water Reset` $\approx 0.024\text{–}0.158/\text{step}$) xuống **`0.00948` (`V1`) $\rightarrow$ `0.00946` (`V2`) $\rightarrow$ `0.00935` (`V7-GraphExact`) $\rightarrow$ `0.00931` (`V8-Local CMA-ES`)**, và tiếp tục nâng cấp lên **`V8.5-Local`** cùng kiến trúc thích nghi ngữ cảnh **`V9`**.

---

## MỤC LỤC
1. [Tổng quan Bài toán & Kiểm toán Toán học Môi trường Mô phỏng 3D](#1-tổng-quan-bài-toán--kiểm-toán-toán-học-môi-trường-mô-phỏng-3d)
2. [Sơ đồ Tiến hóa Kiến trúc Toàn trình (`V0` $\rightarrow$ `V9`)](#2-sơ-đồ-tiến-hóa-kiến-trúc-toàn-trình-v0--v9)
3. [Chi tiết Từng Thế hệ Đột phá, Kiểm toán Lỗi & Kết quả Ablation](#3-chi-tiết-từng-thế-hệ-đột-phá-kiểm-toán-lỗi--kết-quả-ablation)
   - [3.1. Giai đoạn 1 (`V0` & `V1`): Lõi Cân bằng Nhiệt RC & Mạng Giám sát 2 Tầng (`0.00948` LB)](#31-giai-đoạn-1-v0--v1-lõi-cân-bằng-nhiệt-rc--mạng-giám-sát-2-tầng-000948-lb)
   - [3.2. Giai đoạn 2 (`V2`): Kiểm toán Phân rã Điểm phạt & Khớp Hàm Mục tiêu Thật (`0.00946` LB)](#32-giai-đoạn-2-v2-kiểm-toán-phân-rã-điểm-phạt--khớp-hàm-mục-tiêu-thật-000946-lb)
   - [3.3. Giai đoạn 3 (`V3` & `V2.5`): Thử nghiệm Xung PWM AHU & Tinh lọc Không Rủi ro](#33-giai-đoạn-3-v3--v25-thử-nghiệm-xung-pwm-ahu--tinh-lọc-không-rủi-ro)
   - [3.4. Giai đoạn 4 (`V4`): Kiểm toán Tổng quát hóa 30 Tòa Ẩn, Học Vỏ `UA` & Pre-Cooling](#34-giai-đoạn-4-v4-kiểm-toán-tổng-quát-hóa-30-tòa-ẩn-học-vỏ-ua--pre-cooling)
   - [3.5. Giai đoạn 5 (`V5`, `V6` & `V7`): Từ Residual PPO đến Đột phá Đồ thị Hình học Tường `V7-GraphExact` (`0.00935` LB)](#35-giai-đoạn-5-v5-v6--v7-từ-residual-ppo-đến-đột-phá-đồ-thị-hình-học-tường-v7-graphexact-000935-lb)
   - [3.6. Giai đoạn 6 (`V8`): Hiệu chỉnh Hậu kiểm 20D `tanh` bằng Full-Covariance Mirrored CMA-ES (`0.00931` LB)](#36-giai-đoạn-6-v8-hiệu-chỉnh-hậu-kiểm-20d-tanh-bằng-full-covariance-mirrored-cma-es-000931-lb)
   - [3.7. Giải mã Khoa học Cặp Đối chứng `V8-Local (0.00931)` vs `V8-Cloud (0.00934)`](#37-giải-mã-khoa-học-cặp-đối-chứng-v8-local-000931-vs-v8-cloud-000934)
   - [3.8. Giai đoạn 7 (`V8.5` & `V9`): Phối hợp Bơm Chung 2 Vòng & Thích nghi Ngữ cảnh Đa Khí hậu 18D](#38-giai-đoạn-7-v85--v9-phối-hợp-bơm-chung-2-vòng--thích-nghi-ngữ-cảnh-đa-khí-hậu-18d)
4. [Bảng Tổng hợp Điểm số Toàn Dự án (Local 8640 Bước & Kaggle Leaderboard)](#4-bảng-tổng-hợp-điểm-số-toàn-dự-án-local-8640-bước--kaggle-leaderboard)
5. [Các Bài học Kỹ thuật Cốt lõi & Xử lý Sự cố Hạ tầng Kaggle](#5-các-bài-học-kỹ-thuật-cốt-lõi--xử-lý-sự-cố-hạ-tầng-kaggle)
6. [Danh mục Mã nguồn & Sản phẩm Đóng gói](#6-danh-mục-mã-nguồn--sản-phẩm-đóng-gói)

---

## 1. Tổng quan Bài toán & Kiểm toán Toán học Môi trường Mô phỏng 3D

### 1.1. Đặc tả Môi trường Vật lý & Không gian Hành động Lai (`HybridActionEnvironment`)
Mỗi kịch bản trong cuộc thi là một tòa nhà thương mại nhiều tầng (`2–3 tầng`, `30–85+ phòng/VAV`, `3–9+ cụm xử lý không khí AHU`, `126.000 – 272.000` ô thể tích hữu hạn 3D) được giải bằng phương trình đạo hàm riêng đối lưu – dẫn nhiệt ngẫu nhiên (`StochasticConvectionSimulator`) với bước điều khiển $\Delta t = 300\text{ s}$ (5 phút) trong suốt **30 ngày liên tục ($T = 8640$ bước)** trên 5 đới khí hậu đối lập:
- **Cực hàn Bắc Cực:** `fairbanks` (nhiệt độ ngoài trời xuống tới $-42^\circ\text{C} \approx 231\text{ K}$).
- **Ôn đới lục địa biên độ ngày đêm rất lớn:** `denver` (đêm đóng băng, trưa nắng ấm).
- **Sa mạc khô nóng cực đại:** `phoenix` (đỉnh chiều $> 43^\circ\text{C} \approx 316\text{ K}$, sáng sớm dịu mát).
- **Cận nhiệt đới ẩm giao mùa:** `atlanta` (cả sưởi sáng sớm lẫn làm mát chiều, có tòa vỏ mỏng rò nhiệt cao $U = 2.08\text{ W/m}^2\text{K}$).
- **Nhiệt đới xích đạo nóng ẩm 24/7:** `singapore` (đêm vẫn $> 295\text{ K}$, không bao giờ có gió tươi mát miễn phí).

Tại mỗi bước 5 phút, bộ điều khiển phải xuất đồng thời vector hành động lai (`discrete_action` + `continuous_action` chuẩn hóa về $[-1, 1]$) thỏa mãn các **biên cứng vật lý** đã kiểm toán từ mã nguồn `air_handler.py`, `vav.py`, `boiler.py`:

| Thiết bị | Biến điều khiển | Biên vật lý thật & Ràng buộc cứng của Simulator |
| :--- | :--- | :--- |
| **Cụm AHU $a = 1..K$** | `run_command` (Rời rạc) | $\{0, 1\}$. Khi `0` (OFF): lưu lượng gió = $0$, quạt = $0\text{ W}$, chiller = $0\text{ W}$, không chịu thuế gió tươi. |
| **Cụm AHU $a = 1..K$** | `static_pressure_setpoint` ($P_{\text{st}, a}$) | $[0, 2000]\text{ Pa}$ (sàn vận hành hiệu quả $200\text{ Pa}$). Công suất quạt $P_{\text{fan}, a} = \dfrac{Q_{\text{air}, a} \cdot P_{\text{st}, a}}{0.90}$. |
| **Cụm AHU $a = 1..K$** | `supply_air_temp_setpoint` ($T_{\text{sat}, a}$) | $[285.0, 305.0]\text{ K}$. Nếu $T_{\text{sat}, a} < T_{\text{mix}, a}$, Chiller chạy với $\text{COP} = 3.5$. |
| **Cụm AHU $a = 1..K$** | `recirculation_command` ($r_a$) | Kẹp trần cứng ở **$0.70$** $\Rightarrow$ **bắt buộc hút tối thiểu $30\%$ gió ngoài trời** mỗi khi AHU bật (`Thuế thông gió OA Tax`). |
| **Hộp VAV phòng $z = 1..N_z$** | `damper_percentage_command` ($d_z$) | Kẹp sàn cứng ở **$0.10$** khi AHU bật ($Q_z \propto d_z \sqrt{P_{\text{st}, a} / 2000}$); van nước nóng reheat bị cắt trần nhiệt gió thổi ở **$308.15\text{ K}$** ($35^\circ\text{C}$). |
| **Trạm Nước nóng Trung tâm** | `supply_water_temp_setpoint` ($T_{\text{hw}}$) | $[310.0, 350.0]\text{ K}$, bồn chứa $1.5\text{ m}^3$, tốc độ tăng nhiệt tối đa $+0.5\text{ K/phút}$ ($+2.5\text{ K/bước}$), giảm tự nhiên $-0.1\text{ K/phút}$. |
| **Bơm Nước nóng Chung** | `differential_pressure` ($\Delta P_{\text{pump}}$) | $[0.0, 20.0]\text{ bar}$ dùng chung cho toàn bộ $K$ AHU; công suất điện $P_{\text{pump}} = 3.0612 \cdot Q_{w,\text{tot}} \cdot \Delta P_{\text{pump}}$. |

### 1.2. Công thức Hàm Reward Thật của Simulator
Qua kiểm toán trực tiếp mã nguồn `reward_function`, điểm thưởng mỗi bước 5 phút luôn âm ($R_t \le 0$) và điểm xếp hạng trên Kaggle Leaderboard là **mức phạt trung bình mỗi bước** $\mathcal{L} = \frac{1}{T}\sum_{t=1}^{T} |R_t|$ (**càng nhỏ càng tốt**):

$$|R_t| = \underbrace{0.6 \cdot L_{\text{comfort}}(t)}_{\text{Phạt Tiện nghi / Năng suất}} + \underbrace{0.2 \cdot L_{\text{energy}}(t)}_{\text{Chi phí Điện + Gas (USD)}} + \underbrace{0.2 \cdot L_{\text{carbon}}(t)}_{\text{Phát thải Carbon (kgCO}_2\text{)}}$$

Trong đó:
1. **Phạt tiện nghi chuẩn hóa theo tỷ trọng người hiện diện (`Zero-False-Negative Cliff`):**
   - Khi tổng số người trong tòa nhà $N(t) = \sum_{z=1}^{N_z} O_z(t) = 0$: **$L_{\text{comfort}}(t) = 0$ tuyệt đối** (dù đang trong khung giờ hành chính hay ngày nghỉ lễ).
   - Khi $N(t) > 0$: mức phạt tỉ lệ với tỷ phần người của từng phòng $\dfrac{O_z(t)}{N(t)}$ nhân với hàm lệch biên nhiệt độ $\phi(\delta_z)$ (tuyến tính với $\delta_z \in [0, 5]\text{ K}$ tương đương **$\approx 114.286\text{ W/K}$** quy đổi theo công suất gas AHU, và nhảy sang phạt bậc hai $5 + 0.2(\delta_z - 5)^2$ khi $\delta_z > 5\text{ K}$).
   - *Hệ quả sống còn:* Vào cuối buổi chiều (`17:30–18:45`) khi cả tòa nhà chỉ còn $N(t) = 1\text{–}2$ người ở lại làm muộn, chỉ cần thả nhầm đúng căn phòng còn người đó lệch $1\text{ K}$ sẽ làm toàn bộ trọng số $\frac{O_z}{N(t)} = 100\%$ dồn vào phòng đó, trả giá đắt gấp hàng chục lần tiền điện tiết kiệm được!
2. **Biểu giá Điện TOU & Cường độ Carbon theo giờ:**
   - Giá điện ngày thường: **$0.16\text{ \$/kWh}$** (`19:00–06:00`), **$0.18\text{ \$/kWh}$** (`06:00–12:00`), **$0.20\text{ \$/kWh}$** (`12:00–19:00`); cuối tuần cố định $0.16\text{ \$/kWh}$. Cường độ carbon lưới điện dao động theo giờ từ **$87.79$ đến $104.74\text{ kgCO}_2/\text{MWh}$** (đỉnh vào buổi chiều).
   - Khí tự nhiên (Boiler): giá rẻ theo mùa ($6.69\text{–}9.02\text{ \$/MMBtu} \approx 0.0258\text{ \$/kWh}$) nhưng phát thải carbon cực nặng (**$181.25\text{ kgCO}_2/\text{MWh}$**), khiến thành phần **Carbon chiếm tới $52\%\text{–}72.4\%$ tổng điểm phạt** ở các kịch bản có sưởi!

---

## 2. Sơ đồ Tiến hóa Kiến trúc Toàn trình (`V0` $\rightarrow$ `V9`)

```mermaid
flowchart TD
    V0["V0: OptimizedHeatBalancePolicy<br/>Lõi RC + Grid Search Coarse-to-Fine<br/>atlanta_2: -22.70"] --> V1["V1: SupervisoryHybridPolicy<br/>MLP 12-16-4 (30-min) + CMA-ES<br/>Kaggle LB: 0.00948"]
    V1 -->|"Kiểm toán Loss Decomposition<br/>4 lãng phí cấu trúc"| V2["V2: BreakthroughPhysicsPolicy<br/>Hàm mục tiêu TOU/Carbon thật + JIT + Boiler Coast<br/>Kaggle LB: 0.00946"]
    V2 --> V3["V3: PulseWidthBreakthroughPolicy<br/>Thử nghiệm PWM Xung Nhiệt AHU<br/>Thắng cực lạnh, hụt nhẹ khí hậu nóng"]
    V2 --> V25["V2.5: RefinedBreakthroughPolicy<br/>Zero-OA-Tax Co-Heat + SimCR Guard + Night Flush RC<br/>8-Scen 8640st: 0.011207/step"]
    V3 -.->|"Chắt lọc Zero-OA-Tax & Mode-Sep"| V25
    V25 -->|"Kiểm toán 30 Tòa ẩn<br/>Sticky OccNorm + Online UA + Pre-Cool"| V4["V4: BreakthroughV4Policy (V4-Core)<br/>Học vỏ rò nhiệt U_z + Bơm chung + Pre-12h Economizer<br/>8-Scen 8640st: 0.011174/step"]
    V4 --> V5["V5: HybridV5Policy (Residual PPO)<br/>DeepSets Per-AHU Actor-Critic<br/>Phát hiện giới hạn nhiễu Critic PDE 3D"]
    V4 --> V6["V6: BreakthroughV6Policy<br/>Ablation 4 mô-đun: Phát hiện Per-AHU JIT"]
    V6 --> V7["V7: BreakthroughV7Policy (V7-GraphExact)<br/>Đồ thị Hình học Tường zone_map (SNR 5.9-12.6) + Bayes Occ<br/>Kaggle LB: 0.00935"]
    V7 -->|"Full-Covariance Mirrored CMA-ES<br/>20D Smooth Asymmetric tanh(z)"| V8["V8: BreakthroughV8Policy<br/>V8-Cloud: 0.00934 LB | V8-Local: 0.00931 LB"]
    V8 -->|"Neo trên V8-Local (0.00931)<br/>+ 2-Pass Shared Pump + Large-Bldg JIT"| V85["V8.5: BreakthroughV85Policy (V8.5-Local)<br/>8-Scen 8640st Record: 0.011146/step"]
    V85 -->|"18D Drift-Proof Contextual Adapter<br/>5 Khí hậu + Ghim cố định Worker"| V9["V9: BreakthroughV9Policy<br/>Thích nghi Ngữ cảnh Tòa nhà & TOU 18D"]
```

---

## 3. Chi tiết Từng Thế hệ Đột phá, Kiểm toán Lỗi & Kết quả Ablation

### 3.1. Giai đoạn 1 (`V0` & `V1`): Lõi Cân bằng Nhiệt RC & Mạng Giám sát 2 Tầng (`0.00948` LB)
- **Nền tảng `V0` ([my_policy.py](file:///c:/Users/Admin/Desktop/INT3405E2_24/starter-kit/my_policy.py) — `OptimizedHeatBalancePolicy`):**
  - Ước lượng trực tuyến mô hình nhiệt điện trở – tụ nhiệt (RC) từng phòng (`_observe`: khối nhiệt tường/sàn `mass`, hệ số đáp ứng `gain`, tải nhiễu nền `disturbance`), nhận diện phòng trống khi có 1 người rời đi bằng chữ ký nhiệt `70 W` (`_sense`), và giải bài toán chọn $(P_{\text{st}}, T_{\text{sat}}, r)$ theo 2 bước lưới thô – lưới tinh (`Coarse-to-Fine`, $10 \times 11 \times 8 \rightarrow 5 \times 5 \times 5$).
  - Đạt **`-22.67` / `-22.70`** trên `building_train_1/atlanta_2` (tốt hơn **gấp 9 lần** baseline mạnh nhất của BTC là `pid_water = -208.21`).
- **Kiến trúc `V1` (`SupervisoryHybridPolicy` + [supervisory_env.py](file:///c:/Users/Admin/Desktop/INT3405E2_24/starter-kit/supervisory_env.py) + [train_supervisor.py](file:///c:/Users/Admin/Desktop/INT3405E2_24/starter-kit/train_supervisor.py)):**
  - Bọc mạng nơ-ron Giám sát `12 -> 16 -> 4` (`ReLU` + `tanh`, cập nhật mỗi 6 bước = 30 phút) điều chỉnh 4 tham số vĩ mô (`cool_shift`, `heat_shift`, `elec_scale`, `margin_scale`) với **Zero-Initialization** (`W2 = 0, b2 = 0`) đảm bảo khớp chính xác `-22.67` trước khi học.
  - Vá lỗi an toàn đa tòa nhà `self.last_action = None` trong `reset()` và sửa thành công lỗi crash `AttributeError: module 'numba' has no attribute 'core'` trên container Python 3.13 read-only của Kaggle.
  - Huấn luyện CMA-ES 2 pha trên 5 kịch bản khí hậu, kéo `atlanta_2` lên **`-22.5838`**, đạt mốc điểm đầu tiên trên Kaggle Leaderboard: **`0.00948`**.

### 3.2. Giai đoạn 2 (`V2`): Kiểm toán Phân rã Điểm phạt & Khớp Hàm Mục tiêu Thật (`0.00946` LB)
Thay vì mò mẫm thêm tham số mạng nơ-ron, nhóm viết công cụ kiểm toán [diagnose_losses.py](file:///c:/Users/Admin/Desktop/INT3405E2_24/starter-kit/diagnose_losses.py) ([loss_diagnosis_report.txt](file:///c:/Users/Admin/Desktop/INT3405E2_24/starter-kit/loss_diagnosis_report.txt)) bóc tách 8640 bước của `V1` trên 4 kịch bản đại diện và phát hiện **4 nút thắt vật lý khổng lồ**:
1. **Khóa cứng `HOT_WATER_BOOST = 350 K` suốt 2 tiếng (`k + 24`):** Ngốn tới **`70.0%` tổng lượng gas** ở `denver_8` (`19.14 / 30.71` điểm phạt) và **`60.4%` tổng lượng gas** ở `fairbanks_8` (`103.20 / 176.92` điểm phạt).
2. **Đường dốc tiền điều hòa sáng sớm kéo dài 3 tiếng:** Làm mất **`32.4% – 33.5%` tổng điểm phạt cả tháng** chỉ trong khung giờ tòa nhà chưa có một ai đến (`03:00–06:00` sáng) vì mở AHU sớm đồng nghĩa hút 30% gió đóng băng ngoài trời vào đun!
3. **Lỗi `capacity = ceil(peak / nz) = 2` trong `_sense()`:** Trên các tòa có trung bình $> 1.0$ người/phòng (`denver_8`, `fairbanks_8`), `capacity` bị làm tròn lên `2` khiến các phòng chỉ có 1 người đi vào rồi 1 người đi ra không bao giờ đạt `credit >= 2` $\rightarrow$ bỏ lỡ **`90.8% – 93.7%`** số bước thả trôi phòng trống tiềm năng!
4. **Lệch tỷ trọng hàm mục tiêu nội bộ:** `ELECTRIC_WEIGHT = 1.9` cố định (thực tế biến thiên `1.90 – 2.36` theo giờ cao điểm TOU & Carbon), `PUMP_W_COEFF = 4.0` (thực tế `3.0612`), `COMFORT_W_PER_K = 30.000` cố định (thực tế $\approx 114.286 \cdot K / N_{\text{active}}$ kèm nhánh bậc hai).

Triển khai [my_policy_v2.py](file:///c:/Users/Admin/Desktop/INT3405E2_24/starter-kit/my_policy_v2.py) (`BreakthroughPhysicsPolicy`) giải quyết trực diện cả 4 nút thắt (khớp hàm mục tiêu TOU/Carbon thật, tiền điều hòa **Just-in-Time**, bỏ khóa `350 K` + xả nhiệt bồn cuối ngày, nhận diện 2 chiều & Night Flush):
- Giảm tổng điểm phạt 4 kịch bản từ `-239.9766` xuống **`-238.3290`** (`-0.69%` local), thắng cả 4/4 kịch bản và đưa điểm Kaggle Leaderboard từ `0.00948` xuống **`0.00946`** ([kaggle_submission_v2.ipynb](file:///c:/Users/Admin/Desktop/INT3405E2_24/starter-kit/kaggle_submission_v2.ipynb)).

### 3.3. Giai đoạn 3 (`V3` & `V2.5`): Thử nghiệm Xung PWM AHU & Tinh lọc Không Rủi ro
- **Kiểm toán dư địa `V2` ([audit_v2_headroom.py](file:///c:/Users/Admin/Desktop/INT3405E2_24/starter-kit/audit_v2_headroom.py)):** Xác nhận Simulator không phạt bật/tắt `run_command` của AHU nhưng kẹp cứng `DAMPER_FLOOR = 0.10` và `RECIRCULATION_CAP = 0.70`.
- **Thử nghiệm `V3` ([my_policy_v3.py](file:///c:/Users/Admin/Desktop/INT3405E2_24/starter-kit/my_policy_v3.py) — `PulseWidthBreakthroughPolicy`):** Thiết kế cơ chế nạp nhiệt đồng bộ theo xung rồi tắt hẳn AHU (Charge-and-Coast PWM). Kết quả 8640 bước ([v3_evaluation_report.txt](file:///c:/Users/Admin/Desktop/INT3405E2_24/starter-kit/v3_evaluation_report.txt)): thắng trên kịch bản cực lạnh `fairbanks_8` (`-175.93 -> -175.80`, cắt đấu đá nhiệt `SimCR` từ `2.82 -> 1.21`), nhưng hụt nhẹ ở khí hậu nóng `phoenix_8` (`-9.72 -> -9.80`) vì công suất quạt tăng phi tuyến khi dồn lưu lượng vào xung ngắn so với chạy đều ở sàn áp suất `200 Pa`.
- **Tích hợp chọn lọc `V2.5` ([my_policy_v2_5.py](file:///c:/Users/Admin/Desktop/INT3405E2_24/starter-kit/my_policy_v2_5.py) — `RefinedBreakthroughPolicy`):** Loại bỏ hoàn toàn PWM làm mát, chỉ giữ lại **4 nâng cấp thắng chắc**: (1) Sưởi đệm **Zero-OA-Tax** tận dụng luồng gió sàn `0.10` sẵn có khi trời rét, (2) Tách chế độ Sưởi/Làm mát chống đấu đá nhiệt `SimCR`, (3) Căn chỉnh chính xác mốc chấm biên 5 phút `wait_time()` (`05:55 -> 06:00` và `18:55 -> 19:00`), và (4) Night Flush có khóa dự báo RC không làm lạnh quá đà vào sáng hôm sau. Kéo mức phạt trung bình 8 kịch bản từ `0.011256` xuống **`0.011207/step`**.

### 3.4. Giai đoạn 4 (`V4`): Kiểm toán Tổng quát hóa 30 Tòa Ẩn, Học Vỏ `UA` & Pre-Cooling
Nhận thấy trên 4 kịch bản gốc `V2` giảm `-0.69%` nhưng ra Kaggle giảm `-0.21%` (`0.00948 -> 0.00946`), nhóm thực hiện **Kiểm toán Tổng quát hóa** ([audit_v4_headroom.py](file:///c:/Users/Admin/Desktop/INT3405E2_24/starter-kit/audit_v4_headroom.py)) và mở rộng chuẩn đánh giá lên **8 kịch bản phân tầng × 8640 bước** (`VAL_8_SCENARIOS`, trung bình `~0.0112/step`, bao phủ thêm `fairbanks_1` `-42°C`, `singapore_4` 79 phòng, `atlanta_8` vỏ mỏng `U = 2.08`, `phoenix_4` sa mạc nắng gắt).

Bốn phát hiện kỹ thuật quan trọng được đưa vào [my_policy_v4.py](file:///c:/Users/Admin/Desktop/INT3405E2_24/starter-kit/my_policy_v4.py) (`BreakthroughV4Policy`):
1. **Bẫy giải mã chuẩn hóa số người `_occupant_count()` cho tòa đông người ($N = 125..500+$):** Trong `environment.py`, nếu `occupancy_normalization_constant = 125.0`, tín hiệu quan sát là $(N - 125)/126$. Khi tòa nhà có đúng $N = 125$ người, giá trị bằng `0.0` — nếu giải mã ngây thơ theo từng bước sẽ tưởng tòa nhà **0 người** và tắt toàn bộ HVAC giữa trưa! `V4` chốt cờ chuẩn hóa bền vững (`sticky`) ngay từ bước đêm trống người đầu tiên (`raw < -0.1`), đảm bảo giải mã chính xác 100% ở cả hai chế độ `C = 0.0` và `C = 125.0` ([v4_occnorm125_check.txt](file:///c:/Users/Admin/Desktop/INT3405E2_24/starter-kit/v4_occnorm125_check.txt)).
2. **Học trực tuyến hệ số rò nhiệt vỏ tòa nhà $U_z$ (`ua_z` W/K) ngay từ đêm đầu tiên:** Giúp tách phần nhiệt thất thoát qua tường ngoại thất $ua_z (T_{\text{out}} - T_z)$ khỏi phần dư nội nhiệt, cứu phạt Comfort trên các tòa vỏ kính mỏng $U = 2.08$ (`atlanta_8`).
3. **Tối ưu áp suất bơm nước nóng dùng chung & Xả nhiệt bồn $1.5\text{ m}^3$ cho mọi khí hậu:** Mở khóa thu hoạch nhiệt tích trữ trong bồn nước nóng 35 phút cuối ngày ngay cả ở `-42°C` (`fairbanks_1`).
4. **Pre-Cooling khối nhiệt sàn/tường trước cao điểm 12:00:** Tận dụng gió mát buổi sáng (`06:00–11:55`, điện `18¢`, carbon thấp) nạp lạnh ở áp suất sàn `200 Pa` để thả trôi qua đỉnh giá điện `20¢` buổi chiều.
5. **Kết quả Ablation 8640 bước ([v4_full_8640_report.txt](file:///c:/Users/Admin/Desktop/INT3405E2_24/starter-kit/v4_full_8640_report.txt)):** Cấu hình **`V4-Core`** đạt **`0.011174/step`** (`-0.73%` so với `V2`, giảm `-19.8%` phạt Comfort, thắng 7/8 kịch bản, độ trễ đơn luồng `0.64 ms/step`), vượt trội so với `V4-Full` (`0.011190/step`) do bộ ước lượng xác suất chưa khử nhiễu truyền nhiệt giữa các phòng cạnh nhau.

### 3.5. Giai đoạn 5 (`V5`, `V6` & `V7`): Từ Residual PPO đến Đột phá Đồ thị Hình học Tường `V7-GraphExact` (`0.00935` LB)
- **Thử nghiệm `V5` ([my_policy_v5.py](file:///c:/Users/Admin/Desktop/INT3405E2_24/starter-kit/my_policy_v5.py) — Residual Per-AHU PPO + DeepSets):** Xây dựng mạng Actor-Critic chia sẻ trọng số theo từng AHU kết hợp gộp bất biến `DeepSets (mean + max)` huấn luyện bằng PPO trên tập tòa nhà sinh thủ tục. Thực nghiệm chỉ ra rằng với chân trời rất dài ($8640$ bước PDE 3D) và mặt vách phạt Comfort bất đối xứng, gradient chính sách PPO theo từng bước 5 phút chịu phương sai Critic quá lớn so với tín hiệu tiết kiệm năng lượng cỡ $0.1\%$.
- **Ablation `V6` ([my_policy_v6.py](file:///c:/Users/Admin/Desktop/INT3405E2_24/starter-kit/my_policy_v6.py), [v6_ablation_report.txt](file:///c:/Users/Admin/Desktop/INT3405E2_24/starter-kit/v6_ablation_report.txt)):** Xác nhận cơ chế **Per-AHU JIT** (tách giờ bật sưởi sáng sớm theo từng AHU thay vì bật đồng loạt cả tòa) cắt giảm `-0.39%..-0.47%` điểm phạt trên các tòa nhiều AHU trời lạnh.
- **Bước ngoặt `V7` ([my_policy_v7.py](file:///c:/Users/Admin/Desktop/INT3405E2_24/starter-kit/my_policy_v7.py) — `V7-GraphExact`, Kaggle LB: **`0.00935`**):**
  - Giải quyết tận gốc bài toán vì sao nhận diện người `70 W/phòng` bị nhiễu ở `V4-Full`: trong simulator 3D, vách ngăn thạch cao giữa hai phòng kề nhau có độ dẫn nhiệt khá lớn ($U_{\text{int}} \approx 2.5\text{ W/m}^2\text{K} \Rightarrow 7.5\text{ W/m}\cdot\text{K}$ với trần cao $3\text{ m}$). Khi phòng bên cạnh ấm lên hoặc nguội đi $1\text{ K}$ qua bức tường dài $10\text{ m}$, dòng nhiệt $75\text{ W}$ tràn sang trông giống hệt 1 con người $70\text{ W}$!
  - Từ ma trận bản đồ vùng hợp lệ `meta["zone_map"]`, `V7` trích xuất chính xác **đồ thị chiều dài vách ngăn nội thất $L_{\text{int}}[z, j]$** và **mặt tiền ngoại thất $L_{\text{ext}}[z]$**, khử hoàn toàn dòng nhiệt dẫn qua vách ngăn khỏi phần dư đổi mới (`graph-deconvolved innovation`):
    $$\tilde{\nu}_z(t) = \nu_z(t) - \sum_{j \neq z} G_{\text{int}, zj}\,\Delta(T_j - T_z) - G_{\text{ext}, z}\,\Delta(T_{\text{out}} - T_z)$$
  - Độ chính xác nhận diện 1 người Top-1 vọt lên **`89.4% – 90.3%`** (`SNR = 5.9 .. 12.6`), cho phép vận hành bộ lọc **Bayes đa trạng thái $P(O_z(t) = k)$** bảo toàn tổng chính xác $\sum_z \mathbb{E}[O_z(t)] = N(t)$.
  - **Kết quả trên Kaggle Leaderboard:** Đưa điểm số thực tế trên 30 tòa ẩn nhảy vọt từ `0.00946` xuống **`0.00935`** (`-1.16%`, một bước nhảy cực lớn!).

### 3.6. Giai đoạn 6 (`V8`): Hiệu chỉnh Hậu kiểm 20D `tanh` bằng Full-Covariance Mirrored CMA-ES (`0.00931` LB)
Trên nền vật lý – hình học rất sạch của `V7-GraphExact`, 20 hằng số điều phối bên trong lõi vật lý vẫn là các giá trị đặt tay (hand-tuned). Nhóm thiết kế kiến trúc **`V8`** ([my_policy_v8.py](file:///c:/Users/Admin/Desktop/INT3405E2_24/starter-kit/my_policy_v8.py) + [train_v8_cmaes.py](file:///c:/Users/Admin/Desktop/INT3405E2_24/starter-kit/train_v8_cmaes.py)):
1. **Không gian tham số mượt bất đối xứng 20 chiều (`20D Smooth Asymmetric tanh`):**
   - Ánh xạ không kẹp cứng $p_i(z_i) = p_{i,0} + \Delta_i^{\pm} \tanh(z_i)$ đảm bảo tại $z = \mathbf{0} \in \mathbb{R}^{20}$, `V8` trùng khớp **`0.0000%` từng bit** với `V7-GraphExact` (`Zero-Regression`).
   - Tách riêng biên sưởi `BASE_MARGIN_HEAT` và biên làm mát `BASE_MARGIN_COOL`, bổ sung nhóm tham số `JIT_LEAD_SCALE` & `PRECOND_STEPS_OFFSET`.
2. **Thuật toán Hansen Full-Covariance Mirrored CMA-ES ($\lambda = 12$ = 6 cặp đối xứng, $\mu = 6$):**
   - Học toàn bộ ma trận hiệp phương sai $C \in \mathbb{R}^{20 \times 20}$ để nắm bắt tương tác chéo giữa biên nhiệt độ, thời gian bật sưởi sớm và áp suất bơm.
   - Chạy lát cắt ngẫu nhiên đa giai đoạn `1440–1728` bước (5–6 ngày xoay vòng Đầu / Giữa / Cuối tháng) trên 4 kịch bản tách rời hoàn toàn tập Val, dùng hàm phạt một phía chống suy thoái kịch bản:
     $$J(z) = 0.5\,\overline{\text{rel}}(z) + 0.5\,\text{rel}_{\text{raw}}(z) + 2.5 \sum_{i} \max\!\big(0,\, \text{rel}_i(z) - 0.0020\big) + \alpha_{\text{box}} \|\max(0, |z| - R)\|_2^2$$
   - Cứ mỗi 5 thế hệ, chấm trực tiếp **tâm phân phối `m`** (không chấm mẫu nhiễu may mắn) trên 8 kịch bản `VAL_8_SCENARIOS`.
3. **Kết quả đột phá trên Kaggle Leaderboard:**
   - Chạy song song 2 luồng (60 thế hệ trên máy Local Windows 12 workers và 10.6h trên Kaggle Cloud Linux 4 workers).
   - Khi nộp kiểm chứng thực tế trên 30 tòa ẩn của Kaggle:
     - Bản **`V8-Ensemble`** ([kaggle_submission_v8_ensemble.ipynb](file:///c:/Users/Admin/Desktop/INT3405E2_24/starter-kit/kaggle_submission_v8_ensemble.ipynb), trung bình cộng $0.5\,z_{\text{local}} + 0.5\,z_{\text{cloud}}$): Đạt **`0.00934`** (do bài toán phi lồi nên điểm trung bình giữa hai thung lũng rơi lên gờ yên ngựa).
     - Bản **`V8-Local`** ([kaggle_submission_v8.ipynb](file:///c:/Users/Admin/Desktop/INT3405E2_24/starter-kit/kaggle_submission_v8.ipynb)) & **`V8.5` trên `V8-Cloud`** ([kaggle_submission_v8_5.ipynb](file:///c:/Users/Admin/Desktop/INT3405E2_24/starter-kit/kaggle_submission_v8_5.ipynb)): Cùng phá sâu kỷ lục xuống **`0.00931`** (giảm tiếp **`-0.00004`** từ đỉnh `V7 = 0.00935`)!

### 3.7. Giải mã Khoa học Cặp Đối chứng `V8-Local (0.00931)` vs `V8-Cloud (0.00934)`
Việc hai tiến trình chạy cùng mã nguồn và cùng `SEED = 2026` trên Windows (Local) và Linux (Kaggle Cloud) cho ra hai điểm số thực tế `0.00931` vs `0.00934` đã cung cấp dữ liệu thực nghiệm quý giá nhất về tập test ẩn 30 ngày của Kaggle:
- **Nguyên nhân rẽ nhánh toán học:** Phép phân rã trị riêng `np.linalg.eigh(C)` trong CMA-ES xác định vector riêng sai khác dấu $\pm 1$; sai số dấu phẩy động $10^{-16}$ giữa thư viện LAPACK trên Windows (Python 3.12) và Linux Xeon (Python 3.13) làm đảo dấu một số trục vector riêng từ thế hệ thứ 2, dẫn 2 quần thể vào 2 thung lũng tham số khác nhau.
- **Nguyên nhân vật lý làm `V8-Local (0.00931)` thắng đậm `V8-Cloud (0.00934)` trên chu kỳ đủ 30 ngày:**

| Tham số vật lý | Gốc `V7` (`0.00935`) | `V8-Cloud` (`0.00934`) | `V8-Local` (**`0.00931`**) | Cơ chế vật lý trên 30 tòa ẩn × 30 ngày (8640 bước) |
| :--- | :---: | :---: | :---: | :--- |
| **`OCC_MAX_SPREAD`** *(Cổng chống báo giả rời phòng)* | `0.3000` | `0.3489` *(Nới lỏng)* | **`0.2788`** *(Siết chặt)* | `Cloud` nới lỏng cổng nhiễu nên qua lọt Val 10 ngày, nhưng trên 30 tòa ẩn chạy đủ 30 ngày bị lọt báo giả phòng trống cuối chiều $\rightarrow$ ăn phạt Comfort nặng. `Local` siết xuống `0.2788` triệt tiêu hoàn toàn báo giả! |
| **`UA_NIGHT_RATE`** *(Tốc độ học vỏ rò nhiệt đêm)* | `0.0140` | `0.0103` | **`0.00851`** | Tốc độ học đầm `0.00851` giữ ước lượng $ua_z$ cực kỳ ổn định ở tuần thứ 3–4 (ngày 15–30), không bị trôi tham số. |
| **`DESIGN_PUMP_BAR`** *(Áp suất bơm tham chiếu)* | `4.50 bar` | `4.426 bar` | **`3.720 bar`** | Cắt giảm ~30% điện năng bơm nước nóng xuyên suốt 30 ngày. |
| **`BASE_MARGIN_HEAT / COOL`** *(Đệm biên tiện nghi)* | `0.015 / 0.015 K` | `0.025 / 0.040 K` | **`0.015 / 0.029 K`** | Giữ biên sưởi sắc bén `0.015 K` (kèm `OCC_W_COLD = 0.988`) giúp không đốt thừa gas suốt mùa đông như biên dày `0.025 K` của `Cloud`. |
| **`PRECOOL_BONUS_SCALE`** *(Thu hoạch gió mát sáng)* | `1.000` | `1.064` | **`1.508`** | Tận dụng mạnh làm mát tự nhiên buổi sáng trước khung điện đỉnh `20¢` trong các đợt nắng nóng nửa cuối tháng. |

### 3.8. Giai đoạn 7 (`V8.5` & `V9`): Phối hợp Bơm Chung 2 Vòng & Thích nghi Ngữ cảnh Đa Khí hậu 18D
1. **`V8.5` ([my_policy_v8_5.py](file:///c:/Users/Admin/Desktop/INT3405E2_24/starter-kit/my_policy_v8_5.py) & Bản đóng gói `V8.5-Local` [kaggle_submission_v8_5_local.ipynb](file:///c:/Users/Admin/Desktop/INT3405E2_24/starter-kit/kaggle_submission_v8_5_local.ipynb)):**
   - Kiểm chứng tách lớp nghiêm ngặt 5 mô-đun ứng viên trên đủ 8640 bước ([v8_5_ablation_2880.txt](file:///c:/Users/Admin/Desktop/INT3405E2_24/starter-kit/v8_5_ablation_2880.txt), [v8_5_full8640_8640.txt](file:///c:/Users/Admin/Desktop/INT3405E2_24/starter-kit/v8_5_full8640_8640.txt)): loại bỏ các mô-đun có rủi ro suy thoái (`M2_1PREL` gây `+1.17%`, `M5_GLIDE` gây `+18.1%` trên vỏ mỏng `atlanta_8` do vòng hồi tiếp cắt trần công suất cuộn sưởi `delivered`), chỉ khóa chặt **2 cơ chế thắng tuyệt đối**:
     - **Điều phối Bơm nước nóng chung 2 vòng liên AHU (`enable_two_pass_shared_pump=True`):** Vòng 1 gom nhu cầu áp suất thật của toàn bộ $K$ AHU; Vòng 2 định giá chính xác công suất điện bơm biên $\Delta P_{\text{pump, inc}}$ của cả tòa nhà trước khi cho phép 1 AHU đơn lẻ đẩy vọt áp suất bơm chung.
     - **Per-AHU JIT chọn lọc cho tòa nhà khổng lồ (`enable_selective_pahu_jit=True`, `pahu_min_ahus=8`):** Trên các tòa quy mô lớn $\ge 8$ AHU (như `denver_8` 85 phòng, 9 AHU), cho phép các cánh AHU ấm ở lõi tòa nhà ngủ tiếp thay vì bật sớm theo phòng góc lạnh nhất, kéo điểm phạt riêng của `denver_8` giảm thêm **`-1.64%`** (xuống kỷ lục **`0.003482/step`**) và lập kỷ lục mới toàn bộ 8 kịch bản 8640 bước (**`0.011146/step`**).
   - Đã kết hợp trực tiếp lõi `V8.5` này với bộ trọng số vô địch **`V8-Local (0.00931)`** thành [kaggle_submission_v8_5_local.ipynb](file:///c:/Users/Admin/Desktop/INT3405E2_24/starter-kit/kaggle_submission_v8_5_local.ipynb).

2. **`V9` ([my_policy_v9.py](file:///c:/Users/Admin/Desktop/INT3405E2_24/starter-kit/my_policy_v9.py) & [train_v9_cmaes.py](file:///c:/Users/Admin/Desktop/INT3405E2_24/starter-kit/train_v9_cmaes.py) — Kiến trúc Thích nghi Ngữ cảnh 18D Khóa Chống Trôi):**
   - Gỡ bỏ giới hạn cuối cùng của `V8`: thay vì dùng một bộ tham số tĩnh cho mọi tòa nhà và mọi khung giờ, `V9` neo trực tiếp trên **`V8.5-Local (0.00931)`**, khóa cứng toàn bộ các tốc độ học dễ trôi 30 ngày (`UA_NIGHT_RATE = 0.00851`, `OCC_MAX_SPREAD = 0.2788`), và học ánh xạ ngữ cảnh mượt 18 chiều cập nhật mỗi giờ (`12 bước`):
     $$z_{\text{eff}}(t) = z_{\text{anchor, V8.5-Local}} + 0.85 \tanh\!\left(\frac{W_{\text{ctx}}\, c(t) + b_{\text{ctx}}}{0.85}\right)$$
     với 6 đặc trưng ngữ cảnh không thứ nguyên: độ khắc nghiệt lạnh `C_COLD`, biên độ nhiệt sa mạc `C_HOT_DIURNAL`, chế độ nhiệt đới đêm nóng 24/7 `C_TROPICAL` (tự động hãm `PRECOOL_BONUS` riêng cho `singapore` mà vẫn giữ `1.51` cho khí hậu có gió mát sáng!), độ rò vỏ `C_LEAKY`, quy mô tòa nhà `C_SCALE`, và pha giá điện đỉnh `C_TOU_PEAK`.
   - Cải tiến hạ tầng huấn luyện **Zero-Reload `_StickyWorkerPool`** ghim cố định từng tòa nhà PDE 3D vào từng worker trong RAM xuyên suốt các thế hệ, kết hợp cổng Val OOD vật lý thuần (`box_alpha = 0.0`), giúp rút ngắn thời gian mỗi thế hệ trên 5 vùng khí hậu từ `23 phút` xuống chỉ còn **`~8.5 phút/thế hệ`** (nhanh gấp gần 3 lần, độ trễ suy luận `0.96 ms/bước`).

---

## 4. Bảng Tổng hợp Điểm số Toàn Dự án (Local 8640 Bước & Kaggle Leaderboard)

### 4.1. Tiến trình Phá Kỷ lục trên Tập Test Ẩn Kaggle Leaderboard (30 Tòa nhà × 8640 Bước)

| Phiên bản | Kiến trúc Cốt lõi | Điểm Kaggle LB (`|R|/step`, nhỏ hơn là tốt hơn) | Mức giảm so với `PID_Water` | Ghi chú Kiểm chứng |
| :--- | :--- | :---: | :---: | :--- |
| **BTC Baselines** | `Bang-Bang` / `Fixed` / `PID` / `PID+Water` | `~0.024 – 0.180+` | Mốc tham chiếu | Các bộ điều khiển chuẩn đi kèm starter-kit |
| **`V1`** | `OptimizedHeatBalance` + MLP `12-16-4` CMA-ES | **`0.00948`** | `~ -80% .. -90%` | Giải quyết lỗi Numba Python 3.13 & reset đa tòa |
| **`V2`** | `BreakthroughPhysicsPolicy` (Exact TOU/Carbon + JIT + Boiler) | **`0.00946`** | Tiếp tục giảm `-0.21%` | Cắt bỏ khóa `350 K` & dốc tiền điều hòa 3 giờ |
| **`V7`** | `V7-GraphExact` (`zone_map` Wall-Flux Deconv + Bayes Occ) | **`0.00935`** | **Bước nhảy `-1.16%` vs `V2`** | Khử nhiễu vách ngăn 75W, SNR nhận diện người `5.9–12.6` |
| **`V8-Ensemble`** | `V7` + Trung bình tuyến tính $0.5\,z_{\text{local}} + 0.5\,z_{\text{cloud}}$ | **`0.00934`** | `-1.27%` vs `V2` | Minh chứng tính phi lồi: trộn tham số 2 thung lũng rơi lên gờ yên ngựa |
| **`V8` & `V8.5`** | `V8` đơn cực tiểu (`0.00931`) & `V8.5` (`V8-Cloud` + 2-Pass Pump & JIT) | **`0.00931`** | **`-1.59%` vs `V2` (`-1.79%` vs `V1`)** | **Kỷ lục LB hiện tại:** cực tiểu đơn lẻ của CMA-ES vượt trội bản trộn |
| **`V8.5-Local`** | `V8-Local (0.00931)` + 2-Pass Shared Pump + Large-Bldg JIT | *Đã đóng gói sẵn sàng nộp* | Cắt thêm `-1.64%` trên tòa lớn 85z | [kaggle_submission_v8_5_local.ipynb](file:///c:/Users/Admin/Desktop/INT3405E2_24/starter-kit/kaggle_submission_v8_5_local.ipynb) |
| **`V9`** | `V8.5-Local` + 18D Multi-Climate & TOU Contextual CMA-ES | *Đang huấn luyện hội tụ* | Tối ưu riêng từng đới khí hậu & TOU | [my_policy_v9.py](file:///c:/Users/Admin/Desktop/INT3405E2_24/starter-kit/my_policy_v9.py), [train_v9_cmaes.py](file:///c:/Users/Admin/Desktop/INT3405E2_24/starter-kit/train_v9_cmaes.py) |

### 4.2. Bảng Đối chiếu Chi tiết trên Chuẩn 8 Kịch bản Mở rộng (`VAL_8_SCENARIOS`, Đủ 8640 Bước = 30 Ngày)
*(Đơn vị: `|reward|/step` — càng nhỏ càng tốt; tất cả các phiên bản đều đạt `guarded_steps = 0` tuyệt đối)*

| Kịch bản (`Tòa nhà / Thời tiết`) | Số phòng | Đặc tính Khắc nghiệt | `PID_Water` (BTC) | `V2` | `V2.5` | `V4-Core` | `V7-GraphExact` | `V8-Cloud` | `V8.5-Core` |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `building_train_1/atlanta_2` | 39 | Ôn hòa giao mùa, 3 tầng | `0.024098` | `0.002573` | `0.002600` | `0.002589` | `0.002577` | `0.002570` | **`0.002570`** |
| `building_train_2/denver_8` | **85** | **9 AHU**, biên độ ngày đêm lớn | `0.039778` | `0.003523` | `0.003516` | `0.003512` | `0.003574` | `0.003540` | **`0.003482`** |
| `building_train_8/fairbanks_8` | 30 | Cận Bắc Cực rất lạnh | `0.077232` | `0.020363` | `0.020361` | `0.020182` | `0.020191` | **`0.020179`** | `0.020186` |
| `building_train_4/phoenix_8` | 54 | Sa mạc khô, 3 tầng, 6 AHU | `~0.045+` | `0.001125` | `0.001123` | `0.001119` | **`0.001109`** | `0.001126` | `0.001126` |
| `building_train_8/phoenix_4` | 30 | Sa mạc nắng đỉnh mùa hè | `0.158008` | `0.009312` | `0.009158` | `0.009158` | `0.009127` | **`0.009035`** | `0.009040` |
| `building_train_1/fairbanks_1` | 39 | **Cực hàn `-42°C`**, tải bão hòa | `0.211679` | `0.042007` | `0.041840` | **`0.041777`** | `0.041811` | `0.041793` | `0.041809` |
| `building_train_5/singapore_4` | **79** | **Nhiệt đới ẩm 24/7**, đêm nóng | `~0.031+` | `0.005355` | `0.005276` | `0.005276` | `0.005276` | **`0.005253`** | **`0.005253`** |
| `building_train_7/atlanta_8` | 50 | **Vỏ mỏng rò nhiệt cao `U=2.08`** | `0.048259` | `0.005790` | `0.005783` | `0.005775` | `0.005743` | **`0.005730`** | `0.005731` |
| **TRUNG BÌNH 8 KỊCH BẢN** | — | **Đủ 5 đới khí hậu & quy mô** | — | `0.011256` | `0.011207` | `0.011174` | `0.011176` | `0.011153` | **`0.011150`** *( / `0.011146` trước khóa `-8°C`)* |

---

## 5. Các Bài học Kỹ thuật Cốt lõi & Xử lý Sự cố Hạ tầng Kaggle

> [!IMPORTANT]
> **5 Nguyên tắc Thiết kế Quyết định Thành công của Dự án:**
> 1. **Zero-Regression Invariant (Bất biến Không Suy thoái):** Mọi kiến trúc học máy hay mở rộng mô-đun (`V1`, `V4`, `V5`, `V7`, `V8`, `V8.5`, `V9`) đều được thiết kế sao cho tại vector trọng số $\mathbf{0}$, hành vi của hệ thống trùng khớp **từng bit (`0.0000%`)** với phiên bản tốt nhất liền trước. Không bao giờ đánh cược điểm nền đã kiểm chứng.
> 2. **Bất đối xứng Cực đoan của Vách phạt Comfort (`Zero-False-Negative Rule`):** Mọi ý tưởng tiết kiệm điện bằng cách thả trôi phòng nghi trống (`V4-Full`, `V8.5 M2_1PREL`, hay ngưỡng lỏng `OCC_MAX_SPREAD = 0.349` của `V8-Cloud`) nếu để lọt dù chỉ $1\text{–}2\%$ báo giả vào cuối giờ chiều đều bị vách phạt chuẩn hóa $\frac{O_z}{N(t)}$ đánh bại trên chu kỳ 30 ngày. Chỉ khi khử sạch nhiễu dẫn nhiệt qua tường bằng hình học `zone_map` (`V7-GraphExact`) kết hợp cổng nhiễu chặt (`0.2788` của `V8-Local`) mới thu được lợi ích ròng bền vững trên 30 tòa ẩn.
> 3. **CMA-ES Ma trận Hiệp phương sai Đầy đủ vượt xa PPO từng bước 5 phút trên Simulator PDE chậm:** Khi lõi vật lý đã giải chính xác bài toán điều khiển nhanh 5 phút, việc dùng Full-Covariance Mirrored CMA-ES tối ưu trực tiếp hàm mục tiêu 30 ngày trên không gian tham số vật lý/ngữ cảnh ít chiều (`18D–20D`) hội tụ sạch chỉ sau `10–25` thế hệ mà không chịu nhiễu phương sai Critic như PPO (`V5`).
> 4. **Khác biệt Chân trời 10 Ngày vs 30 Ngày & Cổng Val Vật lý Thuần:** Các tốc độ học bộ lọc trực tuyến (`UA_NIGHT_RATE`, `MASS_RATE`) nếu học trên lát cắt ngắn rất dễ bị đẩy lên quá cao gây trôi tham số ở ngày 15–30 (`V9` đã khóa cứng các bộ lọc này theo nghiệm 30 ngày `0.00931`). Đồng thời, cổng chọn mô hình trên tập Validation phải dùng điểm vật lý thuần (`box_alpha = 0.0`) để điều chuẩn hộp mềm lúc train không chặn nhầm các nghiệm OOD xuất sắc (như từng xảy ra ở Gen 50 của `V8`).
> 5. **Tương thích Hạ tầng Chấm Ẩn Python 3.13 trên Kaggle & Tối ưu Đa tiến trình Windows:**
>    - Khắc phục lỗi Numba không ghi được cache vào `/kaggle/input` read-only và lỗi lazy-import `numba.core.entrypoints` trên Python 3.13 bằng cách ép `NUMBA_CACHE_DIR = "/tmp/numba_cache"` và nạp tường minh `numba.core.entrypoints` trước khi gọi `SmartBuildingsInferenceServer`.
>    - Trên Windows 12–16 luồng, việc giữ `OMP/MKL/OPENBLAS/NUMBA_NUM_THREADS = 1` và ghim cố định từng tòa nhà PDE 3D vào từng worker (`_StickyWorkerPool` trong `V9`) triệt tiêu hoàn toàn hiện tượng biên dịch lại JIT và nạp/xóa ma trận 272.000 ô lưới, tăng tốc độ huấn luyện gần **3 lần** trong khi giữ RAM ổn định dưới `5 GB`.

---

## 6. Danh mục Mã nguồn & Sản phẩm Đóng gói

| Nhóm chức năng | Các tệp tin chính trong `starter-kit/` | Mô tả |
| :--- | :--- | :--- |
| **Chuỗi Policy Vật lý & Lai (`V0` $\rightarrow$ `V9`)** | [my_policy.py](file:///c:/Users/Admin/Desktop/INT3405E2_24/starter-kit/my_policy.py), [my_policy_v2.py](file:///c:/Users/Admin/Desktop/INT3405E2_24/starter-kit/my_policy_v2.py), [my_policy_v2_5.py](file:///c:/Users/Admin/Desktop/INT3405E2_24/starter-kit/my_policy_v2_5.py), [my_policy_v3.py](file:///c:/Users/Admin/Desktop/INT3405E2_24/starter-kit/my_policy_v3.py), [my_policy_v4.py](file:///c:/Users/Admin/Desktop/INT3405E2_24/starter-kit/my_policy_v4.py), [my_policy_v5.py](file:///c:/Users/Admin/Desktop/INT3405E2_24/starter-kit/my_policy_v5.py), [my_policy_v6.py](file:///c:/Users/Admin/Desktop/INT3405E2_24/starter-kit/my_policy_v6.py), [my_policy_v7.py](file:///c:/Users/Admin/Desktop/INT3405E2_24/starter-kit/my_policy_v7.py), [my_policy_v8.py](file:///c:/Users/Admin/Desktop/INT3405E2_24/starter-kit/my_policy_v8.py), [my_policy_v8_5.py](file:///c:/Users/Admin/Desktop/INT3405E2_24/starter-kit/my_policy_v8_5.py), [my_policy_v9.py](file:///c:/Users/Admin/Desktop/INT3405E2_24/starter-kit/my_policy_v9.py) | Toàn bộ các thế hệ bộ điều khiển được bảo toàn độc lập, kế thừa phân lớp sạch, suy luận thuần NumPy |
| **Huấn luyện CMA-ES & Theo dõi Tiến độ** | [train_supervisor.py](file:///c:/Users/Admin/Desktop/INT3405E2_24/starter-kit/train_supervisor.py), [train_v8_cmaes.py](file:///c:/Users/Admin/Desktop/INT3405E2_24/starter-kit/train_v8_cmaes.py), [check_v8_progress.py](file:///c:/Users/Admin/Desktop/INT3405E2_24/starter-kit/check_v8_progress.py), [train_v9_cmaes.py](file:///c:/Users/Admin/Desktop/INT3405E2_24/starter-kit/train_v9_cmaes.py), [check_v9_progress.py](file:///c:/Users/Admin/Desktop/INT3405E2_24/starter-kit/check_v9_progress.py) | Bộ tối ưu Full-Covariance Mirrored CMA-ES đa tiến trình, hỗ trợ `--gaming-mode`, `Ctrl+C` & `--resume auto`, ghim cố định RAM `_StickyWorkerPool` |
| **Chẩn đoán Vật lý & Ablation Benchmark** | [diagnose_losses.py](file:///c:/Users/Admin/Desktop/INT3405E2_24/starter-kit/diagnose_losses.py), [audit_v2_headroom.py](file:///c:/Users/Admin/Desktop/INT3405E2_24/starter-kit/audit_v2_headroom.py), [audit_v4_headroom.py](file:///c:/Users/Admin/Desktop/INT3405E2_24/starter-kit/audit_v4_headroom.py), [diag_v7_geometry.py](file:///c:/Users/Admin/Desktop/INT3405E2_24/starter-kit/diag_v7_geometry.py), [eval_v4.py](file:///c:/Users/Admin/Desktop/INT3405E2_24/starter-kit/eval_v4.py), [eval_v7.py](file:///c:/Users/Admin/Desktop/INT3405E2_24/starter-kit/eval_v7.py), [eval_v8_5.py](file:///c:/Users/Admin/Desktop/INT3405E2_24/starter-kit/eval_v8_5.py) | Hệ thống kiểm toán thành phần phạt, đo SNR hình học vách ngăn và kiểm chứng tách lớp đủ 8640 bước |
| **Trọng số Đã Huấn luyện & Báo cáo Số liệu** | [best_v8_params.npz](file:///c:/Users/Admin/Desktop/INT3405E2_24/starter-kit/best_v8_params.npz) (`0.00931` LB), [best_v8_params_kaggle.npz](file:///c:/Users/Admin/Desktop/INT3405E2_24/starter-kit/best_v8_params_kaggle.npz) (`0.00934` LB), [loss_diagnosis_report.txt](file:///c:/Users/Admin/Desktop/INT3405E2_24/starter-kit/loss_diagnosis_report.txt), [v4_full_8640_report.txt](file:///c:/Users/Admin/Desktop/INT3405E2_24/starter-kit/v4_full_8640_report.txt), [v7_full8_8640.txt](file:///c:/Users/Admin/Desktop/INT3405E2_24/starter-kit/v7_full8_8640.txt), [v8_5_full8640_8640.txt](file:///c:/Users/Admin/Desktop/INT3405E2_24/starter-kit/v8_5_full8640_8640.txt) | Lưu trữ đầy đủ trọng số `.npz` và bảng log đối chứng 30 ngày |
| **Notebook Nộp Kaggle & Treo Train Cloud** | [kaggle_submission.ipynb](file:///c:/Users/Admin/Desktop/INT3405E2_24/starter-kit/kaggle_submission.ipynb) (`V1`), [kaggle_submission_v2.ipynb](file:///c:/Users/Admin/Desktop/INT3405E2_24/starter-kit/kaggle_submission_v2.ipynb) (`V2`), [kaggle_submission_v4.ipynb](file:///c:/Users/Admin/Desktop/INT3405E2_24/starter-kit/kaggle_submission_v4.ipynb) (`V4`), [kaggle_submission_v7.ipynb](file:///c:/Users/Admin/Desktop/INT3405E2_24/starter-kit/kaggle_submission_v7.ipynb) (`V7: 0.00935`), [kaggle_submission_v8.ipynb](file:///c:/Users/Admin/Desktop/INT3405E2_24/starter-kit/kaggle_submission_v8.ipynb) (`V8-Local: 0.00931`), [kaggle_submission_v8_5_local.ipynb](file:///c:/Users/Admin/Desktop/INT3405E2_24/starter-kit/kaggle_submission_v8_5_local.ipynb) (`V8.5-Local`), [kaggle_submission_v9.ipynb](file:///c:/Users/Admin/Desktop/INT3405E2_24/starter-kit/kaggle_submission_v9.ipynb) (`V9`), [kaggle_train_v9_cmaes.ipynb](file:///c:/Users/Admin/Desktop/INT3405E2_24/starter-kit/kaggle_train_v9_cmaes.ipynb) | Các gói nộp 100% tự chứa (self-contained) đã qua smoke-test `validate_action` & metadata rút gọn |
