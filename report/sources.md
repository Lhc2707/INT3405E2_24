# Nguồn và trích dẫn đề xuất

## Dữ liệu, simulator và baseline

| Nguồn | Dùng ở đâu | Tình trạng |
|---|---|---|
| Smart Buildings Competition 2026, mô tả cuộc thi và Kaggle | Bài toán, hành động, số bước, reward và phạm vi đánh giá | Nguồn chính thức. [Đặc tả](https://smart-buildings-2026.github.io/competition/competition.html) · [Cuộc thi trên Kaggle](https://www.kaggle.com/competitions/neurips-2026-smart-buildings/overview) |
| Smart Buildings Competition 2026, Starter Kit | `score_leaderboard.py`, `baseline_returns.json`, môi trường và policy đối chứng tích hợp | Code và `NOTICE` của repo nhóm ghi Apache-2.0 cho Starter Kit và nguồn sbsim. [Starter Kit](https://github.com/smart-buildings-2026/starter-kit) · [Google sbsim](https://github.com/google/sbsim) |
| nmindui, *Smart Buildings: Heat-Balance Dispatch + Thermal Occupancy Sensing* | Public baseline trực tiếp của nhóm. Ghi rõ tên `HeatBalanceDispatchPolicy`, phần observer, dispatch và occupancy được kế thừa | Xác nhận qua notebook đính kèm `smartbuildingbynmindui (1).ipynb`. Chờ xác nhận URL/version Kaggle và thông tin license riêng nếu cần trích hoặc phân phối code. |
| Nhóm tác giả `INT3405E2_24`, *Báo cáo kỹ thuật tổng kết dự án* | Dòng phát triển nhánh `cuong` và các điểm được nhóm ghi nhận | Bản nội bộ `BAO_CAO_TONG_KET_SMART_BUILDINGS.md`, §3–4. Dùng log thực nghiệm và receipt để xác nhận các claim chính. |
| ML_SBC, commit tài liệu | Cấu trúc vai trò, sổ bằng chứng, nhật ký và vòng phản biện | Nguồn tham khảo quy trình viết. [Commit mẫu](https://github.com/tuandq2056/ML_SBC/commit/9f6ed499360df40b5a8f7a91bbd9a0807c785e55) |

Baseline đối chứng chính của từng phép thử có thể là V3, V4-Core, V7, V8-Cloud hoặc V6 giảm gain. Ghi đúng đối chứng của từng bảng. Mã `viet` dùng `pycma` trong pilot V3, còn trainer V8 của `cuong` có lớp `FullMirroredCMAES` riêng.

## Bài báo và tài liệu thuật toán

Việc gắn bài với phương pháp dựa trên mã hoặc mục đích trích dẫn dưới đây. Lịch sử đọc bài của nhóm cần nhóm xác nhận.

1. **Hansen, Nikolaus (2016, bản sửa 2023).** *The CMA Evolution Strategy: A Tutorial*. Dẫn ở phần tối ưu hộp đen và cập nhật hiệp phương sai. `train_v8_cmaes.py` nêu Hansen; phần lấy mẫu đối xứng, penalty và lịch validation cụ thể dẫn thêm mã của nhóm. [arXiv:1604.00772](https://arxiv.org/abs/1604.00772)
2. **Goldfeder, Judah và cộng sự (2024, bản sửa 2026).** *The Smart Buildings Control Suite: A Diverse Open Source Benchmark to Evaluate and Scale HVAC Control Policies for Sustainability*. Dùng ở Background để đặt bài toán HVAC và dòng simulator nguồn mở. Giao thức cuộc thi dẫn trang chính thức riêng. [arXiv:2410.03756](https://arxiv.org/abs/2410.03756)
3. **Schulman, John và cộng sự (2017).** *Proximal Policy Optimization Algorithms*. Dẫn ở phần thử nghiệm PPO V5, theo `my_policy_v5.py` và `train_v5_ppo.py`. [arXiv:1707.06347](https://arxiv.org/abs/1707.06347)
4. **Zaheer, Manzil và cộng sự (2017).** *Deep Sets*. Dẫn cho cách tổng hợp trên tập AHU/vùng bằng pooling trong thử nghiệm V5. Cấu trúc mean/max của nhóm mô tả theo code cụ thể. [arXiv:1703.06114](https://arxiv.org/abs/1703.06114)

Khi viết phương trình RC, dispatch hoặc graph observer, dẫn notebook baseline và chính các phương thức kế thừa/sửa đổi. Khi thêm bài liên quan, ghi chính xác phương pháp nào trong báo cáo sử dụng hoặc so sánh với bài đó.


## S01 · Release sources and scope

Verified metadata on the linked arXiv records for Goldfeder et al. (2410.03756), Hansen (1604.00772) and Schulman et al. (1707.06347). Use first posting years and name the consulted revisions where helpful. The [official competition evaluation](https://www.kaggle.com/competitions/neurips-2026-smart-buildings/overview/evaluation) and the local scorer define the metric. The [Starter Kit](https://github.com/smart-buildings-2026/starter-kit) NOTICE and LICENSE identify Apache-2.0 and credit [Google sbsim](https://github.com/google/sbsim). Cite the supplied nmindui notebook by title, class and hash until a versioned URL is available. No baseline code is reproduced. Project implementation locators are [viet](https://github.com/Lhc2707/INT3405E2_24/tree/e8e0aad1082061cc7cffcf961f80ec61d927c2ef) and [cuong](https://github.com/Lhc2707/INT3405E2_24/tree/fe2f8c35f3acf8eb90dc1ba9bd1158ef43fb586b). Ignored local results are indexed separately.

[Official 2026 archive](https://media.neurips.cc/Conferences/NeurIPS2026/Formatting_Instructions_For_NeurIPS_2026.zip) from the [conference call](https://neurips.cc/Conferences/2026/CallForPapers) supplies the shell and unmodified style for the [Overleaf format](https://www.overleaf.com/latex/templates/formatting-instructions-for-neurips-2026/bjdwqfdkyftc). The Google Docs report reference returned HTTP 403 on 14 December 2026. The official course rubric remains outstanding. Course copy in preprint mode with project label. No conference submission, acceptance claim, conference checklist or assumed author list.



## S02 · Literature and provenance revision

References in the paper contain only research publications. Numbers follow the revised manuscript. Verified titles, author lists and scope on the linked primary records.

1. [Goldfeder et al., 2024](https://arxiv.org/abs/2410.03756), background on the simulation benchmark. The competition scorer still defines the project metric.
2. [Drgona et al., 2020](https://arxiv.org/abs/2011.05987), structured recurrent modeling of thermal dynamics, added as context. The project uses feedforward residuals.
3. [Goel, Bruce and Bernstein, 2020](https://arxiv.org/abs/2003.03523), classical uniform forgetting in the tutorial, added as context. The project does not implement variable-direction forgetting.
4. [Schulman et al., 2017](https://arxiv.org/abs/1707.06347), PPO. Commit 3703b3d8 and train_v5_ppo.py establish use of the algorithm.
5. [Zaheer et al., 2017](https://arxiv.org/abs/1703.06114), permutation invariance. my_policy_v5.py explicitly identifies a DeepSets head. Mean/max pooling and residual dimensions come from the code.
6. [Hansen, 2016](https://arxiv.org/abs/1604.00772), covariance adaptation. Commit 25b399d4 and train_v8_cmaes.py identify the method and the implementation explicitly names Hansen.

Checked notebook code, trainer and policy files, internal summary and commit messages, including a2b52fcd and 0e6c0ded. Algorithm names establish implementation lineage, not personal reading history. No evidence warrants attributing the project's HVAC heuristics to an outside paper. Appendix D maps all non-paper sources. The downloaded ML_SBC final_report.md informed the organization of diagnostics, research questions, negative outcomes and appendices only.
