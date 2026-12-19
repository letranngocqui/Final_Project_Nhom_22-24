# Khai báo sử dụng AI – Final Project Nhóm 22 & 24

> Mỗi thành viên tự điền phần của mình (trung thực, cụ thể). Giảng viên có thể vấn đáp về bất kỳ đoạn code nào đứng tên.

## 1. Công cụ AI đã dùng
| Công cụ | Mục đích chung |
|---|---|
| Claude | Đọc cấu trúc dự án và tóm tắt vai trò Interpretability & Robustness; chạy lại notebook 09 để đối chiếu số liệu; soạn mục khai báo này. Hỗ trợ soạn `run_model.py`, `README.md`, `requirements.txt`, soạn mẫu `AI_USAGE.md`, checklist dọn repo và bản nháp slide. |
| ChatGPT | Hỗ trợ tổng hợp tài liệu, soạn thảo và định dạng báo cáo Word, chỉnh sửa Project Charter, slide và nội dung khai báo AI. |

## 2. Chi tiết theo thành viên

> Từng thành viên xác nhận nội dung khai báo và chỉ giữ dấu tích nếu đã tự kiểm tra và hiểu phần việc của mình.

| Thành viên | File phụ trách | AI hỗ trợ ở đâu | Phần tự viết/tự kiểm tra | Đã tự chạy lại & hiểu code? |
|---|---|---|---|---|
| Chu Minh Tuấn | `notebooks/07_model_preprocessing.ipynb`, `src/modeling/preprocess.py` | AI hỗ trợ toàn bộ phần viết code thuộc phạm vi phụ trách. | Đọc và tìm hiểu cách code hoạt động, đối chiếu với các tiêu chí trong phiếu chấm điểm và tra cứu tài liệu để kiểm tra code do AI tạo có đáp ứng yêu cầu của bài tập hay không. | ☑ |
| Bùi Đức Mạnh | `notebooks/08_model_training_comparison.ipynb` | AI hỗ trợ toàn bộ phần viết code thuộc phạm vi phụ trách. | Đọc và tìm hiểu cách code hoạt động, đối chiếu với các tiêu chí trong phiếu chấm điểm và tra cứu tài liệu để kiểm tra code do AI tạo có đáp ứng yêu cầu của bài tập hay không. | ☑ |
| Lê Trần Ngọc Quí | `src/crawler.py`, `data/raw/cafeland_raw.csv` (dữ liệu đầu ra), `notebooks/05_eda_visualizations.ipynb` (code biểu đồ), `app.py`, `model_visualization.ipynb`, `reports/figures/` (3 biểu đồ mô hình và 2 ảnh demo), `README.md` (dòng link demo) | AI hỗ trợ toàn bộ phần viết code thuộc phạm vi phụ trách. | Đọc và tìm hiểu cách code hoạt động, đối chiếu với các tiêu chí trong phiếu chấm điểm và tra cứu tài liệu để kiểm tra code do AI tạo có đáp ứng yêu cầu của bài tập hay không. | ☑ |
| Nguyễn Hùng Phúc | 09_model_interpretability.ipynb, reports/model_findings.md | Claude: tóm tắt vai trò và cấu trúc dự án; chạy lại notebook 09 trên scikit-learn 1.7.2 để đối chiếu số liệu với báo cáo; soạn nháp mục khai báo này. | Nội dung phân tích của notebook 09 và báo cáo: hệ số Ridge kèm CI 95% bootstrap; permutation importance (30 lần lặp) đối chiếu MDI; đối chiếu VIF/correlation của Tuấn; lỗi theo phân khúc bằng WAPE kèm CI; thử feature mới (`phuong_xa`, `mat_tien`...) bằng CV và GroupKFold, xác nhận một lần trên test; 5 kết luận nghiệp vụ. Tự kiểm tra: chạy lại notebook từ đầu, đối chiếu với `reports/model_comparison.csv` (Mạnh), `vif_train.csv` và `correlation_train.csv` (Tuấn). | ☑ |
| Lê Nhật Việt | `reports/business_interpretation.md`, `reports/modeling_report_section.md`, báo cáo khoa học | AI hỗ trợ tổng hợp kết quả mô hình, soạn thảo phần diễn giải nghiệp vụ và trình bày báo cáo. | Đọc và tìm hiểu cách code hoạt động, đối chiếu với các tiêu chí trong phiếu chấm điểm và tra cứu tài liệu để kiểm tra code do AI tạo có đáp ứng yêu cầu của bài tập hay không. | ☑ |
| Huỳnh Bá Long | run_model.py, README.md, requirements.txt, AI_USAGE.md, slide tổng hợp | Claude soạn nháp `run_model.py` (tái hiện luồng modeling của notebook 07–08 và `src/modeling/preprocess.py`), `README.md`, `requirements.txt` (bổ sung thư viện còn thiếu, ghim scikit-learn 1.7.2), `.gitignore`, checklist dọn repo và nháp 11 slide từ các file trong `reports/`. | Viết code run_model.py theo dàn ý đã tham khảo từ AI, cung cấp repo và bảng phân công,  rà soát lại kết quả; số liệu trong README và slide lấy từ báo cáo của các thành viên khác (`model_comparison.csv`, `model_findings.md`, `business_interpretation.md`). | ☑ |

## 3. Cách kiểm chứng kết quả do AI tạo ra
- Phúc chạy lại `09_model_interpretability.ipynb` từ đầu trên Python 3.12, scikit-learn 1.7.2: nạp được `models/best_model.joblib`, test MAE RandomForest = 53,82 triệu VNĐ/m², khớp `reports/model_comparison.csv`.
- `importance_table.csv`, `error_by_segment.csv`, `error_by_segment_with_phuong_xa.csv` trùng khớp hoàn toàn với bản đã lưu; hệ số Ridge khớp các số trong `model_findings.md`.
- `feature_candidates_cv.csv` lệch rất nhỏ (tối đa khoảng 0,25 triệu/m², do bản lưu sinh ra trên scikit-learn 1.8.0), quyết định giữ/bỏ từng feature không đổi.
- Cần đồng bộ phiên bản scikit-learn của nhóm (requirements ghim 1.7.2) trước khi nộp.

- `run_model.py` được chạy thử trong môi trường Python mới, cài từ `requirements.txt`; kết quả (RandomForest, test MAE ≈ 53,8 triệu/m², R² ≈ 0,247) khớp với `reports/model_comparison.csv` của Mạnh.
- Ứng dụng `app.py` được chạy thử bằng bộ kiểm thử của Streamlit với `models/best_model.joblib` hiện có: dự đoán không lỗi.
- Số liệu trong README và slide được đối chiếu với các file trong `reports/`.

## 4. Cam kết
Các thành viên đã đọc, hiểu và chịu trách nhiệm về phần code/nội dung đứng tên mình.
