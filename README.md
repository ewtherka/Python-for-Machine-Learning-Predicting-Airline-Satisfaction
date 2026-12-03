# CS116 - Kaggle Playground Series S6E10: Airline Passenger Satisfaction

Mã nguồn notebook của đồ án môn CS116 (Lập trình Python cho Máy học). Bài toán: [playground-series-s6e10](https://www.kaggle.com/competitions/playground-series-s6e10), độ đo ROC-AUC.

**Kết quả: hạng 16 / 3.735 đội, Private LB 0,96244.**

| Bài nộp cuối | Notebook | Public LB | Private LB |
|---|---|---|---|
| #1 - Pool Union Stack (312 mô hình) | `notebooks/05_final_submissions/s6e10-ca-pool-union.ipynb` | 0,96185 | 0,96244 |
| #2 - Public Pool + GAR-Residual LightGBM | `notebooks/05_final_submissions/s6e10-ca-pool-garlgb.ipynb` | 0,96183 | 0,96241 |

## Cấu trúc và thứ tự chạy

| Thư mục / notebook | Nền tảng | Vai trò (đầu ra chính) |
|---|---|---|
| `00_eda/S6E10_Deep_EDA_Report` | Local | EDA cho báo cáo, không tạo bài nộp |
| `01_features/feature-store` | Kaggle | Đặc trưng không dùng nhãn thi, `folds.csv` |
| `02_llr_surrogate/s6e10-great-fingerprint-colab` | Colab | Chọn checkpoint sinh dữ liệu giống S6E10 nhất, không dùng nhãn (`great_e100`) |
| `02_llr_surrogate/s6e10-great-llr-colab` | Colab | Chấm log-likelihood ratio (LLR) bằng `distilgpt2` đã fine-tune (công thức A) |
| `02_llr_surrogate/s6e10-great-recipe-b-colab` | Colab | Fine-tune công thức B (batch 8, seed 1), chấm LLR B và trung bình A + B |
| `03_models/gar/s6e10-gar-with-without-llr-2llr` | Kaggle | GAR ridge: `gar_base`, `gar_orig`, `gar_llr`, `gar_orig_llr`, `gar_llr2`, `gar_orig_llr2` (chọn qua `CFG.VARIANTS`) |
| `03_models/gar/s6e10-ca-gar-resid-lgb` | Kaggle | `garlgb_orig_llr_t1` (LightGBM học phần dư của GAR-LLR) |
| `03_models/gbdt/s6e10-lightgbm-with-surrogate-llr-members` | Kaggle | `llrgb_*` |
| `03_models/gbdt/s6e10-linear-leaf-lightgbm-with-without-llr` | Kaggle | `linlgb_lin`, `linlgb_nollr` |
| `03_models/gbdt/s6e10-xgboost-ladder` | Kaggle | `xgbf_*` (mỗi mô hình một nhóm đặc trưng) |
| `03_models/gbdt/s6e10-lightgbm-family` | Kaggle | `lgbf_*` |
| `03_models/gbdt/s6e10-catboost-ladder` | Kaggle | `cb_*` |
| `03_models/tabpfn/s6e10-tabpfn-llr-colab` | Colab | `pfn_catfd10_llr` (TabPFN-3.5 với 1 cột LLR) |
| `03_models/tabpfn/s6e10-tabpfn-2llr-colab` | Colab | `pfn_catfd10_2llr` |
| `03_models/tabpfn/s6e10-tabpfn-mix-colab` | Colab | Thử nghiệm sàng lọc trên fold 0, không đạt ngưỡng nên dừng, không vào bài nộp |
| `03_models/gpt_row_classifier/s6e10-ca-gpt-row-classifier` | Kaggle | `gpt_row_cls` |
| `04_stacking/s6e10-stack-a-b` | Kaggle | Gom các mô hình tự train thành ma trận thành viên |
| `04_stacking/s6e10-l2-family-wise-actually-helps` | Kaggle | Pool 251 mô hình công khai, bỏ stack và blend |
| `05_final_submissions/s6e10-ca-pool-union` | Kaggle | Bài nộp #1 |
| `05_final_submissions/s6e10-ca-pool-garlgb` | Kaggle | Bài nộp #2 |

Tên trong bảng là tên file, bỏ đuôi `.ipynb`.

## Phần còn thiếu

Notebook fine-tune `distilgpt2` công thức A (batch 32, seed 0, tạo các checkpoint `great_e8` đến `great_e100` trên dữ liệu khảo sát gốc) chưa có trong repo. Cả hai bài nộp cuối đều phụ thuộc gián tiếp vào đầu ra của bước này. Theo ghi chú trong `s6e10-great-recipe-b-colab`, mục 2 của notebook đó dùng lại nguyên script huấn luyện của công thức A, chỉ khác cấu hình.

## Lưu ý khi chạy lại

- Các notebook đọc dữ liệu từ `/kaggle/input` (Kaggle) hoặc Google Drive (Colab). Dữ liệu cuộc thi, file OOF/test và checkpoint không nằm trong repo.
- Một số dataset trung gian trên Kaggle đang để riêng tư, vì vậy chỉ riêng repo này chưa đủ để chạy lại từ đầu đến cuối.
- Notebook EDA và các notebook Colab có kèm output; các notebook còn lại chỉ có source.

## Nguồn công khai được sử dụng

Hai bài nộp cuối stack nhiều dự đoán OOF/test do cộng đồng Kaggle chia sẻ. Các notebook và dataset đó thuộc về tác giả của chúng; repo chỉ dẫn link, không sao chép.

### Dataset

- [abdullahsafwan333/oof-dataset](https://www.kaggle.com/datasets/abdullahsafwan333/oof-dataset)
- [amanatar/s6e10-forge-own-pairs](https://www.kaggle.com/datasets/amanatar/s6e10-forge-own-pairs)
- [cdeotte/s6e10-124-public-oof-and-test-predictions](https://www.kaggle.com/datasets/cdeotte/s6e10-124-public-oof-and-test-predictions)
- [cdeotte/s6e10-tfm-oof-and-test-predictions](https://www.kaggle.com/datasets/cdeotte/s6e10-tfm-oof-and-test-predictions)
- [dariushafshar/s6e10-golem-oof-library](https://www.kaggle.com/datasets/dariushafshar/s6e10-golem-oof-library)
- [dmitriykolmikov/s6e10-catboost-all-categorical-oof-and-test](https://www.kaggle.com/datasets/dmitriykolmikov/s6e10-catboost-all-categorical-oof-and-test)
- [goodpjw2008/s6e10-goodpjw2008-extra-members-oof](https://www.kaggle.com/datasets/goodpjw2008/s6e10-goodpjw2008-extra-members-oof)
- [goodpjw2008/s6e10-tabpfn-member](https://www.kaggle.com/datasets/goodpjw2008/s6e10-tabpfn-member)
- [kagankoral/s6e10-ablation-members-oof](https://www.kaggle.com/datasets/kagankoral/s6e10-ablation-members-oof)
- [koumeimaki/s6e10-route-tfm-nn-oof](https://www.kaggle.com/datasets/koumeimaki/s6e10-route-tfm-nn-oof)
- [sachith7/s6e10-stack-oof-predictions](https://www.kaggle.com/datasets/sachith7/s6e10-stack-oof-predictions)
- [sadamtorres/ps-s6e10-airline-satisfaction-artifacts](https://www.kaggle.com/datasets/sadamtorres/ps-s6e10-airline-satisfaction-artifacts)
- [teejmahal20/airline-passenger-satisfaction](https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction)

### Notebook

- [amanatar/s6e10-the-original-prior-stack-v5](https://www.kaggle.com/code/amanatar/s6e10-the-original-prior-stack-v5)
- [ektarr/four-model-stacking](https://www.kaggle.com/code/ektarr/four-model-stacking)
- [hemingweb/s6e10-exp02-tabpfn35-route-profile](https://www.kaggle.com/code/hemingweb/s6e10-exp02-tabpfn35-route-profile)
- [hermengardo/single-catboost-eda-ps6e10](https://www.kaggle.com/code/hermengardo/single-catboost-eda-ps6e10)
- [kagankoral/s6e10-encodings-catboost-realmlp-lb-0-961](https://www.kaggle.com/code/kagankoral/s6e10-encodings-catboost-realmlp-lb-0-961)
- [kozykappa/s6e10-route-profile-cross-fitted-target](https://www.kaggle.com/code/kozykappa/s6e10-route-profile-cross-fitted-target)
- [kratosyan/s6e10-xgboost-realmlp-route-id-teacher](https://www.kaggle.com/code/kratosyan/s6e10-xgboost-realmlp-route-id-teacher)
- [yekenot/ps-s6-e10-realmlp-pytabkit](https://www.kaggle.com/code/yekenot/ps-s6-e10-realmlp-pytabkit)
