# Qwen1.7B-SFT-RLHF

Vietnamese Math LLM — SFT → GRPO trên Modal.com

## Run mới: Qwen3 1.7B SFT

App `qwen_sft_app.py` chạy một run tách biệt trên Modal Volume `vi-math-qwen-artifacts`.
Model gốc là [`Qwen/Qwen3-1.7B`](https://huggingface.co/Qwen/Qwen3-1.7B),
dữ liệu là Vietnamese MetaMathQA 40K như run SFT trước. Cấu hình LoRA:
`r=16`, `lora_alpha=32`, `use_rslora=False`; train 1 epoch. Checkpoint
Trainer được lưu mỗi 50 optimizer steps, tối đa ba checkpoint trên Volume.
Adapter SFT pass 2 và tokenizer phục vụ inference đã được công bố trong repo Hugging Face public
[`sanim05/qwen3-1.7b-vietnamese-math-sft-20261207`](https://huggingface.co/sanim05/qwen3-1.7b-vietnamese-math-sft-20261207).
Các file inference nằm ở thư mục gốc; repo public không chứa checkpoint resume hoặc PPO.

Chọn đúng Modal profile có workspace `tuancoolboy`. Workspace cần Secret
`huggingface-secret-2231new` chứa `HF_TOKEN` của `sanim05` có quyền ghi vào repo trên. Các lệnh sau mô tả quy trình train ban đầu; không cần chạy lại để dùng bản public:

```bash
MODAL_PROFILE=tuancoolboy .venv/bin/modal deploy qwen_sft_app.py
MODAL_PROFILE=tuancoolboy .venv/bin/modal run qwen_sft_app.py --stage smoke
# Xem kết quả smoke trong Modal trước khi gửi full run.
MODAL_PROFILE=tuancoolboy .venv/bin/modal run qwen_sft_app.py --stage full
```

Trong quy trình ban đầu, lệnh `full` kiểm tra smoke, chuẩn bị dữ liệu, train hoặc resume checkpoint trên Volume và upload lên repo private. Bản public hiện tại được phát hành bằng `qwen3_hf_public_release_app.py`; model card nằm ở `qwen3_sft_model_card.md`.

## Cấu hình hiện tại: SFT 40K → Hugging Face → dừng

SFT giai đoạn 1 **vẫn dùng Vietnamese MetaMathQA 40K**, giữ nguyên run ID
`vi-math-20261206`, cấu hình và dữ liệu đã chuẩn bị. App mới đọc manifest cũ,
resume checkpoint SFT gần nhất nếu có, hoặc bỏ qua train nếu SFT đã hoàn tất.
Sau khi lưu adapter/tokenizer lên repo private, app dừng; không có GRPO hay
bước đánh giá model gốc trong app `vietnamese-math-sft-only`.

Dataset Argilla được dịch **độc lập**, không đưa vào SFT giai đoạn 1:

- Gốc: `data/raw/distilabel-math-preference-dpo/train.parquet` và `train.jsonl`, 2418 mẫu.
- Ba trường được dịch: `instruction`, `chosen_response`, `rejected_response`.
- Bản gốc, ratings và metadata được giữ nguyên; bản dịch thêm hậu tố `_vi`.
- DeepSeek chỉ được yêu cầu dịch, không sửa toán, không thêm lời giải/nhận xét.
  Công thức và số được bảo vệ/kiểm tra. Cần rà soát mẫu vì kiểm tra tự động
  không chứng minh toàn bộ nội dung dịch hoàn toàn trung thành.
- `.env` có key, được bỏ qua bởi Git; `.env.example` không chứa key.

Điền `DEEPSEEK_API_KEY` vào `.env`, rồi triển khai và gửi hai job độc lập:

```bash
.venv/bin/modal deploy sft_only_app.py
.venv/bin/modal run sft_only_app.py --stage all
```

CLI chỉ gửi `spawn()` tới deployment rồi thoát. App CPU dịch Argilla qua API;
GPU A100 chạy SFT 40K. Không cần giữ terminal mở. Không gửi lệnh nhiều lần
trong khi cùng run đang chạy.

Hoặc gửi riêng từng việc:

```bash
.venv/bin/modal run sft_only_app.py --stage translate
.venv/bin/modal run sft_only_app.py --stage pipeline
```

Sau SFT, weights được upload vào subfolder `sft-metamath-vi` của repo private
trong `HF_REPO_ID`; checkpoint resume vẫn nằm trên Volume. Bản dịch Argilla
lưu ở `vi-math-artifacts/distilabel-math-vi/dataset_vi.jsonl`; tải về bằng:

```bash
.venv/bin/modal volume get vi-math-artifacts distilabel-math-vi ./data/translated/distilabel-math-vi
```

Dịch thử local có resume cache, không cần GPU:

```bash
.venv/bin/python -m math_training.translate --limit 1 --output data/translated/preview
```

Các phần SFT→GRPO bên dưới mô tả workflow cũ và không được dùng cho lần chạy
SFT-only hiện tại.

Toàn bộ training và evaluation chạy trên **GPU A100 tại Modal.com**.
Máy cá nhân chỉ cần Python và CLI Modal để gửi job, không cần CUDA/Torch.
Log và trạng thái job xem trong dashboard Modal; checkpoint lưu trên Modal Volume.

## Model và dữ liệu

| Giai đoạn | Hugging Face |
|---|---|
| Model | [unsloth/Llama-3.2-1B-Instruct-bnb-4bit](https://huggingface.co/unsloth/Llama-3.2-1B-Instruct-bnb-4bit) |
| SFT | [Vietnamese MetaMathQA 40K](https://huggingface.co/datasets/5CD-AI/Vietnamese-meta-math-MetaMathQA-40K-gg-translated) |
| GRPO | [hllj/vi_gsm8k](https://huggingface.co/datasets/hllj/vi_gsm8k) |
| Kiểm tra overlap tiếng Anh | [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k) |

Pipeline: chuẩn bị dữ liệu → đánh giá base → SFT → đánh giá SFT → GRPO từ
adapter SFT → đánh giá GRPO. Không train lại từ đầu và không train reward model.
Không tự upload model/dữ liệu lên Hugging Face.

Người dùng đã yêu cầu thêm upload vào repo private mới. Upload chỉ bật khi
truyền `--repo-id`; không upload dữ liệu gốc hoặc optimizer state.

## 1. Chuẩn bị CLI và tài khoản Modal

Trong thư mục project:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements-local.txt
.venv/bin/modal setup
.venv/bin/modal profile current
```

Nếu đã đăng nhập, bỏ qua `modal setup`. Kiểm tra profile trước khi chạy để chọn
đúng workspace được tính phí. Modal cần tài khoản có quyền dùng GPU và billing.

Các repo mặc định public nên HF token là tùy chọn. Nếu bị giới hạn hoặc cần token,
tạo Secret trong Modal Dashboard, đặt tên `huggingface-secret`, key `HF_TOKEN`.
Chọn secret bằng biến môi trường, không ghi token vào code:

```bash
export HF_SECRET=huggingface-secret
```

## 2. Chạy smoke test trên A100

```bash
.venv/bin/modal run --detach modal_app.py --stage smoke --run-id vi-math-v1
```

Smoke là lần chạy kiểm tra ngắn, in link tới app trên Modal.com. Với job full
dài, dùng deployment và `spawn()` ở phần tiếp theo để client thoát ngay sau
khi gửi việc. Không có web endpoint công khai.

Smoke dùng dữ liệu nhỏ, SFT 2 optimizer steps, GRPO 2 optimizer steps và 8 câu
evaluation cho từng model. GRPO smoke giới hạn 128 completion tokens. Đây là
kiểm tra tích hợp; accuracy/reward thấp hoặc toàn 0 không chứng minh lỗi.
Mỗi stage có timeout tối đa 24 giờ, không phải cam kết thời gian chạy.

Job đầu build image CUDA và tải model nên có thể mất vài phút trước khi train.
Mặc định `gpu="A100"` theo [tài liệu Modal](https://modal.com/docs/guide/gpu).
Để yêu cầu 80GB:

```bash
MATH_GPU=A100-80GB .venv/bin/modal run --detach modal_app.py --stage smoke --run-id vi-math-v1
```

## 3. Chạy full SFT → GRPO

Sau khi smoke **hoàn thành thành công**, dùng cùng run ID và cấu hình:

```bash
.venv/bin/modal deploy modal_app.py
.venv/bin/python -m math_training.submit --run-id vi-math-v1
```

`submit` tra cứu function đã deploy rồi gọi `spawn()`, ghi `function_call_id`
vào `outputs/<run-directory>-submission.json` và thoát ngay. Pipeline và các
GPU stage chạy trong deployment; client không chờ kết quả qua kết nối local.
Mặc định tiếp tục các phần đã lưu. Chỉ gửi một job cho một run ID tại một thời điểm.

Để tự lưu hai adapter vào repo private sau khi pipeline hoàn tất:

```bash
.venv/bin/python -m math_training.submit --run-id vi-math-v1 --repo-id sanim05/llama-3.2-1b-vietnamese-math-sft-grpo-20261206
```

Khi deploy, token từ Secret đã chọn hoặc token cache trên máy được gắn vào
function upload qua Modal Secret. Không ghi token vào mã hoặc log. Nếu đổi
token, deploy lại trước khi gửi job; `submit` không truyền token trong payload.
Repo cần đã tồn tại ở chế độ private và token có quyền ghi. Thư mục `sft/`
và `grpo/` chứa adapter/tokenizer; `evaluation/` chỉ chứa metrics tổng hợp.
Nếu upload lỗi sau khi train xong, chạy riêng bước upload:

```bash
.venv/bin/python -m math_training.submit --stage upload --run-id vi-math-v1 --repo-id sanim05/llama-3.2-1b-vietnamese-math-sft-grpo-20261206
```

Full bắt buộc có marker smoke thành công, dùng thư mục riêng nên không tiếp tục
từ weights của smoke. Mặc định train 1 epoch mỗi stage. Để đổi epochs, truyền
cùng cấu hình cho smoke và full, dùng run ID mới:

```bash
.venv/bin/modal run --detach modal_app.py --stage smoke --run-id vi-math-3ep --sft-epochs 3
.venv/bin/modal run --detach modal_app.py --stage pipeline --run-id vi-math-3ep --sft-epochs 3
```

Chỉ gửi job full khi smoke phía trên đã hoàn thành. Xem dashboard hoặc tải
`smoke-complete.json` để kiểm tra. Các lệnh `modal run` cho stage full cũng
chỉ gửi `spawn()` tới deployment đã có, rồi thoát; phải deploy trước.

Nếu muốn chạy từng bước:

```bash
.venv/bin/modal run --detach modal_app.py --stage prepare --run-id vi-math-v1
.venv/bin/modal run --detach modal_app.py --stage sft --run-id vi-math-v1
.venv/bin/modal run --detach modal_app.py --stage grpo --run-id vi-math-v1
.venv/bin/modal run --detach modal_app.py --stage evaluate --run-id vi-math-v1
```

Các lệnh từng bước cũng phải chạy tuần tự và cần smoke thành công cho GPU full.
Đánh giá base/SFT/GRPO dùng chung test và greedy decoding.

## 4. Resume và tải kết quả

```bash
.venv/bin/modal run --detach modal_app.py --stage pipeline --run-id vi-math-v1 --resume
.venv/bin/modal volume get vi-math-artifacts vi-math-v1-full ./outputs/vi-math-v1-full
```

Pipeline bỏ qua các stage đã hoàn thành, resume stage có checkpoint đầy đủ
và bắt đầu mới stage chưa chạy. Khi chạy riêng `--stage sft --resume` hoặc
`--stage grpo --resume`, checkpoint của stage đó phải tồn tại. Smoke bị ngắt
có thể tiếp tục với `--stage smoke --resume`.

Evaluation in log tiến độ mỗi 10 câu, commit kết quả định kỳ và phục hồi từ
JSONL đã lưu. `progress.json` trong run directory ghi stage và tiến độ mới nhất.
Nếu một lần ghi cuối bị ngắt, phần chưa hoàn chỉnh được giữ ở file
`.interrupted-tail`, các kết quả hoàn chỉnh trước đó vẫn được dùng.

Nếu SFT đã chạy, dùng app phụ để dịch/upload mà không deploy lại hoặc restart
worker training đang hoạt động:

```bash
.venv/bin/modal deploy artifact_jobs.py
.venv/bin/modal run artifact_jobs.py --stage all
```

App phụ dùng hai Modal Secrets đã tạo: `vi-math-deepseek` (DEEPSEEK_API_KEY)
và `vi-math-hf-upload` (HF_TOKEN). Nó chờ completion marker SFT trên Volume,
upload SFT rồi dừng; không có GPU hay code khởi chạy training. Dataset Argilla
được dịch bởi CPU worker độc lập. Không deploy lại app SFT đang train chỉ để
thay cấu hình dịch hoặc upload.

Volume `vi-math-artifacts` chứa:

```text
vi-math-v1-smoke/             # smoke-complete.json chỉ có khi smoke đã xong
vi-math-v1-full/
  run.json                   # config bất biến và hash dữ liệu
  environment.json           # GPU/VRAM, phiên bản thư viện
  data/                      # splits, revisions, báo cáo cleaning/overlap
  sft/
    checkpoint-*/            # optimizer/scheduler/RNG để resume
    adapter/                 # adapter + tokenizer được chọn theo validation loss
    tokenization.json        # độ dài và số mẫu bị loại vì quá dài
    events.jsonl
    complete.json
  grpo/
    checkpoint-*/
    adapter/
    rollout_metrics.jsonl
    events.jsonl
    complete.json
  evaluation/
    base-predictions.jsonl
    sft-predictions.jsonl
    grpo-predictions.jsonl
    comparison.json
    comparison.csv
```

Checkpoint commit định kỳ lên Volume. Cache model/dataset lưu ở Volume riêng
`vi-math-hf-cache`. Không chạy hai job cùng run ID đồng thời.
Mỗi GPU stage dùng container mới; cache/log Xet tạm đặt ngoài Volume để tránh
lỗi reload khi thư viện giữ file mở.

## Cấu hình và giới hạn

- SFT: QLoRA 4-bit/BF16, rsLoRA rank 16/alpha 16, dropout 0, LR 1e-4,
  batch 4 × accumulation 16, context 2048, cosine/warmup 0.05.
- Dùng `transformers.Trainer` cho SFT với labels đã mask rõ ràng; không phụ
  thuộc khả năng `{% generation %}` của chat template Llama. EOS thật vẫn được
  học, padding mới nhận label -100. Mẫu quá dài bị loại và báo cáo.
- GRPO: load LoRA SFT dưới dạng trainable; 4 generations, LR 5e-6,
  batch 4 × accumulation 4, prompt 512, completion 1024, epsilon 0.2,
  `loss_type="grpo"`, reward scale theo group, **beta=0**, không dùng vLLM.
- Beta cố định 0: bật KL với PEFT có thể tham chiếu base model thay vì model SFT;
  cần triển khai frozen SFT reference riêng trước khi thay đổi baseline này.
- Math-Verify chỉ so đáp án trong `\boxed{...}` cuối cùng; thiếu/sai đáp án
  nhận 0. Đây là accuracy reward, không phải kiểm chứng mọi bước suy luận.
- Dữ liệu validation GRPO/test được bảo vệ khi lọc SFT. Kiểm tra exact/near
  duplicate tiếng Việt/Anh là heuristic; chưa đảm bảo loại mọi biến thể gốc
  GSM8K hoặc bản dịch khác. Đọc báo cáo và rà soát trước khi công bố kết quả.
- Không tự giả định GRPO tốt hơn SFT. Xem pass@1, parse rate, độ dài, latency,
  peak VRAM, reward std và nonzero advantage, rồi đọc mẫu lời giải đúng/sai.
- `requirements-gpu.lock` là lock dependency Linux; tính tương thích GPU phải
  được xác minh bằng smoke. Nếu OOM, thử A100-80GB hoặc sửa cấu hình với run ID
  mới và chạy lại smoke; không âm thầm thay protocol đang đánh giá.

## Kiểm thử CPU

```bash
.venv/bin/python -m pytest -q
.venv/bin/ruff check math_training modal_app.py tests
```

Các kiểm thử CPU không thay cho việc thực thi SFT/GRPO trên GPU.
