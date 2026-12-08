# Vietnamese Math: SFT → GRPO trên Modal A100

## Mục tiêu và phạm vi

Triển khai pipeline theo `vietnamese_math_llm_prompt.md`, tham khảo notebook
`[Training]_LLM_SFT.ipynb`. Train model giải toán bằng tiếng Việt, trả đáp án
cuối trong `\boxed{...}`, đo kết quả trước và sau mỗi giai đoạn.
Người dùng đã chọn làm cả SFT và GRPO. Cấu hình bên dưới là đề xuất triển khai,
chưa phải kết quả thực nghiệm hay cấu hình đã được người dùng duyệt.

## Hướng triển khai

- **Đề xuất: Unsloth + QLoRA + TRL.** Giữ model và các cấu hình LoRA hợp lý
  từ notebook; dùng SFTTrainer và GRPOTrainer với bộ phiên bản được pin sau
  khi kiểm tra dependency. Cần kiểm chứng các bản vá Unsloth trên GPU.
- **Phương án khác: Transformers + PEFT + TRL.** Ít phụ thuộc bản vá Unsloth,
  nhưng khác backend notebook gốc và có thể chậm hơn. Chỉ chuyển hướng khi
  smoke test chứng minh backend đề xuất không tương thích.

Không triển khai PPO, reward model hay DPO trong baseline.

## Tài nguyên và lưu trữ

- Python 3.11 trong Modal image; môi trường CLI riêng trong workspace.
- Một GPU `A100` theo yêu cầu, mặc định cấu hình Modal A100 40GB;
  cho phép chọn `A100-80GB`. Batch size chưa được benchmark.
- Modal Volume chứa cache Hugging Face, dữ liệu đã xử lý, manifest,
  checkpoint, adapter, tokenizer, metrics và ví dụ dự đoán.
- HF token lấy từ Modal Secret hoặc biến môi trường, không ghi vào mã/log.
- Chạy lần lượt các stage để không giữ nhiều GPU cùng lúc.
- Tách run ID smoke và full; không dùng checkpoint smoke cho full training.
- Không tự động upload model hoặc dữ liệu lên Hub.

## Dữ liệu và kiểm soát leakage

- SFT: `5CD-AI/Vietnamese-meta-math-MetaMathQA-40K-gg-translated`,
  kiểm tra schema rồi dùng `query_vi`, `response_vi`.
- GRPO: `hllj/vi_gsm8k`, kiểm tra split và schema, dùng `question`, `answer`;
  không đưa `explanation` hoặc answer vào prompt.
- Giữ test riêng, chỉ dùng train/validation cho huấn luyện và chọn checkpoint.
- Seed 42, lọc mẫu rỗng, loại trùng, lưu revision và hash dữ liệu đã xử lý.
- Dùng trường câu hỏi tiếng Anh/ID gốc khi có và exact/near matching ở cả hai
  ngôn ngữ để tìm overlap; xuất báo cáo số mẫu bị loại và các cặp nghi ngờ.
- Không tuyên bố loại bỏ hoàn toàn leakage nếu thiếu ID gốc hoặc khác bản dịch.

## SFT

- Model `unsloth/Llama-3.2-1B-Instruct-bnb-4bit`, 4-bit, BF16.
- LoRA rank/alpha 16/16, dropout 0, rsLoRA, 7 target modules như notebook.
- Sequence length khởi đầu 2048; báo cáo phân bố độ dài và tỷ lệ loại/truncate.
- Assistant-only loss; kiểm tra labels, padding, EOS bằng mẫu tokenize thực tế.
- Kiểm tra đáp án cuối SFT; chỉ thêm `\boxed{...}` khi trích xuất được đáp án
  tin cậy từ lời giải, không tự tạo ground truth; báo cáo mẫu bị loại.
- Batch 4, accumulation 16, learning rate 1e-4, cosine, warmup ratio 0.05.
- Mặc định 1 epoch, có tham số đổi 1–3 epochs; chọn bằng validation loss.
- Lưu đầy đủ trainer checkpoint để resume, và adapter/tokenizer để inference.

## GRPO

- Load adapter SFT đã hoàn tất dưới dạng trainable; không tạo adapter ngẫu nhiên
  đè lên adapter SFT. Ghi nguồn checkpoint vào manifest.
- 4 generations/prompt, learning rate 5e-6, 1 epoch, clipping epsilon 0.2.
- Chọn rõ `loss_type="grpo"`, beta 0 ở baseline; ghi đầy đủ cấu hình thực tế.
- Batch rollout tương thích với 4 generations theo API phiên bản đã pin.
- Reward 1/0 từ Math-Verify, trích xuất đáp án cuối có kiểm soát; không tìm số
  đúng trong reasoning. Đáp án không parse được nhận 0.
- Test phân số, thập phân, số âm, biểu thức tương đương, sai và thiếu đáp án.
- Log mean/std reward, tỷ lệ nhóm có advantage khác 0, độ dài output, LR,
  peak VRAM và KL khi cấu hình bật KL.

## Chạy và đánh giá

- Entry point: prepare, smoke, sft, grpo, evaluate, pipeline; resume rõ stage.
- Smoke: kiểm tra GPU/BF16, dataset, masking, reward, vài optimizer steps,
  lưu/load checkpoint SFT và cập nhật GRPO thực tế.
- Smoke chấp nhận nhóm có reward toàn 0; kiểm tra đường chạy và trạng thái
  optimizer, không yêu cầu reward dương để coi việc tích hợp là thành công.
- Commit Modal Volume sau mỗi lần lưu checkpoint và khi kết thúc stage;
  giữ optimizer/scheduler/RNG state để resume khi job bị ngắt.
- Full chỉ chạy sau smoke thành công; nếu OOM, dừng với cấu hình và hướng dẫn
  giảm bộ nhớ, không âm thầm đổi protocol.
- E0 base, E1 SFT, E2 SFT+GRPO dùng cùng test, prompt, verifier và greedy decoding.
- Báo cáo pass@1, parse rate, output length, latency, peak VRAM, predictions
  đúng/sai và bảng so sánh JSON/CSV. Có tập ví dụ cho người dùng đánh giá reasoning.
- Không tạo metrics giả; ghi rõ stage thực thi và stage chưa chạy.

## Cấu trúc dự kiến

- `modal_app.py`: image, secrets, volumes, GPU functions và CLI.
- `math_training/`: cấu hình, dữ liệu, reward, SFT, GRPO, evaluation.
- `tests/`: reward, chống leakage, masking, cấu hình và điều kiện resume.
- `README.md`: setup, HF links, lệnh smoke/full/resume, lấy kết quả.

## Nguồn đã kiểm tra

- https://huggingface.co/docs/trl/grpo_trainer
- https://huggingface.co/docs/trl/sft_trainer
- https://modal.com/docs/guide/gpu
- Hai dataset và model Hugging Face trong prompt gốc.

## Điều kiện hiện tại

Notebook gốc đã được đọc. CLI `modal` chưa có trên PATH; chưa cài dependency,
chưa kiểm tra đăng nhập Modal và chưa khởi chạy GPU. Phiên bản thư viện và
khả năng chạy thực tế cần xác minh ở bước implementation/smoke test.
