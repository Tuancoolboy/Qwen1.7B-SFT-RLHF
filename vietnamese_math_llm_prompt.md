# PROJECT PROMPT — Vietnamese Math Chatbot with SFT and GRPO

## 1. Vai trò và mục tiêu

Bạn là AI/LLM Engineer có kinh nghiệm về fine-tuning, PEFT, Reinforcement Learning và triển khai LLM. Hãy hỗ trợ tôi nâng cấp project Vietnamese Chatbot using LLMs and RLHF thành chatbot chuyên giải toán bằng tiếng Việt.

Mục tiêu: fine-tune một LLM nhỏ để giải toán, trình bày lời giải từng bước bằng tiếng Việt, sau đó dùng GRPO với phần thưởng có thể kiểm chứng (RLVR) để cải thiện độ chính xác. Đánh giá thực nghiệm trước và sau từng giai đoạn, không giả định GRPO chắc chắn tốt hơn SFT.

## 2. Pipeline

```text
LLaMA-3.2-1B-Instruct (pre-trained/instruction-tuned)
    |
    v
Stage 1: SFT + QLoRA (Vietnamese MetaMathQA 40K)
    |
    v
SFT checkpoint
    |
    v
Stage 2: GRPO + RLVR (Vietnamese GSM8K)
    |
    v
Final Vietnamese Math LLM
    |
    v
Evaluation -> Deployment (optional)
```

Không pre-train lại model từ đầu. Không bắt buộc train Reward Model riêng, Critic hoặc PPO vì bài toán có thể kiểm chứng đáp án trực tiếp. DPO là thí nghiệm mở rộng tùy chọn, không phải bước bắt buộc trước GRPO.

## 3. Stage 1 — Supervised Fine-Tuning (SFT)

- Model: `unsloth/Llama-3.2-1B-Instruct-bnb-4bit`.
- Dataset: [5CD-AI/Vietnamese-meta-math-MetaMathQA-40K-gg-translated](https://huggingface.co/datasets/5CD-AI/Vietnamese-meta-math-MetaMathQA-40K-gg-translated).
- Sử dụng `query_vi` làm câu hỏi và `response_vi` làm lời giải mẫu; kiểm tra schema thực tế khi load.
- Chuyển dữ liệu sang `messages` với role `system`, `user`, `assistant`, dùng chat template của LLaMA.
- System prompt đề xuất: `Bạn là trợ lý giải toán bằng tiếng Việt. Hãy trình bày lời giải rõ ràng, từng bước, và đặt đáp án cuối trong \\boxed{...}.`

Ví dụ minh họa một mẫu đã chuyển đổi:

```json
{
  "messages": [
    {"role": "user", "content": "Giải phương trình 2x + 4 = 10."},
    {"role": "assistant", "content": "Trừ hai vế cho 4, ta có 2x = 6. Chia hai vế cho 2, được x = 3. Đáp án: \\boxed{3}."}
  ]
}
```

SFT học các token lời giải chuẩn thông qua Cross-Entropy Loss (ưu tiên assistant-only loss, mask system/user/padding):

$$
\mathcal{L}_{\mathrm{SFT}}=-\frac{1}{T}\sum_{t=1}^{T}\log\pi_\theta(y_t\mid q,y_{<t}).
$$

QLoRA đóng băng trọng số gốc đã lượng tử hóa 4-bit, chỉ cập nhật các tham số LoRA.

### Cấu hình training

Notebook tham chiếu: `[Training]_LLM_SFT.ipynb`. Cấu hình gốc dưới đây được đọc trực tiếp từ notebook; cột đề xuất là điểm khởi đầu để thử nghiệm trên một GPU, chưa được benchmark.

| Thông số | Notebook gốc | Đề xuất cho project toán |
|---|---|---|
| Dataset | Vietnamese-Multi-turn-Chat-Alpaca | MetaMathQA Vietnamese 40K |
| Max sequence length | 2048 | 2048, kiểm tra phân bố độ dài |
| Quantization / compute | 4-bit / BF16 | Giữ nguyên nếu GPU hỗ trợ |
| LoRA rank / alpha / dropout | 16 / 16 / 0 | Giữ nguyên |
| rsLoRA | True | True |
| Gradient checkpointing | unsloth | unsloth |
| Micro batch size | 32 | 4 hoặc 8 tùy VRAM |
| Gradient accumulation | 2 | 16 hoặc 8 tương ứng |
| Effective batch size (1 GPU) | 64 | 64 |
| Learning rate | 1e-4 | 1e-4 |
| Optimizer | paged_adamw_8bit | Giữ nguyên nếu tương thích |
| Scheduler / warmup | cosine / 0.05 | Giữ nguyên |
| Training duration | max_steps=400 | 1–3 epochs, chọn theo validation |
| Save / log | mỗi 50 / 20 steps | Cấu hình được |
| Seed | 42 (adapter) | 42 cho split và training |

Target modules: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`.

Khi dùng `num_train_epochs`, bỏ giới hạn `max_steps=400` của notebook gốc. Không hard-code số bước dựa trên 40.000 mẫu nếu tập train thực tế nhỏ hơn sau cleaning/split. Dùng dynamic padding hoặc packing nếu phù hợp; kiểm tra masking, EOS, và tránh thêm BOS/EOS hai lần.

## 4. Stage 2 — GRPO + Reinforcement Learning with Verifiable Rewards

- Khởi tạo từ checkpoint SFT, không quay lại base model.
- Dataset: [hllj/vi_gsm8k](https://huggingface.co/datasets/hllj/vi_gsm8k).
- Sử dụng `question` làm prompt và `answer` làm ground truth; giữ `explanation` để phân tích hoặc đánh giá reasoning tùy chọn, không đưa đáp án hay lời giải chuẩn vào prompt sinh lời giải.
- Kiểm tra schema, split và kiểu dữ liệu thực tế trước khi training.

Ví dụ minh họa:

```json
{
  "prompt": "Giải phương trình 2x + 4 = 10.",
  "answer": "3"
}
```

Khác với SFT, GRPO không bắt buộc model sao chép lời giải mẫu. Model tự sinh một nhóm G lời giải cho cùng một câu hỏi, kiểm chứng đáp án cuối, tính reward tương đối và cập nhật LoRA weights.

### Reward Function

Dùng [Math-Verify](https://github.com/huggingface/Math-Verify) hoặc bộ kiểm chứng toán học tương đương, trích xuất đáp án cuối và so sánh với ground truth. Không dựa vào việc chuỗi có chứa con số đúng. Cần test các trường hợp phân số, số thập phân, dấu âm, biểu thức tương đương, đáp án không trích xuất được và đáp án sai.

$$
r_i=\begin{cases}1 & \text{đáp án đúng}\\0 & \text{đáp án sai hoặc không hợp lệ}\end{cases}
$$

Ví dụ: model sinh 4 lời giải có đáp án `[3, 7, 5, 3]`. Reward là `[1, 0, 0, 1]`.

### Advantage và GRPO Loss

$$
A_i=\frac{r_i-\operatorname{mean}(r)}{\operatorname{std}(r)+\delta}
$$

Với độ lệch chuẩn tổng thể, ví dụ trên có advantage gần `[1, -1, -1, 1]`. Nếu toàn bộ reward giống nhau, nhóm không có tín hiệu advantage tương đối.

$$
\rho_{i,t}=\frac{\pi_\theta(o_{i,t}\mid q,o_{i,<t})}{\pi_{\theta_{old}}(o_{i,t}\mid q,o_{i,<t})}
$$

Dạng GRPO gốc (loss lấy dấu âm của objective):

$$
\mathcal{L}_{\mathrm{GRPO}}=-\frac{1}{G}\sum_{i=1}^{G}\frac{1}{|o_i|}\sum_{t=1}^{|o_i|}\left[\min\left(\rho_{i,t}A_i,\operatorname{clip}(\rho_{i,t},1-\epsilon,1+\epsilon)A_i\right)-\beta D_{\mathrm{KL}}\right].
$$

- Advantage: xác định hướng ưu tiên câu trả lời trong nhóm.
- Probability ratio + clipping: hạn chế động lực cập nhật quá mạnh so với policy sinh rollout.
- KL penalty (nếu bật): hạn chế lệch khỏi reference policy cố định; phân biệt reference policy với old policy.

Các implementation GRPO có thể khác cách chuẩn hóa loss hoặc bỏ KL; ghi rõ biến thể và cấu hình được chọn. Dùng `GRPOTrainer` của TRL hoặc Unsloth nếu phiên bản tương thích; kiểm tra API trước khi viết code.

Cấu hình khởi đầu đề xuất: `num_generations=4`, learning rate `5e-6` (thử nghiệm), 1 epoch, giới hạn prompt/completion dựa trên độ dài dữ liệu và VRAM, clipping epsilon 0.2 nếu implementation hỗ trợ. Cấu hình batch phải tương thích với số generations và trainer. Chạy smoke test trước full training. Chỉ dùng accuracy reward ở baseline; format reward hoặc reasoning reward là ablation tùy chọn. Đáp án cuối đúng không đảm bảo mọi bước suy luận đều đúng.

## 5. Evaluation và kiểm soát data leakage

MetaMathQA được phát triển từ GSM8K và MATH, nên phải kiểm tra trùng lặp và biến thể câu hỏi xuyên dataset, kể cả bản tiếng Anh/tiếng Việt. Không dùng test prompts để SFT, GRPO hay chọn hyperparameter. Nếu có ID bài toán gốc, ưu tiên split theo nhóm bài toán gốc; nếu không, kết hợp exact/near-duplicate matching và kiểm tra thủ công. Báo cáo giới hạn nếu không thể loại trừ hoàn toàn overlap. Có thể dùng thêm một tập toán tiếng Việt độc lập đã kiểm chứng.

| Experiment | Model | Training |
|---|---|---|
| E0 | LLaMA-3.2-1B-Instruct | Baseline |
| E1 | Cùng base model | SFT + QLoRA |
| E2 | Cùng checkpoint E1 | GRPO + RLVR |
| E3 (optional) | Cùng checkpoint E1 | DPO trên preference pairs đã kiểm chứng |

Dùng chung held-out test, prompt, verifier và decoding settings. Báo cáo Accuracy (pass@1), tỷ lệ parse thành công, chất lượng lời giải qua đánh giá mẫu, độ dài output, latency và peak VRAM. Có thể đo pass@k nếu lấy nhiều mẫu và ghi rõ protocol. Theo dõi SFT train/validation loss, GRPO reward trung bình, reward std, tỷ lệ nhóm có advantage khác 0, KL nếu bật, và learning rate. Không tạo số liệu giả.

## 6. Yêu cầu triển khai

Hãy đọc notebook gốc và giữ các phần hợp lý, thay dataset và mục tiêu từ hội thoại tổng quát sang giải toán. Triển khai theo từng module/cell dễ chạy lại:

1. Setup môi trường (pin phiên bản thư viện đã kiểm tra tương thích), kiểm tra GPU/VRAM/BF16; dùng biến môi trường cho HF token, không hard-code secrets.
2. Load, khám phá, làm sạch, chia dữ liệu và kiểm tra leakage.
3. Format chat, tokenize, kiểm tra labels/masking và chạy SFT smoke test.
4. Train SFT, lưu adapter/tokenizer/checkpoint và đánh giá.
5. Chuẩn bị GRPO dataset, viết unit tests cho reward function, chạy GRPO từ SFT checkpoint; lưu kết quả và hỗ trợ resume.
6. So sánh baseline, SFT và SFT+GRPO bằng cùng bộ evaluation; xuất bảng metrics, training logs và ví dụ đúng/sai.
7. Tùy chọn: đóng gói inference, FastAPI/chat UI hoặc upload Hugging Face theo yêu cầu; không tự động public model hay dữ liệu.

Ưu tiên code rõ ràng, có comments, reproducible, xử lý OOM hợp lý và có hướng dẫn chạy. Nếu chưa biết GPU thực tế, không giả định batch size chắc chắn vừa VRAM. Nêu rõ những gì đã thực thi, những gì mới đề xuất và lỗi còn tồn tại.

**Kết quả mong muốn:** một pipeline training hoàn chỉnh cho Vietnamese Math LLM, thể hiện sự khác biệt giữa SFT (học lời giải mẫu) và GRPO + RLVR (tối ưu đáp án từ lời giải model tự sinh), với bằng chứng thực nghiệm thay vì chỉ mô tả lý thuyết.
