const question = document.querySelector("#question");
const form = document.querySelector("#composer");
const runButton = document.querySelector("#run");
const runIcon = document.querySelector("#run-icon");
const message = document.querySelector("#message");
const tokenSelect = document.querySelector("#tokens");
const modelSelect = document.querySelector("#selection");
const models = ["base", "sft", "ppo"];
const examples = {
  farm: "Một trang trại chăn nuôi có 150 con gà và 100 con vịt. Mỗi con gà ăn hết 120 gram cám mỗi ngày. Mỗi con vịt ăn nhiều hơn mỗi con gà 30 gram cám mỗi ngày. Chủ trang trại đã mua 250 kg cám để dự trữ. Hỏi sau 7 ngày, trang trại còn lại bao nhiêu kg cám?",
  notebooks: "Một cửa hàng có 120 quyển vở. Buổi sáng bán 35 quyển, buổi chiều bán gấp đôi buổi sáng. Cửa hàng còn bao nhiêu quyển vở?",
};
let busy = false;
let stopped = false;
let currentCallId = null;

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
function setMessage(value, error = false) {
  message.textContent = value;
  message.classList.toggle("error", error);
}
function updateButton() {
  runButton.disabled = !busy && !question.value.trim();
  runButton.classList.toggle("running", busy);
  runButton.setAttribute("aria-label", busy ? "Dừng chờ kết quả" : "Gửi bài toán");
  runIcon.textContent = busy ? "■" : "↑";
}
function selectedModels() {
  return modelSelect.value === "all" ? models : [modelSelect.value];
}
function showResult(name, result) {
  const answer = document.querySelector(`#answer-${name}`);
  const output = document.querySelector(`#text-${name}`);
  const time = document.querySelector(`#time-${name}`);
  answer.textContent = result.answer ? `Đáp án: ${result.answer}` : "Chưa có đáp án trong thẻ <answer>";
  answer.classList.toggle("has-answer", Boolean(result.answer));
  output.textContent = result.text || "Model chưa tạo lời giải hiển thị.";
  time.textContent = `${result.seconds}s · ${result.generated_tokens} token`;
}
function prepareCards() {
  const active = selectedModels();
  for (const name of models) {
    document.querySelector(`#card-${name}`).classList.toggle("hidden", !active.includes(name));
    document.querySelector(`#answer-${name}`).textContent = "Đang chạy…";
    document.querySelector(`#answer-${name}`).classList.remove("has-answer");
    document.querySelector(`#text-${name}`).textContent = active.includes(name) ? "Đang khởi động và tạo lời giải…" : "";
    document.querySelector(`#time-${name}`).textContent = "";
  }
}
async function run() {
  const prompt = question.value.trim();
  if (!prompt) { setMessage("Hãy nhập bài toán trước khi gửi.", true); question.focus(); return; }
  if (busy) return;
  busy = true; stopped = false; currentCallId = null;
  updateButton(); prepareCards();
  const started = Date.now();
  setMessage("Đang khởi động model và giải bài toán…");
  try {
    const response = await fetch("/api/generate", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: prompt, selection: modelSelect.value, max_new_tokens: Number(tokenSelect.value) }),
    });
    const accepted = await response.json();
    if (!response.ok) throw new Error(accepted.detail || "Không gửi được yêu cầu.");
    currentCallId = accepted.call_id;
    if (stopped) { await fetch(`/api/cancel/${encodeURIComponent(currentCallId)}`, { method: "POST" }); return; }
    let result = null;
    for (let attempt = 0; attempt < 300 && !stopped; attempt++) {
      await sleep(2000);
      if (stopped) break;
      const poll = await fetch(`/api/result/${encodeURIComponent(currentCallId)}`);
      if (poll.status === 202) {
        setMessage(`Model đang chạy… ${Math.round((Date.now() - started) / 1000)} giây`);
        continue;
      }
      result = await poll.json();
      if (!poll.ok) throw new Error(result.detail || "Inference thất bại.");
      break;
    }
    if (stopped) return;
    if (!result) throw new Error("Hết thời gian chờ. Hãy thử lại với ít token hơn.");
    for (const [name, value] of Object.entries(result.results)) showResult(name, value);
    setMessage(`Hoàn tất sau ${Math.round((Date.now() - started) / 1000)} giây.`);
  } catch (error) {
    if (!stopped) setMessage(error.message || "Không thể chạy model lúc này.", true);
  } finally {
    busy = false; currentCallId = null; updateButton();
  }
}
form.addEventListener("submit", (event) => { event.preventDefault(); if (busy) { stopped = true; setMessage("Đang hủy yêu cầu…"); if (currentCallId) fetch(`/api/cancel/${encodeURIComponent(currentCallId)}`, { method: "POST" }).then((response) => { if (!response.ok) throw new Error("Không hủy được yêu cầu."); setMessage("Đã hủy yêu cầu."); }).catch((error) => setMessage(error.message, true)); } else run(); });
question.addEventListener("input", () => { question.style.height = "auto"; question.style.height = `${Math.min(question.scrollHeight, 144)}px`; updateButton(); });
question.addEventListener("keydown", (event) => { if (event.key === "Enter" && !event.shiftKey && !event.isComposing) { event.preventDefault(); form.requestSubmit(); } });
for (const button of document.querySelectorAll("[data-example]")) button.addEventListener("click", () => { question.value = examples[button.dataset.example]; question.dispatchEvent(new Event("input")); question.focus(); });
updateButton();
