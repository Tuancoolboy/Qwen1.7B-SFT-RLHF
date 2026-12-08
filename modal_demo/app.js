const question = document.querySelector("#question");
const runButton = document.querySelector("#run");
const message = document.querySelector("#message");
const tokenSelect = document.querySelector("#tokens");

for (const button of document.querySelectorAll("[data-example]")) {
  button.addEventListener("click", () => {
    question.value = button.dataset.example;
    question.focus();
  });
}

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

function setMessage(text, error = false) {
  message.textContent = text;
  message.classList.toggle("error", error);
}

function showResult(name, result) {
  const card = document.querySelector(`#card-${name}`);
  const answer = document.querySelector(`#answer-${name}`);
  const text = document.querySelector(`#text-${name}`);
  const time = document.querySelector(`#time-${name}`);
  card.classList.remove("hidden");
  answer.textContent = result.answer ? `Đáp án: ${result.answer}` : "Chưa tìm thấy đáp án trong thẻ <answer>";
  answer.classList.toggle("has-answer", Boolean(result.answer));
  const visibleText = (result.text || "")
    .replace(/<think>[\s\S]*?<\/think>\s*/gi, "")
    .replace(/<think>[\s\S]*$/i, "")
    .trim();
  text.textContent = visibleText || "Model chưa tạo lời giải hiển thị.";
  time.textContent = `${result.seconds}s`;
}

async function run() {
  const prompt = question.value.trim();
  if (!prompt) {
    setMessage("Hãy nhập bài toán trước khi chạy model.", true);
    question.focus();
    return;
  }
  const selection = document.querySelector('input[name="selection"]:checked').value;
  const max_new_tokens = Number(tokenSelect.value);
  runButton.disabled = true;
  const started = Date.now();
  setMessage("Đang khởi động model và giải bài toán…");
  for (const name of ["sft", "ppo"]) {
    document.querySelector(`#card-${name}`).classList.toggle("hidden", selection !== "both" && selection !== name);
    document.querySelector(`#answer-${name}`).textContent = "Đang chờ kết quả…";
    document.querySelector(`#text-${name}`).textContent = "";
    document.querySelector(`#time-${name}`).textContent = "";
  }
  try {
    const response = await fetch("/api/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: prompt, selection, max_new_tokens }),
    });
    const accepted = await response.json();
    if (!response.ok) throw new Error(accepted.detail || "Không gửi được yêu cầu.");
    let completed = false;
    for (let attempt = 0; attempt < 300; attempt++) {
      await sleep(2000);
      const resultResponse = await fetch(`/api/result/${encodeURIComponent(accepted.call_id)}`);
      if (resultResponse.status === 202) {
        setMessage(`Model đang chạy… ${Math.round((Date.now() - started) / 1000)} giây`);
        continue;
      }
      const result = await resultResponse.json();
      if (!resultResponse.ok) throw new Error(result.detail || "Inference thất bại.");
      for (const [name, value] of Object.entries(result.results)) showResult(name, value);
      setMessage(`Hoàn tất sau ${Math.round((Date.now() - started) / 1000)} giây.`);
      completed = true;
      break;
    }
    if (!completed) throw new Error("Hết thời gian chờ kết quả. Hãy thử lại với ít token hơn.");
  } catch (error) {
    setMessage(error.message || "Không thể chạy model lúc này.", true);
  } finally {
    runButton.disabled = false;
  }
}

runButton.addEventListener("click", run);
