const tabs = document.querySelectorAll(".tab");
const uploadPane = document.getElementById("uploadPane");
const cameraPane = document.getElementById("cameraPane");
const imageInput = document.getElementById("imageInput");
const preview = document.getElementById("preview");
const analyzeBtn = document.getElementById("analyzeBtn");
const video = document.getElementById("video");
const placeholder = document.getElementById("cameraPlaceholder");
const message = document.getElementById("message");
let cameraStream = null;
let cameraTimer = null;
let frameBusy = false;

tabs.forEach(tab => tab.addEventListener("click", () => {
  tabs.forEach(item => item.classList.toggle("active", item === tab));
  const cameraMode = tab.dataset.tab === "camera";
  uploadPane.classList.toggle("hidden", cameraMode);
  cameraPane.classList.toggle("hidden", !cameraMode);
  message.textContent = "";
}));

imageInput.addEventListener("change", () => {
  const file = imageInput.files[0];
  if (!file) return;
  preview.src = URL.createObjectURL(file);
  preview.classList.remove("hidden");
  analyzeBtn.disabled = false;
  message.textContent = "";
});

analyzeBtn.addEventListener("click", async () => {
  const file = imageInput.files[0];
  if (!file) return;
  const form = new FormData();
  form.append("image", file);
  analyzeBtn.disabled = true;
  message.textContent = "Analyzing image...";
  try {
    const response = await fetch("/predict", { method: "POST", body: form });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Prediction failed.");
    showResult(data);
  } catch (error) {
    message.textContent = error.message;
  } finally {
    analyzeBtn.disabled = false;
  }
});

function showResult(data) {
  document.getElementById("emptyState").classList.add("hidden");
  document.getElementById("result").classList.remove("hidden");
  document.getElementById("emotionName").textContent = data.emotion;
  document.getElementById("confidence").textContent = `${data.confidence}%`;
  document.getElementById("confidenceBar").style.width = `${data.confidence}%`;
  const scores = document.getElementById("scores");
  scores.innerHTML = "";
  Object.entries(data.scores).sort((a,b) => b[1]-a[1]).forEach(([name, value]) => {
    const row = document.createElement("div");
    row.className = "score-row";
    const label = document.createElement("span");
    label.textContent = name;
    const track = document.createElement("div");
    track.className = "score-track";
    const fill = document.createElement("div");
    fill.style.width = `${value}%`;
    track.appendChild(fill);
    const score = document.createElement("b");
    score.textContent = `${value}%`;
    row.append(label, track, score);
    scores.appendChild(row);
  });
  message.textContent = "Prediction is an estimate of visible facial expression.";
}

document.getElementById("startCamera").addEventListener("click", startCamera);
document.getElementById("stopCamera").addEventListener("click", stopCamera);

async function startCamera() {
  try {
    cameraStream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
    video.srcObject = cameraStream;
    placeholder.classList.add("hidden");
    document.getElementById("startCamera").disabled = true;
    document.getElementById("stopCamera").disabled = false;
    message.textContent = "Camera started. Predicting periodically...";
    cameraTimer = setInterval(sendFrame, 1400);
  } catch (error) {
    message.textContent = "Camera could not start. Check browser permission and camera availability.";
  }
}

function stopCamera() {
  if (cameraTimer) clearInterval(cameraTimer);
  cameraTimer = null;
  if (cameraStream) cameraStream.getTracks().forEach(track => track.stop());
  cameraStream = null;
  video.srcObject = null;
  placeholder.classList.remove("hidden");
  document.getElementById("startCamera").disabled = false;
  document.getElementById("stopCamera").disabled = true;
  message.textContent = "Camera stopped.";
}

async function sendFrame() {
  if (frameBusy || !video.videoWidth) return;
  frameBusy = true;
  try {
    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext("2d").drawImage(video, 0, 0);
    const response = await fetch("/predict-frame", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image: canvas.toDataURL("image/jpeg", 0.75) })
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Frame prediction failed.");
    showResult(data);
  } catch (error) {
    message.textContent = error.message;
  } finally {
    frameBusy = false;
  }
}

window.addEventListener("beforeunload", stopCamera);
