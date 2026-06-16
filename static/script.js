async function updatePrediction() {
  try {
    const res = await fetch('/prediction');
    const data = await res.json();

    document.getElementById('gesture-text').textContent = data.gesture;

    const fill = document.getElementById('confidence-fill');
    const value = document.getElementById('confidence-value');

    fill.style.width = data.confidence + '%';
    value.textContent = data.confidence + '%';
  } catch (err) {
    console.error('Prediction fetch failed', err);
  }
}

setInterval(updatePrediction, 300);