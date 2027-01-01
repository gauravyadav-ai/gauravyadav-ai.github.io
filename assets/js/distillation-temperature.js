// Enhance the post's static probability table. Keep it usable without JavaScript.
(() => {
  const demo = document.getElementById('kd-temperature');
  if (!demo) return;

  const slider = demo.querySelector('input');
  const readout = demo.querySelector('output');
  const chart = demo.querySelector('.kd-chart');
  const rows = [...demo.querySelectorAll('tbody tr')].map(row => {
    const label = row.querySelector('th');
    const item = document.createElement('li');
    const name = document.createElement('span');
    name.textContent = label.textContent;
    const track = document.createElement('span');
    track.className = 'kd-track';
    const bar = document.createElement('span');
    track.append(bar);
    const value = document.createElement('span');
    item.append(name, track, value);
    chart.append(item);
    return { logit: Number(row.dataset.logit), bar, value };
  });

  const max = Math.max(...rows.map(row => row.logit));
  function update() {
    const temperature = slider.valueAsNumber;
    readout.textContent = 'T = ' + temperature.toFixed(1);
    const weights = rows.map(row => Math.exp((row.logit - max) / temperature));
    const sum = weights.reduce((a, b) => a + b, 0);
    rows.forEach(({ bar, value }, i) => {
      const percent = 100 * weights[i] / sum;
      bar.style.width = percent + '%';
      value.textContent = percent.toFixed(2) + '%';
    });
  }

  slider.addEventListener('input', update);
  update();
  demo.querySelector('details').open = false;
  demo.querySelector('.kd-controls').hidden = false;
})();
