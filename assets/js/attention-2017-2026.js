(() => {
  const demo = document.getElementById("attention-cost");
  if (!demo) return;

  const slider = demo.querySelector("#att-frames");
  const [linear, square] = demo.querySelectorAll(".att-bar span");
  const number = new Intl.NumberFormat("en-US");
  const size = new Intl.NumberFormat("en-US", {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2
  });

  function update() {
    const frames = slider.valueAsNumber;
    const tokens = 196 * frames;
    const scores = tokens ** 2;
    const fraction = frames / Number(slider.max);
    demo.querySelector("output").value = frames;
    demo.querySelector("#att-count").textContent = frames === 1 ? "1 frame" : frames + " frames";
    demo.querySelector("#att-tokens").textContent = number.format(tokens);
    demo.querySelector("#att-scores").textContent = number.format(scores);
    demo.querySelector("#att-factor").textContent = number.format(frames ** 2) + "×";
    demo.querySelector("#att-memory").textContent = size.format(2 * scores / (1024 ** 2)) + " MiB";
    linear.style.width = 100 * fraction + "%";
    square.style.width = 100 * fraction ** 2 + "%";
  }

  slider.addEventListener("input", update);
  update();
  demo.querySelector(".att-controls").hidden = false;
})();
