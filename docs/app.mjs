import { prepareModel, analyze } from "./detector.mjs";

const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)");
const $ = (id) => document.getElementById(id);
const escapeHtml = (text) =>
  String(text).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const percent = (value) => `${Math.round(value * 100)}%`;

// ---------- curvas: as mesmas dos tokens CSS (--ease-out, --ease-in-out) ----------
function cubicBezier(x1, y1, x2, y2) {
  const coord = (t, a, b) => 3 * a * t * (1 - t) ** 2 + 3 * b * t ** 2 * (1 - t) + t ** 3;
  const slope = (t, a, b) => 3 * a * (1 - t) ** 2 + 6 * (b - a) * t * (1 - t) + 3 * (1 - b) * t ** 2;
  return (x) => {
    let t = x;
    for (let i = 0; i < 8; i += 1) {
      const d = slope(t, x1, x2);
      if (Math.abs(d) < 1e-6) break;
      t -= (coord(t, x1, x2) - x) / d;
    }
    return coord(Math.min(1, Math.max(0, t)), y1, y2);
  };
}
const easeOut = cubicBezier(0.23, 1, 0.32, 1);
const easeInOut = cubicBezier(0.77, 0, 0.175, 1);
const lerp = (a, b, t) => a + (b - a) * t;

// ---------- cena do lago ----------
const PIVOT = [70, 215];
const TIP = [288, 4];
const WATER = 200;
const LAND_X = 560;
const depthOf = (score) => 210 + score * 180; // 0% a 100% de profundidade; 60% cai na linha pontilhada
const scene = {
  angle: 0, bobber: [0, 0], hook: [0, 0], sag: 18,
  fish: { on: 0, swim: 0, tilt: 0 }, fishEl: $("fish"),
  rod: $("rod"), bobberEl: $("bobber"), hookEl: $("hook"),
  air: $("line-air"), water: $("line-water"), ripple: $("ripple"),
  marker: $("marker"), markerTick: $("marker-tick"), markerText: $("marker-text"),
};

function tipAt(angle) {
  const r = (angle * Math.PI) / 180;
  const dx = TIP[0] - PIVOT[0];
  const dy = TIP[1] - PIVOT[1];
  return [PIVOT[0] + dx * Math.cos(r) - dy * Math.sin(r), PIVOT[1] + dx * Math.sin(r) + dy * Math.cos(r)];
}
const hangingBobber = (angle) => { const [x, y] = tipAt(angle); return [x, y + 78]; };

function draw() {
  const [tx, ty] = tipAt(scene.angle);
  const [bx, by] = scene.bobber;
  const [hx, hy] = scene.hook;
  scene.rod.setAttribute("transform", `rotate(${scene.angle} ${PIVOT[0]} ${PIVOT[1]})`);
  scene.bobberEl.setAttribute("transform", `translate(${bx} ${by})`);
  scene.hookEl.setAttribute("transform", `translate(${hx} ${hy})`);
  // A boca do peixe fica na ponta do anzol (-12, 6 no desenho do anzol).
  const { on, swim, tilt } = scene.fish;
  scene.fishEl.setAttribute("transform", `translate(${hx - 12} ${hy + 6}) rotate(${tilt}) translate(${swim} 0)`);
  scene.fishEl.setAttribute("opacity", on);
  const mx = (tx + bx) / 2;
  const my = (ty + by - 26) / 2 + scene.sag;
  scene.air.setAttribute("d", `M${tx} ${ty} Q${mx} ${my} ${bx} ${by - 26}`);
  scene.water.setAttribute("d", `M${bx} ${by + 14} L${hx} ${hy - 10}`);
}

function rest() {
  scene.angle = 0;
  scene.sag = 18;
  scene.fish = { on: 0, swim: 0, tilt: 0 };
  scene.bobber = hangingBobber(0);
  scene.hook = [scene.bobber[0] + 6, scene.bobber[1] + 30];
  draw();
}

let run = 0;
function tween(duration, ease, step) {
  const id = run;
  return new Promise((resolve) => {
    const start = performance.now();
    const frame = (now) => {
      if (id !== run) return resolve(false);
      const p = Math.min(1, (now - start) / duration);
      step(ease(p), p);
      draw();
      if (p < 1) requestAnimationFrame(frame); else resolve(true);
    };
    requestAnimationFrame(frame);
  });
}
const wait = (ms) => { const id = run; return new Promise((r) => setTimeout(() => r(id === run), ms)); };

function showMarker(score) {
  const y = depthOf(score);
  scene.markerTick.setAttribute("y1", y);
  scene.markerTick.setAttribute("y2", y);
  scene.markerText.setAttribute("x", 732);
  scene.markerText.setAttribute("y", y < 250 ? y + 26 : y - 10); // perto do topo, desce para não cobrir o rótulo 0%
  scene.markerText.textContent = `score ${percent(score)}`;
  scene.marker.classList.add("on");
}

async function castSequence(output) {
  run += 1;
  scene.marker.classList.remove("on");
  scene.fish = { on: 0, swim: 0, tilt: 0 };
  const depth = output.known ? WATER + 18 : depthOf(output.score);
  const bite = output.phishing;
  const finalBobber = [LAND_X, WATER];
  const finalHook = [LAND_X + 6, depth];

  if (reduceMotion.matches) {
    scene.angle = 6; scene.sag = 40; scene.bobber = bite ? [LAND_X, WATER + 12] : finalBobber; scene.hook = finalHook;
    if (bite) scene.fish = { on: 1, swim: 0, tilt: 0 };
    draw();
    if (!output.known) showMarker(output.score);
    return true;
  }

  // 1. recua a vara
  const from = [...scene.bobber];
  if (!(await tween(220, easeInOut, (t) => {
    scene.angle = lerp(0, -14, t);
    scene.bobber = hangingBobber(scene.angle).map((v, i) => lerp(from[i], v, t));
    scene.hook = [scene.bobber[0] + 6, scene.bobber[1] + 30];
  }))) return false;

  // 2. arremessa: a vara vai à frente e a boia faz um arco até a água
  const launch = [...scene.bobber];
  if (!(await tween(640, (p) => p, (_, p) => {
    scene.angle = lerp(-14, 8, easeOut(Math.min(1, p * 1.6)));
    const x = lerp(launch[0], finalBobber[0], easeOut(p));
    const arc = -170 * 4 * p * (1 - p);
    scene.bobber = [x, lerp(launch[1], finalBobber[1], p) + arc];
    scene.hook = [scene.bobber[0] + 6, scene.bobber[1] + 30 - 20 * p];
    scene.sag = lerp(18, 46, p);
  }))) return false;

  // 3. respingo
  scene.ripple.setAttribute("cx", LAND_X);
  scene.ripple.setAttribute("cy", WATER + 6);
  scene.ripple.animate(
    [{ opacity: 0.9, transform: "scale(0.5)" }, { opacity: 0, transform: "scale(1.9)" }],
    { duration: 700, easing: "cubic-bezier(0.23, 1, 0.32, 1)" },
  );

  // 4. o anzol afunda até a profundidade do score
  const hookStart = [...scene.hook];
  if (!(await tween(900, easeOut, (t) => {
    scene.hook = [lerp(hookStart[0], finalHook[0], t), lerp(hookStart[1], finalHook[1], t)];
    scene.bobber = [LAND_X, WATER + Math.sin(t * Math.PI * 2) * 4 * (1 - t)];
  }))) return false;
  if (!output.known) showMarker(output.score);

  // 5. passou do limiar: um peixe vem da esquerda, morde, e a boia mergulha duas vezes
  if (bite) {
    if (!(await tween(380, easeOut, (t) => {
      scene.fish = { on: Math.min(1, t * 2), swim: lerp(-90, 0, t), tilt: 0 };
    }))) return false;
    if (!(await tween(700, (p) => p, (_, p) => {
      scene.bobber = [LAND_X, WATER + Math.abs(Math.sin(p * Math.PI * 2)) * 16];
      scene.fish.tilt = Math.sin(p * Math.PI * 6) * 14 * (1 - p * 0.5);
    }))) return false;
  }
  if (!(await wait(450))) return false;

  // 6. recolhe a linha trazendo o resultado
  const back = [...scene.bobber];
  const hookBack = [...scene.hook];
  return tween(700, easeInOut, (t) => {
    scene.angle = lerp(8, 0, t);
    const target = hangingBobber(scene.angle);
    scene.bobber = [lerp(back[0], target[0], t), lerp(back[1], target[1], t) - 60 * Math.sin(t * Math.PI)];
    scene.hook = [lerp(hookBack[0], target[0] + 6, t), lerp(hookBack[1], target[1] + 30, t)];
    scene.sag = lerp(46, 18, t);
    // fisgado, o peixe sai da água pendurado pela boca e balança até parar
    if (bite) scene.fish.tilt = lerp(0, -90, t) + Math.sin(t * Math.PI * 3) * 18 * (1 - t);
  });
}

function shakeRod() {
  run += 1;
  rest();
  if (reduceMotion.matches) return;
  // Recusa da entrada: a vara treme sem lançar.
  tween(320, (p) => p, (_, p) => {
    scene.angle = Math.sin(p * Math.PI * 3) * 3 * (1 - p);
    scene.bobber = hangingBobber(scene.angle);
    scene.hook = [scene.bobber[0] + 6, scene.bobber[1] + 30];
  });
}

// ---------- resultado ----------
const result = $("result");
function renderResult(output) {
  let kind;
  let html;
  if (output.error) {
    kind = "error";
    html = `<h3>A linha enroscou</h3><p>${escapeHtml(output.error)}</p>`;
  } else if (output.known) {
    kind = "known";
    html = `<h3>Águas conhecidas</h3>
      <p class="domain">Domínio: <code>${escapeHtml(output.domain)}</code></p>
      <p>Está entre os 10 mil domínios mais acessados do mundo (lista Tranco). Confira se o endereço é exatamente o esperado: golpes imitam estes nomes trocando uma letra.</p>`;
  } else {
    kind = output.phishing ? "phishing" : "legit";
    const grams = output.contributions.slice(0, 8).map((item) =>
      `<span class="gram ${item.contribution > 0 ? "up" : "down"}">${escapeHtml(item.ngram.replace(/ /g, "·"))}</span>`).join("");
    html = `<h3>${output.phishing ? "Fisgou: possível phishing" : "Água limpa: provavelmente legítimo"}</h3>
      <p class="domain">Domínio: <code>${escapeHtml(output.domain)}</code> · score ${percent(output.score)} (limiar ${percent(model.threshold)})</p>
      <p class="muted">Pedaços que mais pesaram (laranja puxa para golpe, cinza para legítimo; · marca início ou fim):</p>
      <div class="grams">${grams}</div>`;
  }
  result.dataset.kind = kind;
  result.innerHTML = html;
  result.classList.remove("result-enter");
  void result.offsetWidth; // reinicia a entrada a cada nova pesca
  result.classList.add("result-enter");
  result.removeAttribute("aria-busy");
}

// ---------- formulário ----------
let model;
const form = $("form");
const input = $("url");
const submit = $("submit");

async function handle(value) {
  let output;
  try {
    output = analyze(model, value);
  } catch (error) {
    shakeRod();
    renderResult({ error: error.message });
    return;
  }
  const stage = $("scene").getBoundingClientRect();
  if (stage.top < 0 || stage.bottom > innerHeight) {
    $("scene").scrollIntoView({ block: "center", behavior: reduceMotion.matches ? "auto" : "smooth" });
  }
  result.setAttribute("aria-busy", "true");
  result.dataset.kind = "idle";
  result.innerHTML = "<h3>Linha na água…</h3>";
  const finished = await castSequence(output);
  if (finished) renderResult(output);
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  if (model) handle(input.value);
});

for (const example of ["caixa-fgts-saque.online", "appleid-verify-login.com", "ifsc.edu.br",
  "https://www.wikipedia.org/wiki/Phishing", "paypal.com.secure-login.xyz"]) {
  const chip = document.createElement("button");
  chip.type = "button";
  chip.textContent = example;
  chip.addEventListener("click", () => { input.value = example; form.requestSubmit(); });
  $("examples").append(chip);
}

// ---------- diagrama "muitos em um" ----------
function drawFlow() {
  const svg = $("flow");
  const ns = "http://www.w3.org/2000/svg";
  let seed = 7;
  const random = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
  const size = 12;
  const total = 144;
  for (let i = 0; i < total; i += 1) {
    const zone = i % 3;
    let x;
    let y;
    let fill;
    if (zone === 0) { // letras soltas da URL
      x = 10 + random() * 360; y = 20 + random() * 220; fill = random() > 0.5 ? "#3a4049" : "#4d545e";
    } else if (zone === 1) { // o domínio comprimido numa fita
      const k = Math.floor(i / 3);
      x = 420 + (k % 24) * 15; y = 112 + Math.floor((k / 24) % 3) * 15; fill = "#a9afb7";
    } else { // n-gramas ordenados que viram o score
      const k = Math.floor(i / 3);
      x = 830 + (k % 12) * 30; y = 40 + Math.floor(k / 12) * 48; fill = "#dae436";
    }
    const rect = document.createElementNS(ns, "rect");
    Object.entries({ x, y, width: size, height: size, fill }).forEach(([k, v]) => rect.setAttribute(k, v));
    svg.append(rect);
  }
}

// ---------- entradas ----------
function reveals() {
  const items = document.querySelectorAll(".reveal");
  if (!("IntersectionObserver" in window)) { items.forEach((el) => el.classList.add("in")); return; }
  const observer = new IntersectionObserver((entries) => {
    for (const entry of entries) {
      if (entry.isIntersecting) { entry.target.classList.add("in"); observer.unobserve(entry.target); }
    }
  }, { rootMargin: "0px 0px -10% 0px" });
  items.forEach((el) => observer.observe(el));
}

rest();
drawFlow();
reveals();
requestAnimationFrame(() => document.querySelector(".hero").classList.add("ready"));

try {
  const response = await fetch("./model.json");
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  model = prepareModel(await response.json());
  submit.disabled = false;
  submit.textContent = "Lançar";
} catch (error) {
  submit.textContent = "Indisponível";
  renderResult({ error: `Não foi possível carregar o modelo (${error.message}).` });
}
