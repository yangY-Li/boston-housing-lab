'use strict';

const get = id => document.getElementById(id);
const names = ['人均犯罪率', '低密度住宅用地', '非零售用地', '毗邻查尔斯河', '氮氧化物浓度', '平均房间数', '老旧住房占比', '到就业中心的距离', '公路可达性', '房产税率', '师生比（每位教师的学生数）', '低社会经济地位人口占比'];
const codes = ['CRIM', 'ZN', 'INDUS', 'CHAS', 'NOX', 'RM', 'AGE', 'DIS', 'RAD', 'TAX', 'PTRATIO', 'LSTAT'];
const primary = [5, 4, 10, 7];
const percent = new Set([1, 2, 6, 11]);
const integer = new Set([3, 8, 9]);
const nformat = new Intl.NumberFormat('zh-CN', { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const compact = new Intl.NumberFormat('zh-CN', { maximumFractionDigits: 3 });
const fmt = value => nformat.format(Math.abs(value) < 0.0001 ? 0 : value);
const layerLabels = ['标准化输入', '第一隐藏层', '第二隐藏层', '预测输出'];
const sampleSelect = get('sample');
const state = { sample: 1, inputs: [], selection: [1, 0], epoch: experiment.bestEpoch, page: 0 };
const sliders = [];
const nodeButtons = [];
const networkFrame = get('network-frame');
const connectionCanvas = get('connections');
const trainingCanvas = get('history-chart');
const heroCanvas = get('hero-network');
const hasHover = matchMedia('(hover: hover)').matches;

for (const sample of experiment.samples) {
  sampleSelect.add(new Option(`样本 ${sample.test_row} · 实际 ${fmt(sample.actual)} 千美元`, sample.test_row - 1));
}

function makeSlider(index, place) {
  const container = document.createElement('div');
  container.className = 'slider';
  const label = document.createElement('label');
  label.htmlFor = `feature-${index}`;
  label.append(names[index]);
  const value = document.createElement('output');
  value.htmlFor = label.htmlFor;
  label.append(value);
  const slider = document.createElement('input');
  slider.type = 'range';
  slider.id = label.htmlFor;
  slider.min = experiment.bounds[index][0];
  slider.max = experiment.bounds[index][1];
  slider.step = integer.has(index) ? '1' : 'any';
  slider.addEventListener('input', () => {
    state.inputs[index] = Number(slider.value);
    renderModel();
  });
  sliders[index] = { slider, value };
  container.append(label, slider);
  place.append(container);
}
for (const index of primary) makeSlider(index, get('sliders'));
names.forEach((_, index) => {
  if (!primary.includes(index)) makeSlider(index, get('other-sliders'));
});

function makeNodes() {
  const counts = [12, 32, 16, 1];
  const columns = [2, 4, 3, 1];
  counts.forEach((count, layer) => {
    const column = document.createElement('section');
    column.className = 'layer';
    const title = document.createElement('div');
    title.className = 'layer-name';
    title.textContent = layerLabels[layer];
    const countLabel = document.createElement('b');
    countLabel.textContent = count;
    title.append(countLabel);
    const nodes = document.createElement('div');
    nodes.className = 'nodes';
    nodes.style.setProperty('--cols', columns[layer]);
    nodeButtons[layer] = Array.from({ length: count }, (_, neuron) => {
      const node = document.createElement('button');
      node.className = 'node';
      node.type = 'button';
      node.textContent = layer === 3 ? 'ŷ' : neuron + 1;
      const name = layer === 0 ? names[neuron] : layer === 3 ? '预测房价' : `${layerLabels[layer]}神经元 ${neuron + 1}`;
      node.title = name;
      node.addEventListener('click', () => {
        state.selection = [layer, neuron];
        renderModel();
      });
      nodes.append(node);
      return node;
    });
    column.append(title, nodes);
    get('layers').append(column);
  });
}
makeNodes();

function loadSample(index) {
  state.sample = index;
  sampleSelect.value = String(index);
  state.inputs = experiment.samples[index].inputs.slice();
  sliders.forEach(({ slider }, i) => { slider.value = state.inputs[i]; });
  renderModel();
}

function nodeExplanation(result) {
  const [layer, neuron] = state.selection;
  const value = result.levels[layer][neuron];
  if (layer === 0) {
    return `<b>${names[neuron]}（${codes[neuron]}）</b><br>把当前值 ${compact.format(state.inputs[neuron])} 减去训练集均值，再除以训练集标准差，得到 <span>${fmt(value)}</span>。`;
  }
  const contribution = result.sums[layer - 1][neuron];
  if (layer === 3) {
    return `<b>预测房价</b><br>把第二隐藏层的 16 个输出各自乘以对应权重，再加偏置，得到 <span>${fmt(value)} 千美元</span>。`;
  }
  const preceding = result.levels[layer - 1].length;
  const explanation = contribution > 0 ? '保留这个正数' : '将输出变为 0';
  return `<b>${layerLabels[layer]} · 神经元 ${neuron + 1}</b><br>前一层的 ${preceding} 个值乘权重再加偏置，得到 ${fmt(contribution)}。ReLU ${explanation}，输出为 <span>${fmt(value)}</span>。`;
}

function refreshActivity(layer, key) {
  const count = layer.filter(value => value > 0).length;
  get(key).value = count;
  get(key + '-label').textContent = `${count} / ${layer.length}`;
}

function renderModel() {
  const example = experiment.samples[state.sample];
  const result = modelForward(state.inputs, experiment);
  sliders.forEach(({ value }, i) => {
    value.textContent = compact.format(state.inputs[i]) + (percent.has(i) ? '%' : '');
  });
  get('prediction').textContent = fmt(result.price);
  get('actual').textContent = fmt(example.actual);
  get('original-prediction').textContent = fmt(example.mlp);
  const changed = state.inputs.some((value, i) => value !== example.inputs[i]);
  const difference = changed ? result.price - example.mlp : result.price - example.actual;
  get('difference').textContent = changed
    ? `较原预测 ${difference >= 0 ? '+' : '−'}${fmt(Math.abs(difference))} 千美元`
    : `较真实房价 ${difference >= 0 ? '+' : '−'}${fmt(Math.abs(difference))} 千美元`;
  get('scenario').textContent = changed ? '滑块改变了输入。真实房价仍是原样本的记录。' : '当前使用真实样本的原始输入。';
  refreshActivity(result.levels[1], 'hidden-one');
  refreshActivity(result.levels[2], 'hidden-two');
  get('node-detail').innerHTML = nodeExplanation(result);
  nodeButtons.forEach((buttons, layer) => buttons.forEach((node, i) => {
    const value = result.levels[layer][i];
    const selected = state.selection[0] === layer && state.selection[1] === i;
    const active = layer === 0 || layer === 3 || value > 0;
    node.dataset.active = active;
    node.dataset.selected = selected;
    node.setAttribute('aria-pressed', selected);
    node.setAttribute('aria-label', `${node.title}，当前值 ${fmt(value)}`);
    if (layer === 1 || layer === 2) node.style.opacity = active || selected ? '1' : '.57';
  }));
  drawConnections(result);
}

function prepare(canvas) {
  const w = canvas.clientWidth;
  const h = canvas.clientHeight;
  const ratio = Math.min(2, devicePixelRatio || 1);
  canvas.width = Math.max(1, Math.round(w * ratio));
  canvas.height = Math.max(1, Math.round(h * ratio));
  const context = canvas.getContext('2d');
  context.scale(ratio, ratio);
  return { context, w, h };
}

function line(ctx, a, b, color, width = 1) {
  ctx.beginPath();
  ctx.moveTo(a.x, a.y);
  ctx.lineTo(b.x, b.y);
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.stroke();
}

function drawConnections(result) {
  const { context: ctx } = prepare(connectionCanvas);
  const frame = networkFrame.getBoundingClientRect();
  const points = nodeButtons.map(buttons => buttons.map(button => {
    const box = button.getBoundingClientRect();
    return { x: box.left + box.width / 2 - frame.left, y: box.top + box.height / 2 - frame.top };
  }));
  const [selectedLayer, selectedNode] = state.selection;
  for (let layer = 0; layer < 3; layer += 1) {
    const weights = experiment.weights[layer * 2];
    points[layer + 1].forEach((target, j) => {
      const top = points[layer].map((point, i) => ({ point, i, weight: weights[i][j] }))
        .sort((a, b) => Math.abs(b.weight) - Math.abs(a.weight)).slice(0, 3);
      for (const item of top) {
        const active = (layer === 0 || result.levels[layer][item.i] > 0)
          && (layer === 2 || result.levels[layer + 1][j] > 0);
        const color = active ? '#70e7c12a' : '#7895b218';
        line(ctx, item.point, target, color, active ? 1 : .65);
      }
    });
    if (selectedLayer === layer + 1) {
      const top = points[layer].map((point, i) => ({ point, weight: weights[i][selectedNode] }))
        .sort((a, b) => Math.abs(b.weight) - Math.abs(a.weight)).slice(0, 5);
      for (const item of top) {
        line(ctx, item.point, points[layer + 1][selectedNode], item.weight >= 0 ? '#70e7c1b0' : '#ffc784a8', 1.3);
      }
    }
  }
}

function drawHero() {
  const { context: ctx, w, h } = prepare(heroCanvas);
  const nodes = [6, 11, 8, 1].map((count, layer) => Array.from({ length: count }, (_, index) => ({
    x: w * (.125 + .25 * layer),
    y: h / 2 + (index - (count - 1) / 2) * Math.min(17, h / 12),
    glow: layer === 3 || (index + layer * 2) % 4 !== 1,
  })));
  nodes.slice(0, -1).forEach((column, layer) => column.forEach((point, i) => {
    nodes[layer + 1].forEach((next, j) => {
      const bright = point.glow && next.glow && (i * 3 + j) % 4 === 0;
      line(ctx, point, next, bright ? '#70e7c181' : '#629baf32', bright ? 1.3 : .7);
    });
  }));
  nodes.forEach((column, layer) => column.forEach(point => {
    if (point.glow) {
      ctx.beginPath();
      ctx.fillStyle = '#70e7c12c';
      ctx.arc(point.x, point.y, layer === 3 ? 16 : 8, 0, 2 * Math.PI);
      ctx.fill();
    }
    ctx.beginPath();
    ctx.fillStyle = point.glow ? '#83ebcf' : '#42627a';
    ctx.arc(point.x, point.y, layer === 3 ? 7 : 3.3, 0, 2 * Math.PI);
    ctx.fill();
  }));
}

function drawTraining() {
  const { context: ctx, w, h } = prepare(trainingCanvas);
  const left = 34, right = w - 16, top = 15, bottom = h - 28;
  const count = experiment.history.length;
  const x = epoch => left + (epoch - 1) / (count - 1) * (right - left);
  const y = value => bottom - value / 25 * (bottom - top);
  ctx.font = '12px Segoe UI, sans-serif';
  ctx.fillStyle = '#a6b6c9';
  ctx.textAlign = 'right';
  for (let value = 0; value <= 25; value += 5) {
    line(ctx, { x: left, y: y(value) }, { x: right, y: y(value) }, '#27384d');
    ctx.fillText(value, left - 7, y(value) + 4);
  }
  ctx.textAlign = 'center';
  for (const epoch of [1, 20, 40, 60, 80, 100, count]) {
    if (w < 440 && epoch === 100) continue;
    ctx.fillText(epoch, x(epoch), h - 7);
  }
  const best = x(experiment.bestEpoch);
  ctx.setLineDash([4, 5]);
  line(ctx, { x: best, y: top }, { x: best, y: bottom }, '#ffc7849a');
  ctx.setLineDash([]);
  for (const [key, color] of [[1, '#70e7c1'], [2, '#ffc784']]) {
    ctx.beginPath();
    experiment.history.forEach((entry, i) => {
      if (i === 0) ctx.moveTo(x(entry[0]), y(entry[key]));
      else ctx.lineTo(x(entry[0]), y(entry[key]));
    });
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.1;
    ctx.stroke();
    const active = experiment.history[state.epoch - 1];
    ctx.beginPath();
    ctx.arc(x(state.epoch), y(active[key]), 4.6, 0, 2 * Math.PI);
    ctx.fillStyle = color;
    ctx.fill();
  }
}

function setEpoch(epoch) {
  state.epoch = Math.max(1, Math.min(experiment.history.length, epoch));
  const record = experiment.history[state.epoch - 1];
  get('epoch').value = state.epoch;
  get('epoch-value').textContent = state.epoch;
  get('current-epoch').textContent = state.epoch;
  get('train-mae').textContent = fmt(record[1]);
  get('val-mae').textContent = fmt(record[2]);
  drawTraining();
}
get('epoch').addEventListener('input', event => setEpoch(Number(event.target.value)));
get('best-epoch').addEventListener('click', () => setEpoch(experiment.bestEpoch));
if (hasHover) {
  trainingCanvas.addEventListener('pointermove', event => {
    const box = trainingCanvas.getBoundingClientRect();
    const fraction = (event.clientX - box.left - 34) / (box.width - 50);
    setEpoch(Math.round(fraction * (experiment.history.length - 1)) + 1);
  });
}

const modelNames = { mean: '均价基线', linear: '线性回归', mlp: '神经网络' };
for (const [key, label] of Object.entries(modelNames)) {
  const score = experiment.scores[key];
  const card = document.createElement('div');
  card.className = 'panel scorecard' + (key === 'mlp' ? ' emphasis' : '');
  card.innerHTML = `<h3>${label}</h3><p class="score">${score.mae.toFixed(3)}</p><p class="small muted">MAE（千美元） · RMSE ${score.rmse.toFixed(3)}</p>`;
  get('scorecards').append(card);
}

function renderTable() {
  const records = experiment.samples.slice();
  if (get('sort').value === 'error') records.sort(
    (a, b) => Math.abs(b.mlp - b.actual) - Math.abs(a.mlp - a.actual),
  );
  const perPage = 10;
  const start = state.page * perPage;
  const group = records.slice(start, start + perPage);
  const body = get('table-body');
  body.innerHTML = group.map(sample => `<tr>
    <td><button type="button" class="sample-link" data-row="${sample.test_row}" aria-label="载入样本 ${sample.test_row}">${sample.test_row}</button></td>
    <td>${fmt(sample.actual)}</td><td>${fmt(sample.mean_baseline)}</td><td>${fmt(sample.linear)}</td><td>${fmt(sample.mlp)}</td><td>${fmt(Math.abs(sample.mlp - sample.actual))}</td></tr>`).join('');
  get('page-label').textContent = `${start + 1}–${start + group.length} / ${records.length} 条`;
  get('prev').disabled = state.page === 0;
  get('next').disabled = start + perPage >= records.length;
}
get('table-body').addEventListener('click', event => {
  const button = event.target.closest('[data-row]');
  if (!button) return;
  loadSample(Number(button.dataset.row) - 1);
  get('network').scrollIntoView();
  sampleSelect.focus({ preventScroll: true });
});
get('prev').addEventListener('click', () => { state.page -= 1; renderTable(); });
get('next').addEventListener('click', () => { state.page += 1; renderTable(); });
get('sort').addEventListener('change', () => { state.page = 0; renderTable(); });

sampleSelect.addEventListener('change', () => loadSample(Number(sampleSelect.value)));
get('reset').addEventListener('click', () => loadSample(state.sample));
loadSample(state.sample);
renderTable();
setEpoch(state.epoch);
drawHero();
new ResizeObserver(drawHero).observe(heroCanvas);
new ResizeObserver(drawTraining).observe(trainingCanvas);
new ResizeObserver(() => drawConnections(modelForward(state.inputs, experiment))).observe(networkFrame);
