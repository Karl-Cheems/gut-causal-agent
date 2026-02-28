// --- LLM API 配置（在这里填你自己的信息） ---
// 说明：为了让大语言模型识别图片中的菜品原料、名称和特点，并生成24小时饮食报告，
// 这里使用 OpenAI 兼容的 /chat/completions 接口。
// 如果你用的是 getgoapi + Gemini，只要它兼容 OpenAI 风格，也可以直接填在这里。
// 示例（请替换为你自己的真实配置）：
// const API_BASE = 'https://api.getgoapi.com/v1';
// const API_KEY = 'sk-xxxx';
// const MODEL_NAME = 'gpt-4.1-mini' 或你的多模态模型名;
const API_BASE = 'https://api.getgoapi.com/v1';
const API_KEY = 'sk-LLiEuUdUJ4StBMxRQWV9JkgsDOVyRLDfP6volXm0WXkhKdeB';
const MODEL_NAME = 'gpt-5.2-2025-12-11';

// --- 数据模型 ---

/**
 * 摄入节点结构
 * id: string
 * time: number (ms)
 * tags: string[]
 * thumbUrl: string | null
 */
const state = {
  intakes: [],
  outcomes: [],
  // symptomId -> [{ intakeId, prob }]
  causalEdges: {},
  selectedIntakeId: null,
  // 当前肠道预警指数（0-10），默认 7.2，用于顶部仪表盘显示
  riskIndex: 7.2,
};

const STORAGE_KEYS = {
  intakes: 'gut_causal_intakes',
  outcomes: 'gut_causal_outcomes',
  edges: 'gut_causal_edges',
  riskIndex: 'gut_causal_risk_index',
};

// --- 工具函数 ---

function loadFromStorage() {
  try {
    const intakes = localStorage.getItem(STORAGE_KEYS.intakes);
    if (intakes) state.intakes = JSON.parse(intakes);
    const outcomes = localStorage.getItem(STORAGE_KEYS.outcomes);
    if (outcomes) state.outcomes = JSON.parse(outcomes);
    const edges = localStorage.getItem(STORAGE_KEYS.edges);
    if (edges) state.causalEdges = JSON.parse(edges);
    const risk = localStorage.getItem(STORAGE_KEYS.riskIndex);
    if (risk !== null && risk !== undefined && risk !== '') {
      const v = Number(risk);
      if (!isNaN(v)) state.riskIndex = v;
    }
  } catch (e) {
    console.warn('加载本地数据失败', e);
  }
}

function saveToStorage() {
  localStorage.setItem(STORAGE_KEYS.intakes, JSON.stringify(state.intakes));
  localStorage.setItem(STORAGE_KEYS.outcomes, JSON.stringify(state.outcomes));
  localStorage.setItem(STORAGE_KEYS.edges, JSON.stringify(state.causalEdges));
  if (typeof state.riskIndex === 'number' && !isNaN(state.riskIndex)) {
    localStorage.setItem(STORAGE_KEYS.riskIndex, String(state.riskIndex));
  }
}

function formatTime(ts) {
  const d = new Date(ts);
  const y = String(d.getFullYear());
  const m = String(d.getMonth() + 1).padStart(2, '0');
  const day = String(d.getDate()).padStart(2, '0');
  const hh = String(d.getHours()).padStart(2, '0');
  const mm = String(d.getMinutes()).padStart(2, '0');
  return `${y}-${m}-${day} ${hh}:${mm}`;
}

function generateId(prefix) {
  return `${prefix}_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 7)}`;
}

function computeLocalEffectProbability(intake, outcome) {
  // 简单可复现的伪随机：根据时间差计算一个 60%~95% 区间的概率，用于前端演示
  const dtHours = Math.max(0.1, (outcome.time - intake.time) / (1000 * 60 * 60));
  const base = 0.95 - Math.min(dtHours / 48, 0.7); // 时间越远概率越低
  const noise = ((intake.time % 97) / 97) * 0.08;
  const p = Math.max(0.6, Math.min(0.97, base + noise));
  return Math.round(p * 100);
}

function renderRiskIndex() {
  const el = document.getElementById('risk-score');
  if (!el) return;
  const v =
    typeof state.riskIndex === 'number' && !isNaN(state.riskIndex)
      ? state.riskIndex.toFixed(1)
      : '—';
  el.textContent = v;
}
function hasLLMConfig() {
  return Boolean(API_BASE && API_KEY && MODEL_NAME);
}

async function callLLM(messages) {
  if (!hasLLMConfig()) return null;
  try {
    const resp = await fetch(`${API_BASE.replace(/\/$/, '')}/chat/completions`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${API_KEY}`,
      },
      body: JSON.stringify({
        model: MODEL_NAME,
        messages,
        temperature: 0,
      }),
    });
    const rawText = await resp.text();

    // 尝试按 OpenAI 风格解析；如果不符合，就直接返回原始文本
    if (!resp.ok) {
      console.warn('LLM 请求失败', resp.status, rawText);
      return rawText || null;
    }

    try {
      const data = JSON.parse(rawText);
      const text = data.choices?.[0]?.message?.content?.trim();
      return text || rawText || null;
    } catch (e) {
      console.warn('解析 LLM JSON 失败，直接返回原始文本', e);
      return rawText || null;
    }
  } catch (e) {
    console.warn('LLM 请求异常', e);
    return null;
  }
}

// 识别单次摄入图片：菜品名称 / 原料 / 特点（辛辣、寒凉等），并补全标签
async function analyzeIntakeWithLLM(intake) {
  if (!hasLLMConfig() || !intake.thumbUrl) return;

  // OpenAI 兼容多模态：content 为 text + image_url（data URL）
  const messages = [
    {
      role: 'system',
      content:
        '你是一名只返回 JSON 的饮食分析引擎。给你一张菜品照片，请识别：菜品名称、主要原料、菜品特点（例如：辛辣、重油、高脂、寒凉、生冷、奶制品、海鲜等）。' +
        '返回严格的 JSON 对象，字段为：{"name": "...", "ingredients": ["...","..."], "traits": ["#辛辣","#重油"]}，不要输出任何多余文字。',
    },
    {
      role: 'user',
      content: [
        { type: 'text', text: '请根据这张图片识别菜品名称、主要原料和特点。' },
        { type: 'image_url', image_url: { url: intake.thumbUrl } },
      ],
    },
  ];

  const text = await callLLM(messages);
  if (!text) return;

  try {
    // 兼容两种返回：
    // 1）直接是 {"name":...} 结构
    // 2）外层是 {"filtered":...,"message":{"content":"{\"name\":...}"}} 这种 getgoapi 风格
    let payload = null;
    let outer = null;
    try {
      outer = JSON.parse(text);
    } catch {
      outer = null;
    }

    if (outer && outer.message && typeof outer.message.content === 'string') {
      // getgoapi: 内层 content 才是我们要的 JSON 字符串
      payload = JSON.parse(outer.message.content);
    } else if (outer && (outer.name || outer.ingredients || outer.traits)) {
      payload = outer;
    } else {
      // 退一步：假设 text 本身就是 {"name":...} 字符串
      payload = JSON.parse(text);
    }

    const name = String(payload.name || '').trim();
    const ingredients = Array.isArray(payload.ingredients) ? payload.ingredients : [];
    const traits = Array.isArray(payload.traits) ? payload.traits : [];

    const newTags = [];
    if (name) newTags.push(`#${name}`);
    ingredients.forEach((i) => {
      const s = String(i || '').trim();
      if (s) newTags.push(`#${s}`);
    });
    traits.forEach((t) => {
      const s = String(t || '').trim();
      if (s) newTags.push(s.startsWith('#') ? s : `#${s}`);
    });

    const uniq = Array.from(new Set([...(intake.tags || []), ...newTags]));
    intake.tags = uniq;
    intake.analysis = { name, ingredients, traits };
  } catch (e) {
    console.warn('解析摄入 LLM 返回失败', e, text);
  }
}

// 针对一次腹泻症状，生成过去24小时饮食报告与可能原因
async function analyzeOutcomeWindowWithLLM(outcome, relatedIntakes) {
  if (!hasLLMConfig() || !relatedIntakes.length) return;

  const summary = relatedIntakes.map((i) => {
    return {
      time: formatTime(i.time),
      tags: i.tags || [],
      name: i.analysis?.name || null,
      traits: i.analysis?.traits || null,
    };
  });

  const messages = [
    {
      role: 'system',
      content:
        '你是一名只返回 JSON 的肠道因果分析引擎。用户出现腹泻症状，你会拿到过去24小时的饮食摄入列表（含时间、标签、菜品名称和特点）。' +
        '请根据这些摄入，生成一份精炼的中文饮食报告，并分析可能导致腹泻的 1-3 个主要饮食因素（例如：高油高脂、辛辣刺激、乳糖不耐受相关奶制品、生冷食物、可疑变质食物等），' +
        '并给出一个 0-10 之间的一位小数风险指数 risk_index（数值越高表示当前肠道风险越高）。' +
        '只返回 JSON：{"diet_report": "...", "possible_causes": ["...","..."], "risk_index": 7.2}，不要输出解释性文字。',
    },
    {
      role: 'user',
      content: `现在给你这位用户在腹泻前24小时内的饮食摘要（JSON）如下：\n${JSON.stringify(
        summary,
      )}\n请按说明输出 JSON。`,
    },
  ];

  const text = await callLLM(messages);
  if (!text) return;

  try {
    // 同样兼容 getgoapi 外层包装
    let payload = null;
    let outer = null;
    try {
      outer = JSON.parse(text);
    } catch {
      outer = null;
    }

    if (outer && outer.message && typeof outer.message.content === 'string') {
      payload = JSON.parse(outer.message.content);
    } else {
      payload = outer || JSON.parse(text);
    }

    const dietReport = String(payload.diet_report || '').trim();
    const causesRaw = Array.isArray(payload.possible_causes) ? payload.possible_causes : [];
    const causes = causesRaw.map((c) => String(c || '').trim()).filter(Boolean);

    let riskIndex = Number(payload.risk_index);
    if (isNaN(riskIndex)) {
      riskIndex = state.riskIndex;
    } else {
      riskIndex = Math.max(0, Math.min(10, riskIndex));
      state.riskIndex = riskIndex;
    }

    outcome.analysis = { dietReport, causes, riskIndex };
  } catch (e) {
    console.warn('解析饮食报告 LLM 返回失败', e, text);
  }
}
function deleteNode(type, id) {
  const ok = window.confirm(type === 'intake' ? '确定删除这个摄入节点？相关因果连线也会一并删除。' : '确定删除这个症状锚点？其对应的因果评估也会一并删除。');
  if (!ok) return;

  if (type === 'intake') {
    state.intakes = state.intakes.filter((i) => i.id !== id);
    // 从所有症状的因果边中移除这个摄入
    Object.keys(state.causalEdges).forEach((outcomeId) => {
      const list = state.causalEdges[outcomeId] || [];
      const next = list.filter((edge) => edge.intakeId !== id);
      if (next.length) {
        state.causalEdges[outcomeId] = next;
      } else {
        delete state.causalEdges[outcomeId];
      }
    });
    if (state.selectedIntakeId === id) {
      closeCalibrationSheet();
    }
  } else if (type === 'outcome') {
    state.outcomes = state.outcomes.filter((o) => o.id !== id);
    delete state.causalEdges[id];
  }

  saveToStorage();
  renderTimeline();
}

// --- UI 渲染 ---

function renderTimeline() {
  const container = document.getElementById('timeline');
  if (!state.intakes.length && !state.outcomes.length) {
    container.innerHTML =
      '<div class="timeline-empty">暂无数据。使用底部按钮记录一次摄入或症状锚点。</div>';
    return;
  }

  const list = document.createElement('ul');
  list.className = 'timeline-list';

  const items = [];
  state.intakes.forEach((i) => items.push({ type: 'intake', ...i }));
  state.outcomes.forEach((o) => items.push({ type: 'outcome', ...o }));
  items.sort((a, b) => a.time - b.time);

  items.forEach((item) => {
    const li = document.createElement('li');
    li.className = 'timeline-node';

    const dot = document.createElement('div');
    dot.className = `timeline-dot ${item.type}`;
    dot.textContent = item.type === 'intake' ? 'T' : 'S';

    const card = document.createElement('div');
    card.className = 'timeline-card';

    const header = document.createElement('div');
    header.className = 'timeline-card-header';

    const titleWrap = document.createElement('div');
    const title = document.createElement('div');
    title.className = 'node-title';
    title.textContent = item.type === 'intake' ? '摄入变量' : '症状锚点';
    const time = document.createElement('div');
    time.className = 'node-time mono';
    time.textContent = formatTime(item.time);
    titleWrap.appendChild(title);
    titleWrap.appendChild(time);

    header.appendChild(titleWrap);

    const actions = document.createElement('div');
    actions.className = 'node-actions';

    if (item.type === 'intake') {
      const btnCal = document.createElement('button');
      btnCal.className = 'calibrate-button';
      btnCal.textContent = '✎ 校准';
      btnCal.addEventListener('click', () => openCalibrationSheet(item.id));
      actions.appendChild(btnCal);
    }

    const btnDel = document.createElement('button');
    btnDel.className = 'delete-node-button';
    btnDel.textContent = '🗑';
    btnDel.title = '删除节点';
    btnDel.addEventListener('click', () => deleteNode(item.type, item.id));
    actions.appendChild(btnDel);

    header.appendChild(actions);

    card.appendChild(header);

    if (item.type === 'intake' && item.thumbUrl) {
      const img = document.createElement('img');
      img.src = item.thumbUrl;
      img.alt = '摄入缩略图';
      img.className = 'thumbnail';
      card.appendChild(img);
    }

    const tags = item.tags || [];
    if (tags.length) {
      const row = document.createElement('div');
      row.className = 'tag-row';
      tags.forEach((t) => {
        const span = document.createElement('span');
        span.className = `tag mono ${item.type === 'intake' ? 'tag-intake' : 'tag-outcome'}`;
        span.textContent = t;
        row.appendChild(span);
      });
      card.appendChild(row);
    }

    if (item.type === 'outcome') {
      const edges = state.causalEdges[item.id] || [];
      if (edges.length) {
        const block = document.createElement('div');
        block.className = 'causal-block';
        const lbl = document.createElement('div');
        lbl.className = 'causal-title';
        lbl.textContent = '向前 24 小时局部效应评估';
        block.appendChild(lbl);

        edges.forEach((edge) => {
          const intake = state.intakes.find((x) => x.id === edge.intakeId);
          if (!intake) return;
          const row = document.createElement('div');
          row.className = 'causal-edge';

          const line = document.createElement('div');
          line.className = 'causal-line';

          const prob = document.createElement('div');
          prob.className = 'causal-prob mono';
          prob.textContent = `${edge.prob}%`;

          row.appendChild(line);
          row.appendChild(prob);
          block.appendChild(row);

          const ref = document.createElement('div');
          ref.className = 'causal-intake-ref mono';
          const mainTag = (intake.tags && intake.tags[0]) || '#摄入';
          ref.textContent = `${formatTime(intake.time)} · ${mainTag}`;
          block.appendChild(ref);
        });

        card.appendChild(block);
      }

      if (item.analysis && (item.analysis.dietReport || (item.analysis.causes || []).length)) {
        const analysisBlock = document.createElement('div');
        analysisBlock.className = 'analysis-block';

        if (item.analysis.dietReport) {
          const title = document.createElement('div');
          title.className = 'analysis-title';
          title.textContent = '过去 24 小时饮食报告';
          const text = document.createElement('div');
          text.className = 'analysis-text';
          text.textContent = item.analysis.dietReport;
          analysisBlock.appendChild(title);
          analysisBlock.appendChild(text);
        }

        const causes = item.analysis.causes || [];
        if (causes.length) {
          const title2 = document.createElement('div');
          title2.className = 'analysis-title';
          title2.textContent = '可能导致腹泻的饮食因素';
          analysisBlock.appendChild(title2);
          const list = document.createElement('ul');
          list.className = 'analysis-list';
          causes.forEach((c) => {
            const li2 = document.createElement('li');
            li2.textContent = c;
            list.appendChild(li2);
          });
          analysisBlock.appendChild(list);
        }

        card.appendChild(analysisBlock);
      }
    }

    li.appendChild(dot);
    li.appendChild(card);
    list.appendChild(li);
  });

  container.innerHTML = '';
  container.appendChild(list);
}

// --- 模态与面板 ---

function openIntakeSheet() {
  const sheet = document.getElementById('intake-sheet');
  sheet.classList.remove('hidden');
  sheet.setAttribute('aria-hidden', 'false');
}

function closeIntakeSheet() {
  const sheet = document.getElementById('intake-sheet');
  sheet.classList.add('hidden');
  sheet.setAttribute('aria-hidden', 'true');
}

function openCalibrationSheet(intakeId) {
  state.selectedIntakeId = intakeId;
  const intake = state.intakes.find((x) => x.id === intakeId);
  if (!intake) return;
  const sheet = document.getElementById('calibration-sheet');
  sheet.classList.remove('hidden');
  sheet.setAttribute('aria-hidden', 'false');

  const meta = document.getElementById('calibration-meta');
  meta.textContent = `ID=${intake.id.slice(-6)} · ${formatTime(intake.time)}`;

  renderCalibrationTags();
}

function closeCalibrationSheet() {
  state.selectedIntakeId = null;
  const sheet = document.getElementById('calibration-sheet');
  sheet.classList.add('hidden');
  sheet.setAttribute('aria-hidden', 'true');
}

function renderCalibrationTags() {
  const list = document.getElementById('tag-list');
  const intake = state.intakes.find((x) => x.id === state.selectedIntakeId);
  list.innerHTML = '';
  if (!intake) return;
  (intake.tags || []).forEach((tag, idx) => {
    const chip = document.createElement('span');
    chip.className = 'tag-chip mono';
    chip.textContent = tag;
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.textContent = '×';
    btn.addEventListener('click', () => {
      intake.tags.splice(idx, 1);
      saveToStorage();
      renderCalibrationTags();
      renderTimeline();
    });
    chip.appendChild(btn);
    list.appendChild(chip);
  });
}

// --- 事件：摄入记录 ---

function handleImageFile(file) {
  if (!file) return;
  let ts = Date.now();

  try {
    // 使用 exif.js 解析 EXIF 时间，若失败则退化为当前时间
    EXIF.getData(file, function () {
      const dateStr = EXIF.getTag(this, 'DateTimeOriginal') || EXIF.getTag(this, 'DateTime');
      if (dateStr && typeof dateStr === 'string') {
        // 格式一般为 "2024:01:02 12:34:56"
        const parts = dateStr.split(' ');
        if (parts.length === 2) {
          const [d, t] = parts;
          const [y, m, day] = d.split(':');
          const [hh, mm, ss] = t.split(':');
          const parsed = new Date(
            Number(y),
            Number(m) - 1,
            Number(day),
            Number(hh),
            Number(mm),
            Number(ss)
          );
          if (!isNaN(parsed.getTime())) {
            ts = parsed.getTime();
          }
        }
      }
      fileToThumbnail(file, ts);
    });
  } catch (e) {
    console.warn('读取 EXIF 失败，退化为当前时间', e);
    fileToThumbnail(file, ts);
  }
}

function fileToThumbnail(file, ts) {
  const reader = new FileReader();
  reader.onload = (ev) => {
    const thumbUrl = ev.target.result;
    const newIntake = {
      id: generateId('intake'),
      time: ts,
      thumbUrl,
      // 默认不再添加固定标签，完全交给后续 LLM 分析或手动校准
      tags: [],
    };
    state.intakes.push(newIntake);
    saveToStorage();
    renderTimeline();
    // 异步调用大模型识别这次摄入
    analyzeIntakeWithLLM(newIntake)
      .then(() => {
        saveToStorage();
        renderTimeline();
      })
      .catch((e) => console.warn('摄入识别失败', e));
    closeIntakeSheet();
  };
  reader.readAsDataURL(file);
}

function bindIntakeSheet() {
  document.getElementById('btn-intake').addEventListener('click', openIntakeSheet);
  document.querySelectorAll('[data-close-sheet="intake"]').forEach((el) => {
    el.addEventListener('click', closeIntakeSheet);
  });

  const cameraBtn = document.getElementById('intake-camera');
  const galleryBtn = document.getElementById('intake-gallery');
  const cameraInput = document.getElementById('file-camera');
  const galleryInput = document.getElementById('file-gallery');

  cameraBtn.addEventListener('click', () => {
    cameraInput.click();
  });
  galleryBtn.addEventListener('click', () => {
    galleryInput.click();
  });

  cameraInput.addEventListener('change', (e) => {
    handleImageFile(e.target.files[0]);
    cameraInput.value = '';
  });
  galleryInput.addEventListener('change', (e) => {
    handleImageFile(e.target.files[0]);
    galleryInput.value = '';
  });
}

// --- 事件：症状锚点与因果连线 ---

async function addOutcomeAndEvaluate() {
  const outcome = {
    id: generateId('outcome'),
    time: Date.now(),
    tags: ['#腹部不适', '#症状'],
  };
  state.outcomes.push(outcome);

  const windowStart = outcome.time - 24 * 60 * 60 * 1000;
  const relatedIntakes = state.intakes.filter((i) => i.time >= windowStart && i.time <= outcome.time);

  state.causalEdges[outcome.id] = relatedIntakes.map((i) => ({
    intakeId: i.id,
    prob: computeLocalEffectProbability(i, outcome),
  }));

  // 异步生成饮食报告和可能原因
  analyzeOutcomeWindowWithLLM(outcome, relatedIntakes)
    .then(() => {
      saveToStorage();
      renderTimeline();
      renderRiskIndex();
    })
    .catch((e) => console.warn('饮食报告生成失败', e));

  saveToStorage();
  renderTimeline();
}

function bindOutcomeButton() {
  document.getElementById('btn-outcome').addEventListener('click', addOutcomeAndEvaluate);
}

// --- 事件：校准面板 ---

function bindCalibrationSheet() {
  document.querySelectorAll('[data-close-sheet="calibration"]').forEach((el) => {
    el.addEventListener('click', closeCalibrationSheet);
  });

  const tagInput = document.getElementById('tag-input');
  const addBtn = document.getElementById('btn-add-tag');

  function addTagFromInput() {
    const raw = tagInput.value.trim();
    if (!raw) return;
    const intake = state.intakes.find((x) => x.id === state.selectedIntakeId);
    if (!intake) return;
    if (!intake.tags) intake.tags = [];
    intake.tags.push(raw.startsWith('#') ? raw : `#${raw}`);
    tagInput.value = '';
    saveToStorage();
    renderCalibrationTags();
    renderTimeline();
  }

  tagInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') {
      e.preventDefault();
      addTagFromInput();
    }
  });

  addBtn.addEventListener('click', () => {
    addTagFromInput();
  });
}

// --- 初始化 ---

function initDemoDataIfEmpty() {
  if (state.intakes.length || state.outcomes.length) return;
  const now = Date.now();
  const t1 = now - 6 * 60 * 60 * 1000;
  const t2 = now - 3 * 60 * 60 * 1000;
  state.intakes = [
    {
      id: generateId('intake'),
      time: t1,
      thumbUrl: null,
      tags: ['#重油', '#高脂', '#晚餐'],
    },
    {
      id: generateId('intake'),
      time: t2,
      thumbUrl: null,
      tags: ['#生冷', '#奶制品'],
    },
  ];
  const outcome = {
    id: generateId('outcome'),
    time: now - 60 * 60 * 1000,
    tags: ['#腹泻', '#痉挛'],
  };
  state.outcomes = [outcome];
  state.causalEdges[outcome.id] = state.intakes.map((i) => ({
    intakeId: i.id,
    prob: computeLocalEffectProbability(i, outcome),
  }));
}

window.addEventListener('DOMContentLoaded', () => {
  loadFromStorage();
  initDemoDataIfEmpty();
  renderTimeline();
  renderRiskIndex();

  bindIntakeSheet();
  bindOutcomeButton();
  bindCalibrationSheet();
});


