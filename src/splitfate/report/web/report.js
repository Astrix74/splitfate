// 演示从阅读页取材。脚本只管理显示、翻页和焦点，不生成结论或更改数值。
"use strict";

const root = document.documentElement;
const dialog = document.querySelector("dialog");
const stage = document.getElementById("stage");
const previous = document.getElementById("prev");
const next = document.getElementById("next");
const full = document.getElementById("full");
const overview = document.getElementById("overview");
const counter = document.getElementById("position");
const questions = [...document.querySelectorAll("main .question")];
const zh = root.lang === "zh";
const tip = document.createElement("div");
tip.className = "tip";
tip.hidden = true;
let pages = [];
let index = 0;
let originalY = 0;
let selected = null;
let enteredFull = false;

// 指针和焦点共用一个提示框。用纯文本显示原名，不能把输入作为选择器或 HTML。
function highlight(target, event) {
  const item = target?.closest("[data-entry], [data-tip]");
  if (item === selected && (event || !item)) return;
  selected = item;
  document.querySelectorAll(".active").forEach(node => node.classList.remove("active"));
  tip.hidden = true;
  if (!item) return;
  const name = item.dataset.entry;
  if (name !== undefined) {
    for (const node of document.querySelectorAll("[data-entry]")) {
      if (node.dataset.entry === name) node.classList.add("active");
    }
  }
  const text = item.dataset.tip || (item.scrollWidth > item.clientWidth ? name : "");
  if (!text) return;
  (dialog.open ? dialog : document.body).append(tip);
  tip.textContent = text;
  tip.hidden = false;
  const rect = item.getBoundingClientRect();
  // 总览提示避开当前行。多条长提醒放不下时保留首条并引导读者查看题内全文。
  const row = item.matches("nav a");
  const x = row ? rect.left : event?.clientX ?? rect.left;
  let y = row ? rect.bottom : event?.clientY ?? rect.bottom;
  const above = row ? rect.top : event?.clientY ?? rect.top;
  if (row && text.includes("\n") && tip.offsetHeight + 22 > Math.max(above, innerHeight - y)) {
    const lines = text.split("\n");
    const count = lines.length - 1;
    tip.textContent = lines[0] + "\n" + (zh
      ? `另有 ${count} 条提醒，进入本题可查看全部。`
      : `Open this question to see ${count} more ${count === 1 ? "note" : "notes"}.`);
  }
  if (row) {
    const bottom = item.parentElement.getBoundingClientRect().bottom;
    const limit = dialog.open ? stage.getBoundingClientRect().bottom : innerHeight;
    if (bottom + tip.offsetHeight + 22 < limit) y = bottom;
  }
  tip.style.left = Math.max(6, Math.min(x + 12, innerWidth - tip.offsetWidth - 8)) + "px";
  tip.style.top = Math.max(6, y + tip.offsetHeight + 22 < innerHeight
    ? y + 14 : above - tip.offsetHeight - 10) + "px";
}

document.addEventListener("pointerover", e => highlight(e.target, e));
document.addEventListener("pointerout", e => {
  if (!e.relatedTarget) highlight(null);
});
document.addEventListener("focusin", e => highlight(e.target));
document.addEventListener("focusout", () => highlight(null));
// 浏览器把键盘焦点滚入视口之后，按最终位置重新安放提示框。
document.addEventListener("scroll", () => {
  const focus = document.activeElement;
  if (focus.matches(":focus-visible") && focus.closest("[data-tip], [data-entry]")) {
    const box = focus.getBoundingClientRect();
    if (box.bottom > 0 && box.top < innerHeight) return highlight(focus);
  }
  highlight(null);
}, true);
document.querySelector("select").addEventListener("change", e => root.dataset.theme = e.target.value);

// 逐批试排答卷、表格行或整条提醒，分页处保留所属的表头、赛道或图表。
function paginate(source, section, selector) {
  const rows = [...section.querySelectorAll(selector)];
  if (!rows.length) {
    pages.push({source, section});
    return;
  }
  const container = rows[0].parentElement;
  const tracks = new Map();
  let track = null;
  for (const row of rows) {
    if (row.previousElementSibling?.matches(".track")) {
      track = row.previousElementSibling;
      track.remove();
    }
    tracks.set(row, track);
    row.remove();
  }
  // 留在容器里的只有各页共用的表头和刻度。
  const fixed = [...container.children];
  let lastTrack = null;
  let count = 0;
  stage.replaceChildren(section);
  for (const row of rows) {
    const heading = tracks.get(row);
    if (heading && heading !== lastTrack) container.append(heading.cloneNode(true));
    container.append(row);
    if (count && section.offsetHeight > stage.clientHeight - 8) {
      row.remove();
      if (heading && heading !== lastTrack) container.lastElementChild.remove();
      pages.push({source, section: section.cloneNode(true)});
      container.replaceChildren(...fixed);
      if (heading) container.append(heading.cloneNode(true));
      container.append(row);
      count = 0;
    }
    lastTrack = heading;
    count++;
  }
  pages.push({source, section});
}

// 阅读先展示成绩，演示则从分支如何给出上限讲起。条件对照只含题目和方阵。
function addQuestion(question, number) {
  const first = pages.length;
  const order = ["question", "pairs", "ceiling", "scores", "matrix", "learning", "early", "classes"];
  for (const type of order) {
    const origin = question.querySelector(`[data-slide="${type}"]`);
    if (!origin) continue;
    const section = origin.cloneNode(true);
    if (type === "scores") {
      paginate(origin, section, ".entry");
    } else if (section.querySelector(".notices")) {
      paginate(origin, section, ".notices > p");
    } else if (type === "early" && section.querySelector("details")) {
      for (const details of section.querySelectorAll("details")) {
        const part = section.cloneNode(false);
        part.append(section.querySelector("h2").cloneNode(true), details.cloneNode(true));
        part.querySelector("details").open = true;
        paginate(origin, part, "tbody tr");
      }
    } else if (type === "classes" || type === "matrix") {
      paginate(origin, section, "tbody tr");
    } else {
      pages.push({source: origin, section});
    }
  }
  // 按分页后的实际屏数编号，换到手机或全屏时跟着重新计算。
  for (let i = first; i < pages.length; i++) {
    const page = (i - first + 1) + "/" + (pages.length - first);
    const item = number + "/" + questions.length;
    pages[i].label = zh ? `题 ${item} · 第 ${page} 屏` : `Question ${item} · Slide ${page}`;
    pages[i].question = question;
  }
}

// 总览复用阅读页的题名、分数和目标链接。体检只保留结论，避免展开后挤出当前屏。
function layout(source) {
  stage.classList.remove("playing");
  const offset = pages.slice(0, index).filter(page => page.source === source).length;
  pages = [];
  if (overview) {
    const origin = document.querySelector('main [data-slide="overview"]');
    const section = origin.cloneNode(true);
    const checks = section.querySelector(".checks");
    if (checks) checks.replaceWith(checks.querySelector("summary").textContent);
    paginate(origin, section, "nav > a");
    const count = pages.length;
    pages.forEach((page, i) => {
      page.label = count > 1 ? (i + 1) + "/" + count : "";
    });
  }
  questions.forEach((question, i) => addQuestion(question, i + 1));
  const limits = document.querySelector('main [data-slide="limits"]');
  if (limits) pages.push({source: limits, section: limits.cloneNode(true)});
  const first = pages.findIndex(page => page.source === source);
  const last = pages.findLastIndex(page => page.source === source);
  go(first < 0 ? 0 : Math.min(first + offset, last));
}

// 只挂载当前一屏。正常字号放不下的独立段落按可用高度适配，数字始终是最终值。
function go(position) {
  if (!pages[position]) return;
  highlight(null);
  index = position;
  const {source, section} = pages[index];
  stage.classList.remove("playing");
  stage.replaceChildren(section);
  document.getElementById("context").textContent = source.closest(".question")?.dataset.name || "";
  counter.textContent = overview ? pages[index].label || "" : (index + 1) + " / " + pages.length;
  if (overview) overview.disabled = source.dataset.slide === "overview";
  previous.disabled = index === 0;
  next.disabled = index === pages.length - 1;
  section.style.zoom = "";
  const ratio = Math.min(1, (stage.clientHeight - 4) / section.offsetHeight,
    stage.clientWidth / section.scrollWidth);
  if (ratio < 1) section.style.zoom = ratio;
  section.querySelectorAll(".entry").forEach((row, i) => {
    row.style.setProperty("--delay", (0.33 + i * 0.12) + "s");
  });
  stage.focus({preventScroll: true});
  stage.classList.add("playing");
}

// 多题从总览开始，单题从问题开始。退出后还原原来的滚动位置和键盘焦点。
function present() {
  originalY = window.scrollY;
  dialog.showModal();
  layout();
}

// 多屏总览返回当前题所在的那一屏，省去重新翻找题目的步骤。
function showOverview() {
  const question = pages[index].question;
  const target = question && pages.findIndex(page =>
    page.section.querySelector("nav a[href='#" + question.id + "']")
  );
  go(target >= 0 ? target : 0);
}

// 全屏只由用户手势触发；宿主不允许时仍能在普通窗口里演示。
async function fullscreen() {
  try {
    if (document.fullscreenElement) await document.exitFullscreen();
    else {
      await root.requestFullscreen();
      enteredFull = true;
    }
  } catch {
    full.disabled = true;
  }
}

// 退出时只撤销本次演示请求的全屏。
function exit() {
  highlight(null);
  dialog.close();
  if (enteredFull && document.fullscreenElement) document.exitFullscreen();
  enteredFull = false;
  stage.replaceChildren();
  pages = [];
  window.scrollTo(0, originalY);
}

full.hidden = !document.fullscreenEnabled;
full.onclick = fullscreen;
if (overview) overview.onclick = showOverview;
previous.onclick = () => go(index - 1);
next.onclick = () => go(index + 1);
document.getElementById("exit").onclick = exit;
document.getElementById("present").onclick = present;
dialog.addEventListener("cancel", e => {
  e.preventDefault();
  exit();
});
window.addEventListener("resize", () => {
  if (dialog.open && pages[index]) layout(pages[index].source);
});

// 一张克隆图只占一个 Tab 停靠点。进入后上下逐行，左右仍可翻页。
document.addEventListener("keydown", e => {
  if (e.ctrlKey || e.metaKey || e.altKey || e.target.matches("select")) return;
  const key = e.key.toLowerCase();
  const row = e.target.closest(".samples > svg");
  if (row && (key === "arrowdown" || key === "arrowup")) {
    e.preventDefault();
    const neighbor = key === "arrowdown" ? row.nextElementSibling : row.previousElementSibling;
    if (neighbor) {
      row.setAttribute("tabindex", "-1");
      neighbor.setAttribute("tabindex", "0");
      neighbor.focus({preventScroll: true});
    }
    return;
  }
  if (!dialog.open) {
    if (key === "p") present();
    if (key === "escape") highlight(null);
    return;
  }
  if (key === " " && e.target.matches("button,summary")) return;
  if (key === "escape") exit();
  else if (key === "o" && overview) showOverview();
  else if (key === "f" && !full.hidden) fullscreen();
  else if (["arrowright", "arrowdown", " ", "pagedown"].includes(key)) go(index + 1);
  else if (["arrowleft", "arrowup", "pageup"].includes(key)) go(index - 1);
  else return;
  e.preventDefault();
});

// 横滑只取消本次触摸的默认点击。下一次操作可以来自触摸、键盘或鼠标。
let start = null;
stage.addEventListener("touchstart", e => {
  start = e.touches.length === 1 ? e.touches[0] : null;
}, {passive: true});
stage.addEventListener("touchcancel", () => { start = null; });
stage.addEventListener("touchend", e => {
  if (!start) return;
  const end = e.changedTouches[0];
  const dx = end.clientX - start.clientX;
  const dy = end.clientY - start.clientY;
  start = null;
  if (Math.abs(dx) > Math.max(45, Math.abs(dy))) {
    if (e.cancelable) e.preventDefault();
    go(index + (dx < 0 ? 1 : -1));
  }
}, {passive: false});
stage.addEventListener("click", e => {
  const link = e.target.closest("nav a");
  if (link) {
    e.preventDefault();
    go(pages.findIndex(page => page.question?.id === link.hash.slice(1)));
    return;
  }
  if (!e.target.closest("summary") && !window.getSelection().toString()) {
    go(index + (e.clientX < innerWidth / 3 ? -1 : 1));
  }
});

// 打印时展开折叠内容，打印结束恢复读者的原选择。
let closed = [];
window.addEventListener("beforeprint", () => {
  closed = [...document.querySelectorAll("main details:not([open])")];
  closed.forEach(node => node.open = true);
});
window.addEventListener("afterprint", () => closed.forEach(node => node.open = false));
root.classList.add("ready");
