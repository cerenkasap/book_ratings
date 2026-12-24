const $ = (id) => document.getElementById(id);
const el = (tag, cls, text) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text != null) e.textContent = text;
  return e;
};
if (matchMedia("(hover: none)").matches) $("hint").textContent = "Tap a spine to guess. Swipe to browse.";

let demo = { books: [] };
let filter = "all";
let current = null;

// ---- Shelf. A book always gets the same spine, from a hash of its title (FNV-1a).
function hash(s) {
  let h = 2166136261;
  for (const c of s) h = Math.imul(h ^ c.charCodeAt(0), 16777619);
  return h >>> 0;
}
const CLOTH = [["#7b3b2f", "#f6ead8"], ["#2f4a5c", "#efe6d6"], ["#4b5d3a", "#f1ead9"], ["#c9a96a", "#2a2018"],
  ["#e6dccb", "#3a2e25"], ["#5a3e5d", "#f3e8dc"], ["#1f2a36", "#e9d9b5"], ["#a8603c", "#fbefe0"],
  ["#33413b", "#e8dcc2"], ["#b8463b", "#fff3e6"], ["#d8c3a0", "#3b2f26"], ["#3c3a5c", "#efe4d2"],
  ["#6e5a43", "#f4ead8"], ["#2d5c57", "#f3ead8"]];

function spine(book, i) {
  const h = hash(book.title);
  const [bg, fg] = CLOTH[h % CLOTH.length];
  const width = Math.min(58, 28 + Math.round(book.num_pages / 28)); // more pages, thicker book
  const s = el("button", "spine");
  s.type = "button";
  s.style.cssText = `--c:${bg};--fg:${fg};--h:${176 + ((h >>> 4) % 92)}px;--w:${width}px;--i:${i}`;
  const rated = book.guess == null ? "" : `, rated ${book.actual.toFixed(2)}`;
  s.setAttribute("aria-label", `${book.title} by ${book.authors}${rated}`);
  const surname = book.authors.split(", ")[0].split(" ").at(-1);
  s.append(el("span", "t", book.title), el("span", "a", surname));
  if (book.guess != null) s.append(el("span", "r", book.actual.toFixed(2)));
  s.addEventListener("click", () => open(book));
  return s;
}

const visible = () => demo.books.filter((b) => filter === "all" || b.known_author === (filter === "known"));
const three = (x) => (Math.round(x * 1000 + 1e-6) / 1000).toFixed(3); // 0.2065 is stored just below itself
const off = (guess, book) => Math.round(Math.abs(guess - book.actual) * 100) / 100;

function render() {
  const left = $("row").scrollLeft;
  $("row").replaceChildren(...visible().map(spine));
  $("row").scrollLeft = left;
  if (demo.books.length) setTimeout(() => $("row").classList.add("settled"), 1800); // rise only once
  for (const chip of document.querySelectorAll("[data-filter]")) {
    chip.setAttribute("aria-pressed", String(chip.dataset.filter === filter));
  }
  const played = demo.books.filter((b) => b.guess != null);
  const wins = { you: 0, model: 0 };
  for (const b of played) {
    const you = off(b.guess, b), model = off(b.predicted, b);
    if (you < model) wins.you += 1;
    if (model < you) wins.model += 1;
  }
  $("score").hidden = played.length === 0;
  $("score-you").textContent = wins.you;
  $("score-model").textContent = wins.model;
  const mean = (f) => (played.reduce((sum, b) => sum + f(b), 0) / played.length).toFixed(2);
  $("status").textContent = played.length === 0
    ? `${demo.books.length} books to guess`
    : `Average miss after ${played.length} ${played.length === 1 ? "book" : "books"}: `
      + `you ${mean((b) => off(b.guess, b))}, model ${mean((b) => off(b.predicted, b))} stars`;
}

document.querySelectorAll("[data-filter]").forEach((chip) => chip.addEventListener("click", () => {
  filter = chip.dataset.filter;
  $("row").scrollLeft = 0;
  render();
}));

// Drag the shelf with a mouse. Touch screens scroll it natively.
let drag = null;
$("row").addEventListener("pointerdown", (e) => {
  if (e.pointerType === "mouse") drag = { x: e.clientX, left: $("row").scrollLeft };
});
addEventListener("pointermove", (e) => {
  if (!drag) return;
  if (Math.abs(e.clientX - drag.x) > 5) $("row").classList.add("dragging");
  $("row").scrollLeft = drag.left - (e.clientX - drag.x);
});
addEventListener("pointerup", () => {
  drag = null;
  setTimeout(() => $("row").classList.remove("dragging"));
});

// ---- Guessing
const place = (id, rating) => { $(id).style.left = `${Math.min(100, Math.max(0, ((rating - 2.5) / 2.5) * 100))}%`; };

function open(book) {
  current = book;
  $("d-title").textContent = book.title;
  $("d-author").textContent = book.authors;
  $("d-meta").textContent = `${book.publisher} · ${book.publication_year} · ${book.num_pages} pages`;
  $("guess").hidden = book.guess != null;
  $("reveal").hidden = book.guess == null;
  if (book.guess == null) {
    $("g").value = 4;
    $("g-out").textContent = "4.00";
  } else {
    reveal(book);
  }
  if (!$("dlg").open) $("dlg").showModal();
}

function reveal(book) {
  const you = off(book.guess, book), model = off(book.predicted, book);
  $("verdict").textContent = you < model ? "You beat the model!" : you > model ? "The model was closer." : "It's a tie.";
  place("p-actual", book.actual); place("p-model", book.predicted); place("p-you", book.guess);
  $("t-actual").textContent = book.actual.toFixed(2);
  $("t-model").textContent = book.predicted.toFixed(2);
  $("t-you").textContent = book.guess.toFixed(2);
  $("t-model-off").textContent = model.toFixed(2);
  $("t-you-off").textContent = you.toFixed(2);
  $("d-note").textContent = book.known_author
    ? "The model learned from other books by this author."
    : "The model had never seen this author, so it had little to go on.";
  $("next").hidden = !visible().some((b) => b.guess == null);
}

$("g").addEventListener("input", () => { $("g-out").textContent = Number($("g").value).toFixed(2); });
$("guess").addEventListener("submit", (e) => {
  e.preventDefault();
  current.guess = Number($("g").value);
  $("guess").hidden = true;
  $("reveal").hidden = false;
  reveal(current);
  render();
});
$("next").addEventListener("click", () => {
  const books = visible();
  const from = books.indexOf(current);
  const order = [...books.slice(from + 1), ...books.slice(0, from + 1)];
  const book = order.find((b) => b.guess == null);
  if (book) open(book);
});
document.querySelectorAll("[data-close]").forEach((b) => b.addEventListener("click", () => $("dlg").close()));
$("dlg").addEventListener("click", (e) => { if (e.target === $("dlg")) $("dlg").close(); });

// ---- Try any book
const form = $("try");
const UNKNOWN = "Sam Newcomer";
let knownAuthor = form.elements.authors.value;

function syncSwap() {
  $("swap").textContent = form.elements.authors.value === UNKNOWN ? `Back to ${knownAuthor}` : "Use an unknown author";
}
let latest = 0;
async function predict() {
  const id = ++latest;
  const body = Object.fromEntries(new FormData(form));
  body.num_pages = Number(body.num_pages);
  body.publication_year = Number(body.publication_year);
  $("go").disabled = true;
  try {
    const response = await fetch("/predict", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
    });
    const answer = await response.json();
    if (id !== latest) return;
    if (!response.ok) throw new Error(answer.errors.join(", "));
    $("r-rating").textContent = answer.predicted_rating.toFixed(2);
    $("r-fill").style.width = `${answer.predicted_rating * 20}%`;
    const error = answer.typical_error.toFixed(2);
    const guess = demo.held_out_by_author.new_author.median.mae.toFixed(2);
    $("r-note").className = answer.author_in_training_data ? "note" : "note warn";
    $("r-note").textContent = answer.author_in_training_data
      ? `The model knows this author. For known authors it is off by ${error} stars on average.`
      : `The model doesn't know this author. It is off by ${error} stars on average here, barely better than `
        + `always guessing the median (${guess}).`;
  } catch (error) {
    if (id !== latest) return;
    $("r-rating").textContent = "–";
    $("r-fill").style.width = "0";
    $("r-note").className = "note warn";
    $("r-note").textContent = error instanceof TypeError || error instanceof SyntaxError
      ? "Couldn't reach the model. Please try again." : `Please check the form: ${error.message}.`;
  } finally {
    if (id === latest) $("go").disabled = false;
  }
}
form.addEventListener("submit", (e) => { e.preventDefault(); predict(); });
form.elements.authors.addEventListener("input", syncSwap);
$("swap").addEventListener("click", () => {
  const field = form.elements.authors;
  if (field.value === UNKNOWN) {
    field.value = knownAuthor;
  } else {
    knownAuthor = field.value;
    field.value = UNKNOWN;
  }
  syncSwap();
  if (form.reportValidity()) predict();
});

// ---- Known limits
function bars() {
  const { known_author: known, new_author: fresh } = demo.held_out_by_author;
  const lower = (part) => Math.round((1 - part.model.mae / part.median.mae) * 100);
  $("limit-sub").textContent = `On ${demo.held_out.rows.toLocaleString("en")} books held back for testing, the model's error is `
    + `${lower(known)}% lower than a constant guess when it knows the author, and only ${lower(fresh)}% lower when it doesn't.`;
  const longest = Math.max(known.median.mae, fresh.median.mae);
  $("bars").replaceChildren(...[["Authors it knows", known], ["Authors new to it", fresh]].map(([name, part]) => {
    const group = el("div", "group");
    group.append(el("h3", "", `${name} (${part.rows.toLocaleString("en")} books)`));
    for (const [kind, label] of [["model", "Model"], ["median", "Median guess"]]) {
      const bar = el("div", "bar"), fill = el("i");
      fill.style.cssText = `width:${(part[kind].mae / longest) * 80}%;background:var(--${kind})`;
      bar.title = `${label}: ${three(part[kind].mae)} stars`;
      bar.append(fill, el("span", "", three(part[kind].mae)));
      group.append(bar);
    }
    return group;
  }));
}

async function start() {
  try {
    const [data, health] = await Promise.all(["/demo.json", "/health"].map(async (url) => {
      const response = await fetch(url);
      if (!response.ok) throw new Error(url);
      return response.json();
    }));
    demo = data;
    $("version").textContent = `Running ${health.version}.`;
    $("authors").append(...demo.authors.map((name) => { const o = el("option"); o.value = name; return o; }));
    render();
    bars();
    predict();
  } catch {
    $("status").textContent = "Couldn't load the books. Please refresh the page.";
  }
}
start();
