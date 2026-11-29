/* Real answers of d1-2B (Q4_K_M) through Pithos's /v1/systemone, recorded on a laptop with a 4 GB GPU (Vulkan). */
window.D1_DEMO = [{"id":"ticket","label":"Support message","kind":"text","state":"Hi, I'm Laura Bianchi. I ordered a washing machine on 12 March 2026 (order IT-55821) and you charged me €1,249.90 instead of the €999 on your site. It's the second time this happens and I'm really annoyed. Please refund the difference by Friday.","questions":[{"name":"refund","type":"yes / no","q":"Is the customer asking for a refund?"},{"name":"team","type":"choice","q":"Which team should handle this?"},{"name":"urgency","type":"score","q":"How urgent is it?"},{"name":"customer","type":"text","q":"What is the customer's full name?"},{"name":"charged","type":"number","q":"How much was the customer charged?"},{"name":"ordered","type":"date","q":"When was the order placed?"},{"name":"anger","type":"estimate","q":"How angry is the customer, from 0 (calm) to 10 (furious)?","range":[0,10]}],"answers":{"refund":{"type":"noul","noul":0.9992},"team":{"type":"choice","choice":"billing","confidence":0.9478,"probabilities":{"billing":0.9478,"shipping":0.0058,"technical":0.0464}},"urgency":{"type":"score","score":1.0,"confidence":0.9533,"probabilities":{"0":0.0124,"1":0.9533,"2":0.0343},"legend":{"0":"Can wait","1":"This week","2":"Today"}},"customer":{"type":"text","text":"Laura Bianchi","span":[8,21],"found":0.9961},"charged":{"type":"number","number":1249.9,"span":[104,113],"found":1.0,"text":"€1,249.90","unit":"€"},"ordered":{"type":"date","date":"2026-03-12","span":[54,67],"found":1.0,"text":"12 March 2026"},"anger":{"type":"number","number":7.0,"interval":[6.0,9.0],"unit":null}},"tokens":330,"secs":1.0},{"id":"invoice","label":"Invoice · JSON","kind":"json","state":"{\n  \"invoice\": {\n    \"number\": \"INV-2026-0042\",\n    \"due\": \"20 November 2026\",\n    \"customer\": {\n      \"name\": \"Acme Tools Ltd\",\n      \"country\": \"UK\"\n    },\n    \"lines\": [\n      {\n        \"item\": \"Hammer\",\n        \"qty\": 3,\n        \"price\": \"$12.50\"\n      },\n      {\n        \"item\": \"Saw\",\n        \"qty\": 1,\n        \"price\": \"$1,250.00\"\n      }\n    ],\n    \"total\": \"$1,287.50\",\n    \"notes\": \"Paid by card\"\n  }\n}","questions":[{"name":"number","type":"text","q":"What is the invoice number?"},{"name":"total","type":"number","q":"What is the total?"},{"name":"due","type":"date","q":"When is it due?"},{"name":"items","type":"several","q":"Which items were bought?"},{"name":"paid","type":"yes / no","q":"Has the invoice been paid?"}],"answers":{"number":{"type":"text","text":"INV-2026-0042","span":[32,45],"found":0.9999,"path":"/invoice/number"},"total":{"type":"number","number":1287.5,"span":[367,376],"found":1.0,"text":"$1,287.50","path":"/invoice/total","unit":"$"},"due":{"type":"date","date":"2026-11-20","span":[60,76],"found":1.0,"text":"20 November 2026","path":"/invoice/due"},"items":{"type":"choice","choices":["Hammer","Saw"],"probabilities":{"Hammer":0.9691,"Saw":0.9691,"Drill":0.0004}},"paid":{"type":"noul","noul":0.9822}},"tokens":322,"secs":1.0},{"id":"review","label":"Review · Italian","kind":"text","state":"Ho comprato queste cuffie tre settimane fa. Il suono è ottimo, ma la batteria dura meno di due ore e il servizio clienti non ha mai risposto alle mie email. Le restituisco.","questions":[{"name":"language","type":"choice","q":"Which language is the review written in?"},{"name":"sentiment","type":"score","q":"How satisfied is the customer?"},{"name":"issues","type":"several","q":"What does the customer complain about?"},{"name":"returning","type":"yes / no","q":"Is the customer returning the product?"},{"name":"product","type":"text","q":"What product is the review about?"},{"name":"stars","type":"estimate","q":"How many stars out of 5 would this customer give?","range":[1,5]}],"answers":{"language":{"type":"choice","choice":"it","confidence":0.9988,"probabilities":{"en":0.0003,"it":0.9988,"fr":0.0004,"de":0.0003,"es":0.0002}},"sentiment":{"type":"score","score":1.0,"confidence":0.3515,"probabilities":{"0":0.2945,"1":0.3515,"2":0.235,"3":0.0808,"4":0.0382},"legend":{"0":"Very unhappy","1":"Unhappy","2":"Mixed","3":"Happy","4":"Very happy"}},"issues":{"type":"choice","choices":["battery","support"],"probabilities":{"sound":0.2365,"battery":0.9691,"support":0.9035,"price":0.0,"delivery":0.0002}},"returning":{"type":"noul","noul":0.9978},"product":{"type":"text","text":"cuffie","span":[19,25],"found":0.9853},"stars":{"type":"number","number":2.0,"interval":[1.0,3.0],"unit":null}},"tokens":315,"secs":0.9}];

/* The replay: the state is read in one pass (a sweep), then every answer appears at once. */
(function () {
  const root = document.getElementById("d1-console");
  if (!root || !window.D1_DEMO) return;
  const $ = s => root.querySelector(s);
  const still = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const pct = p => (p * 100 >= 99.95 ? "100" : p * 100 < 0.1 ? "<0.1" : (p * 100).toFixed(1)) + "%";
  const num = v => typeof v !== "number" ? String(v) : Number.isInteger(v) ? String(v) : String(+v.toFixed(4));
  function el(tag, cls, ...kids) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    for (const k of kids) if (k != null) e.append(k);
    return e;
  }
  function bars(rows, on) {
    return el("div", "d1-bars", ...rows.map(([l, p]) => {
      const fill = el("i", "d1-fill");
      fill.dataset.w = (p * 100).toFixed(2);
      return el("div", "d1-row" + (on(l, p) ? " on" : ""), el("span", null, l), el("span", "d1-track", fill), el("span", "d1-pct", pct(p)));
    }));
  }

  let current = 0, timer = 0;
  function show(i, animate) {
    current = i;
    const ex = window.D1_DEMO[i];
    root.querySelectorAll(".d1-tabs button").forEach((b, k) => {
      b.setAttribute("aria-selected", String(k === i));
      b.tabIndex = k === i ? 0 : -1;
    });
    $("#d1-kind").textContent = ex.kind === "json" ? "JSON" : "text";

    /* the state, the values found marked */
    const chars = Array.from(ex.state), state = $("#d1-state");
    state.className = "d1-state" + (ex.kind === "json" ? " json" : "");
    state.replaceChildren();
    const marks = ex.questions.map(q => [q.name, ex.answers[q.name]]).filter(([, a]) => a && a.span).sort((x, y) => x[1].span[0] - y[1].span[0]);
    let at = 0;
    for (const [name, a] of marks) {
      const [s, e] = a.span;
      if (s < at) continue;
      state.append(chars.slice(at, s).join(""), el("mark", null, chars.slice(s, e).join(""), el("sup", null, name)));
      at = e;
    }
    state.append(chars.slice(at).join(""));
    state.scrollTop = 0;

    $("#d1-questions").replaceChildren(...ex.questions.map(q =>
      el("li", null, el("span", "d1-qname", q.name, el("span", "d1-qtype", q.type)), el("span", null, q.q))));

    /* the answers */
    const list = $("#d1-answers");
    list.replaceChildren(...ex.questions.map(q => answer(q, ex.answers[q.name])));
    $("#d1-n").textContent = ex.questions.length;
    $("#d1-tokens").textContent = ex.tokens;
    $("#d1-secs").textContent = ex.secs.toFixed(1) + " s";

    clearTimeout(timer);
    const land = () => {
      root.classList.remove("reading");
      $("#d1-status").textContent = "one pass, " + ex.questions.length + " answers";
      root.querySelectorAll(".d1-fill").forEach(f => f.style.width = f.dataset.w + "%");
      root.querySelectorAll(".d1-range").forEach(r => {
        r.querySelector("i").style.left = r.dataset.l + "%"; r.querySelector("i").style.width = r.dataset.w + "%";
        r.querySelector("b").style.left = r.dataset.m + "%";
      });
      root.querySelectorAll(".d1-state mark").forEach(m => m.classList.add("on"));
    };
    if (animate && !still) {
      root.classList.remove("reading");
      void root.offsetWidth;   /* restart the sweep */
      root.classList.add("reading");
      $("#d1-status").textContent = "reading…";
      timer = setTimeout(land, 950);
    } else land();
  }

  function answer(q, a) {
    const head = el("div", "d1-ans-head", el("span", "d1-qname", q.name));
    const box = el("div", "d1-ans", head);
    if (!a) { head.append(el("span", "d1-verdict none", "no answer")); return box; }
    if (a.type === "noul") {
      const yes = a.noul >= 0.5;
      head.append(el("span", "d1-verdict", yes ? "Yes" : "No", el("small", null, pct(yes ? a.noul : 1 - a.noul))));
      box.append(bars([["yes", a.noul], ["no", 1 - a.noul]], l => (l === "yes") === yes));
    } else if (a.type === "choice" && a.choices) {
      head.append(el("span", "d1-verdict", a.choices.join(", ")));
      box.append(bars(Object.entries(a.probabilities).sort((x, y) => y[1] - x[1]), l => a.choices.includes(l)));
    } else if (a.type === "choice") {
      head.append(el("span", "d1-verdict", a.choice, el("small", null, pct(a.confidence))));
      box.append(bars(Object.entries(a.probabilities).sort((x, y) => y[1] - x[1]).slice(0, 4), l => l === a.choice));
    } else if (a.type === "score") {
      const level = a.legend[String(Math.round(a.score))];
      head.append(el("span", "d1-verdict", level, el("small", null, pct(a.confidence))));
      box.append(bars(Object.entries(a.probabilities).map(([k, p]) => [a.legend[k], p]), l => l === level));
    } else if (a.interval) {
      const [lo, hi] = q.range, x = v => Math.max(0, Math.min(100, (v - lo) / (hi - lo) * 100));
      head.append(el("span", "d1-verdict", num(a.number), el("small", null, "80% between " + num(a.interval[0]) + " and " + num(a.interval[1]))));
      const r = el("div", "d1-range", el("i"), el("b"));
      r.dataset.l = x(a.interval[0]); r.dataset.w = Math.max(1, x(a.interval[1]) - x(a.interval[0])); r.dataset.m = x(a.number);
      box.append(r, el("div", "d1-range-ends", el("span", null, num(lo)), el("span", null, num(hi))));
    } else {
      const v = a.type === "number" ? a.number : a.type === "date" ? a.date : a.text;
      if (a.span == null) { head.append(el("span", "d1-verdict none", "not in the state")); return box; }
      head.append(el("span", "d1-verdict", v == null ? a.text : num(v) + (a.type === "number" && a.unit ? " " + a.unit : "")));
      const meta = ["found " + pct(a.found)];
      if (a.type !== "text" && a.text && String(a.text) !== String(v)) meta.push("written “" + a.text + "”");
      if (a.path) meta.push(a.path);
      box.append(el("div", "d1-meta", meta.join(" · ")));
    }
    return box;
  }

  const tabs = [...root.querySelectorAll(".d1-tabs button")];
  tabs.forEach((b, i) => {
    b.addEventListener("click", () => show(i, true));
    b.addEventListener("keydown", e => {
      const d = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
      if (!d) return;
      e.preventDefault();
      const n = (i + d + tabs.length) % tabs.length;
      tabs[n].focus();
      show(n, true);
    });
  });
  $(".d1-replay").addEventListener("click", () => show(current, true));
  show(0, false);
  if ("IntersectionObserver" in window && !still) {
    root.classList.add("reading");
    const io = new IntersectionObserver(es => {
      if (es.some(e => e.isIntersecting)) { io.disconnect(); show(current, true); }
    }, { threshold: 0.35 });
    io.observe(root);
  }
})();
