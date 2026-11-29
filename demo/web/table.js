// Results page: every strategy with its 95% intervals, from demo.json "table" (built from summary.csv).
(() => { const box = document.getElementById("table"); if (!box) return;
const {perK} = AL;
const NAME = {
  always_small: ["Always small", "Qwen 1.5B for everything"],
  always_medium: ["Always medium", "Qwen3-8B for everything"],
  always_large: ["Always large", "gpt-oss-120b on Groq for everything"],
  random: ["Random", "a random tier per prompt"],
  prompted_v1: ["LLM router, v1", "a small LLM picks local or cloud"],
  prompted_3tier: ["LLM router, 3 tiers", "a small LLM picks one of three"],
  router: ["Trained router", "the 14 ms classifier"],
  router_cache: ["Router + cache", "cache at the safe setting (off in practice)"],
  router_cache_eagle: ["Router + cache + EAGLE", "what AdaptiveLLM runs"],
  router_cache_v1default: ["Router + old cache setting", "sensitivity row: the unsafe 0.15 threshold"],
  router_small_large: ["Router, small or large", "post-hoc: medium picks sent to large"]};
const pct = v => Math.round(v * 100) + "%";
AL.data.then(D => {
  const rows = D.table || [];
  const cMax = Math.max(...rows.map(r => r.c1_hi));
  const bar = (lo, mid, hi, max, cls) =>
    `<div class="ci ${cls}"><i style="left:${lo / max * 100}%;width:${(hi - lo) / max * 100}%"></i><b style="left:${mid / max * 100}%"></b></div>`;
  box.innerHTML = `<div class="trow thead"><span>Strategy</span><span>Answered right</span><span>Cost per 1,000 answers, idle GPU</span><span>est. at 8 concurrent</span><span>p50 / p95</span></div>` +
    rows.map(r => { const [n, sub] = NAME[r.s] || [r.s, ""];
      return `<div class="trow${r.s === "router_cache_eagle" ? " ours" : ""}${r.s === "always_large" ? " best" : ""}">
        <span class="tname"><strong>${n}</strong><small>${sub}</small></span>
        <span class="tcell"><em>${pct(r.acc)}</em>${bar(r.acc_lo, r.acc, r.acc_hi, 1, "acc")}<small>${pct(r.acc_lo)}–${pct(r.acc_hi)}</small></span>
        <span class="tcell"><em>${perK(r.c1 / 1000)}</em>${bar(r.c1_lo, r.c1, r.c1_hi, cMax, "cost")}<small>${perK(r.c1_lo / 1000)}–${perK(r.c1_hi / 1000)}</small></span>
        <span class="tcell solo"><em>${perK(r.c8 / 1000)}</em></span>
        <span class="tcell solo"><em>${r.p50.toFixed(1)} s</em><small>${r.p95.toFixed(1)} s</small></span></div>`; }).join("");
  window.wireGlow && wireGlow();
}, () => {});  // core.js already shows the load error
})();
