// Shared helpers and the benchmark data for every page. Exposed as window.AL so pages never clash
// with other top-level names.
window.AL = (() => {
const reduce=matchMedia("(prefers-reduced-motion: reduce)").matches;
const $=id=>document.getElementById(id);
const css=v=>getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const COL={small:css("--small"),"medium-eagle":css("--eagle"),medium:css("--medium"),large:css("--large")};
const perK=v=>"$"+(v*1000).toFixed(2);
// self-hosted cost if this many requests share the GPU: an estimate (cost/N), not a measurement
const BUSY_CONCURRENCY=8, BUSY=`est. at ${BUSY_CONCURRENCY} concurrent`;
const TIERS=[
  {k:"small",name:"Small",model:"Qwen2.5-1.5B on an L4",c:"var(--small)"},
  {k:"medium",name:"Medium",model:"Qwen3-8B on an L4",c:"var(--medium)"},
  {k:"medium-eagle",name:"Medium + EAGLE",model:"Qwen3-8B + EAGLE-3 on an L4",c:"var(--eagle)"},
  {k:"large",name:"Large",model:"gpt-oss-120b on Groq",c:"var(--large)"}];

// numbers glide to their new value (prefix and suffix kept, decimals preserved)
function flap(el,text){
  text=String(text); const m=text.match(/^(\D*)(-?[\d.]+)(\D*)$/);
  if(!m||reduce){el.textContent=text;return;}
  const [,pre,num,suf]=m, to=parseFloat(num), dec=(num.split(".")[1]||"").length, pad=num.startsWith("0")&&!num.includes(".")?num.length:0;
  const from=parseFloat(el.dataset.v??to); el.dataset.v=to; cancelAnimationFrame(el._r);
  const t0=performance.now(), D=450, show=v=>{let s=v.toFixed(dec); if(pad) s=s.padStart(pad,"0"); el.textContent=pre+s+suf;};
  (function step(now){const f=Math.min(1,(now-t0)/D), e=1-Math.pow(1-f,3); show(from+(to-from)*e); if(f<1) el._r=requestAnimationFrame(step);})(t0);
}


const data = fetch("demo.json").then(r => { if (!r.ok) throw new Error("demo.json " + r.status); return r.json(); });
data.catch(err => { console.error(err);
  const at = document.querySelector("main") || document.body;
  at.insertAdjacentHTML("afterbegin", `<p class="note" role="alert">Couldn't load the benchmark data. Try reloading the page.</p>`); });
// mark the current page in the nav
const here = (location.pathname.split("/").pop() || "index.html").replace(/\.html$/, "") || "index";
document.querySelectorAll(".links a[data-page]").forEach(a => a.dataset.page === here && a.setAttribute("aria-current", "page"));
return { reduce, $, css, COL, perK, BUSY_CONCURRENCY, BUSY, TIERS, flap, data };
})();
