// Runs only on pages that have #slots.
(() => { if (!document.getElementById('slots')) return;
const {reduce, $, css, COL, perK, BUSY_CONCURRENCY, BUSY, TIERS, flap} = AL;
AL.data.then(D => {
const STREAM=D.stream, EX=D.examples, LOAD=D.load, BYTYPE=D.bytype;
// ---------- load slider ----------
const NAMES={always_large:["Always large","Groq, billed by the token"],always_small:["Always small","1.5B on the GPU"],always_medium:["Always medium","8B on the GPU"],router_cache_eagle:["Router + EAGLE","the AdaptiveLLM default"],router_small_large:["Router, small or large","skips the medium GPU"]};
const LC={always_large:"var(--large)",always_small:"var(--small)",always_medium:"var(--medium)",router_cache_eagle:"var(--eagle)",router_small_large:"var(--chalk)"};
const S=Object.entries(LOAD).map(([k,v])=>{const gpu=(v.c1-v.c8)*8/7; return {k,api:v.c1-gpu,gpu,acc:v.acc};});
const costAt=(s,c)=>s.api+s.gpu/c;
const rank=$("rank"); rank.style.height=(S.length*56)+"px";
S.forEach(s=>{const r=document.createElement("div");r.className="row";r.id="row-"+s.k;r.style.setProperty("--c",LC[s.k]);
  r.innerHTML=`<div class="nm">${NAMES[s.k][0]}<small>${NAMES[s.k][1]}</small></div><div class="bar"><i></i></div><div class="v"><b></b><small>${Math.round(s.acc*100)}% right</small></div>`;rank.appendChild(r);});
function load(c){
  $("f-conc").textContent=c; [...$("slots").children].forEach((s,i)=>s.classList.toggle("on",i<c));
  const max=Math.max(...S.map(s=>costAt(s,1)));
  [...S].sort((a,b)=>costAt(a,c)-costAt(b,c)).forEach((s,i)=>{const r=$("row-"+s.k); r.style.transform=`translateY(${i*56}px)`;
    r.querySelector("i").style.width=(costAt(s,c)/max*100)+"%"; r.querySelector(".v b").textContent=perK(costAt(s,c)/1000);});
  const R=S.find(s=>s.k==="router_cache_eagle"), G=S.find(s=>s.k==="always_large"), x=R.gpu/(G.api+G.gpu-R.api), win=costAt(R,c)<costAt(G,c);
  const cr=$("cross");
  cr.innerHTML=win?`<strong>Routing is cheaper now.</strong> ${perK(costAt(R,c)/1000)} vs ${perK(costAt(G,c)/1000)} per 1,000 answers, but ${Math.round(R.acc*100)}% right vs ${Math.round(G.acc*100)}%.`
                  :`<strong>Always-large is cheaper.</strong> Routing breaks even once about ${x.toFixed(1)} requests share each GPU.`;
}
$("conc").oninput=e=>load(+e.target.value); load(8);


window.wireGlow && wireGlow();
}, () => {});  // core.js already shows the load error
})();
