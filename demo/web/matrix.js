// Runs only on pages that have #matrix.
(() => { if (!document.getElementById('matrix')) return;
const {reduce, $, css, COL, perK, BUSY_CONCURRENCY, BUSY, TIERS, flap} = AL;
AL.data.then(D => {
const STREAM=D.stream, EX=D.examples, LOAD=D.load, BYTYPE=D.bytype;
// ---------- task-type matrix ----------
const cols=[...TIERS,{k:"router",name:"Router + EAGLE",model:"what AdaptiveLLM sends",c:"var(--chalk)"}];
const kinds={gsm8k:["Maths","GSM8K word problems"],mmlu:["Exam questions","MMLU multiple choice"],open:["Open writing","explain, describe, advise"],code:["Code","short programming tasks"]};
(function(){
  let h=`<div></div>`+cols.map(c=>`<div class="h" style="color:${c.c}">${c.name}<small>${c.model}</small></div>`).join("");
  for(const [src,row] of Object.entries(BYTYPE)){
    const cells=cols.map(c=>c.k==="router"?row.router:row.tiers[c.k]);
    const ok=cells.map((v,i)=>[v,i]).filter(([v,i])=>v.acc>=.85&&cols[i].k!=="router");
    const best=ok.length?ok.sort((a,b)=>a[0].cost_per_1k-b[0].cost_per_1k)[0][1]:-1;
    h+=`<div class="rt">${kinds[src][0]}<small>${row.n} prompts</small></div>`;
    cells.forEach((v,i)=>{const c=cols[i]; let ex="";
      if(c.k==="router"){const sh=row.router_share, ts=["small","medium-eagle","large"];
        ex=`<div class="share">${ts.map(t=>`<i style="background:${COL[t]};width:${(sh[t]||0)*100}%"></i>`).join("")}</div><div class="meta">sent ${ts.filter(t=>sh[t]).map(t=>Math.round(sh[t]*100)+"% "+(t==="medium-eagle"?"medium":t)).join(", ")}</div>`;}
      h+=`<div class="cell ${i===best?"best":""}" style="--c:${c.c}"><div class="acc">${Math.round(v.acc*100)}%</div><div class="meta"><span>${perK(v.cost_per_1k/1000)} per 1,000</span><span>${v.p50_s.toFixed(1)} s median</span></div>${ex}${i===best?`<div class="mark">cheapest at 85%+</div>`:""}<div class="fill" style="width:${v.acc*100}%"></div></div>`;});
  }
  $("matrix").innerHTML=h;
})();


window.wireGlow && wireGlow();
}, () => {});  // core.js already shows the load error
})();
