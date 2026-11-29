// Runs only on pages that have #speed.
(() => { if (!document.getElementById('speed')) return;
const {reduce, $, css, COL, perK, BUSY_CONCURRENCY, BUSY, TIERS, flap} = AL;
AL.data.then(D => {
const STREAM=D.stream, EX=D.examples, LOAD=D.load, BYTYPE=D.bytype;
// ---------- the baseline: four models writing a median answer, real time ----------
const SPN={large:"Large on Groq",small:"Small on an L4","medium-eagle":"Medium + EAGLE",medium:"Medium"};
const SPD=D.speed.map(m=>({...m,name:SPN[m.k]}));
$("speed").innerHTML=SPD.map(m=>`<div class="srow" style="--c:${COL[m.k]}"><div class="lbl"><strong>${m.name}</strong><small>${+m.tps.toPrecision(3)} tokens/s</small></div><div class="strack"><i></i><em></em></div><b>0.0 s</b></div>`).join("");
function speedRace(final){
  const rows=[...$("speed").children], t0=performance.now(); final=final===true||reduce;
  (function step(now){
    const t=(now-t0)/1000; let all=true;
    SPD.forEach((m,i)=>{const r=rows[i], n=Math.max(0,Math.min(m.tok,(t-m.ttft)*m.tps)), done=n>=m.tok, f=n/m.tok;
      r.querySelector("i").style.width=f*100+"%"; r.querySelector("em").style.left=`calc(${f*100}% - 6px)`;
      r.querySelector("b").textContent=done?(m.ttft+m.tok/m.tps).toFixed(1)+" s":Math.min(t,99).toFixed(1)+" s";
      r.classList.toggle("fin",done); if(!done) all=false;});
    if(!all&&!final) requestAnimationFrame(step);
  })(final?t0+60000:t0);
}
$("race2").onclick=()=>speedRace(); speedRace(true);

window.wireGlow && wireGlow();
}, () => {});  // core.js already shows the load error
})();
