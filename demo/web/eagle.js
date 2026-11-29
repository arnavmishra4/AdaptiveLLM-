// Runs only on pages that have #t1.
(() => { if (!document.getElementById('t1')) return;
const {reduce, $, css, COL, perK, BUSY_CONCURRENCY, BUSY, TIERS, flap} = AL;
AL.data.then(D => {
const STREAM=D.stream, EX=D.examples, LOAD=D.load, BYTYPE=D.bytype;
// ---------- EAGLE race: PIXEL RACE — 10-row pixel panels, one column per token ----------
let raceT=[];
const RACE={N:120,SLOW:.4,TPS_PLAIN:29.86,TPS_EAGLE:56.5,K:5,P_ACC:.63,ROWS:10};
RACE.MEAN_TOK=1+[1,2,3,4,5].reduce((a,n)=>a+Math.pow(RACE.P_ACC,n),0);
const colH=n=>10;   // straight bar: every column fills all 10 rows
const PANELS=[{el:$("t1"),hue0:20},{el:$("t2"),hue0:190}].map(p=>{ p.el.innerHTML=""; p.c=document.createElement("canvas"); p.el.appendChild(p.c); p.x=p.c.getContext("2d"); p.cols=[]; p.done=false; return p; });
function sizePanels(){ PANELS.forEach(p=>{ const w=p.el.clientWidth, d=Math.min(2,devicePixelRatio||1), gap=1, cell=w/RACE.N, px=Math.max(2,cell-gap), h=RACE.ROWS*(px+gap);
  Object.assign(p,{w,cell,px,h}); p.c.width=w*d; p.c.height=h*d; p.c.style.height=h+"px"; p.x.setTransform(d,0,0,d,0,0); }); }
function drawPanels(now){   // GALAXY: nebula band, dust lanes, star pixels, ripples
  const t=now/1000, R=RACE.ROWS;
  PANELS.forEach((p,pi)=>{ const x=p.x; x.clearRect(0,0,p.w,p.h);
    const [h0,h1]=pi===0?[345,405]:[205,315];   // plain: rose→amber nebula; EAGLE: blue→violet→magenta
    const rip=[]; for(let i=p.cols.length-1;i>=0&&rip.length<5;i--){ const c=p.cols[i]; if(c&&c.st==="kept"&&t-c.t<1.6) rip.push([i,c.t]); }
    for(let i=0;i<RACE.N;i++){ const col=p.cols[i], cx=i*p.cell;
      for(let r=0;r<R;r++){ const y=p.h-(r+1)*(p.px+1)+1;
        let fill="rgba(255,255,255,.04)";
        if(col){
          if(col.st==="draft"){ fill=`rgba(220,230,255,${.10+.12*(1+Math.sin(t*30+i+r))})`; }
          else if(col.st==="rej"){ const f=Math.max(0,1-(t-col.t)*2.2); fill=`rgba(232,112,95,${f})`; }
          else{ const on=col.t+(((i*37+r*61)%10)/10)*.22;
            if(t>=on){
              const fl=Math.max(0,1-(t-on)*4);
              // nebula density: layered slow sines, in [0,1]
              const nb=(Math.sin(i*.09+t*.25)+Math.sin(r*.8+i*.05-t*.35)+Math.sin((i*.13-r*.5)+t*.18)+Math.sin(Math.hypot(i-60,(r-4.5)*5)*.12-t*.4))/8+.5;
              // galactic band: brightest through the middle rows, gently wobbling
              const mid=4.5+1.3*Math.sin(i*.06+t*.3), band=Math.exp(-(((r-mid)/2.6)**2));
              // dust lane: a dark filament drifting through the band
              const dust=1-.75*Math.exp(-((Math.sin(i*.07-r*.55+t*.22))**2)/.04)*band;
              let rp=0; for(const [ri,rt] of rip){ const d=Math.hypot(i-ri,(r-R/2)*1.4), rad=(t-rt)*24; rp+=Math.exp(-((d-rad)**2)/3)*Math.max(0,1-(t-rt)/1.6); }
              const hue=h0+(h1-h0)*Math.min(1,Math.max(0,nb*1.2-.1+.25*Math.sin(i*.04+t*.2)));
              let L=6+56*band*nb*dust+14*nb+rp*18+30*fl, sat=70+20*band;
              // stars: ~7% of pixels, twinkling white/blue-white
              const hsh=((i*73856093)^(r*19349663))>>>0;
              if(hsh%100<7){ const tw=.5+.5*Math.sin(t*(1.5+(hsh%7)*.4)+(hsh%13)); L=Math.max(L,62+34*tw); sat=hsh%3?18:45; }
              fill=`hsl(${hue.toFixed(0)} ${sat.toFixed(0)}% ${Math.min(97,L).toFixed(0)}%)`;
              if(fl>.25||(hsh%100<7&&L>88)){ x.shadowColor=hsh%100<7?"#dfe8ff":`hsl(${hue} 90% 70%)`; x.shadowBlur=7; }
            } }
        }
        x.fillStyle=fill; x.fillRect(cx,y,p.px,p.px); x.shadowBlur=0; } }
    p.cols=p.cols.map(c=>c&&c.st==="rej"&&t-c.t>.5?null:c);
  });
}
let panelRaf=0, panelVisible=false;
function panelLoop(now){ drawPanels(now); if(panelVisible&&!reduce) panelRaf=requestAnimationFrame(panelLoop); }
function race(){
  raceT.forEach(clearTimeout); raceT=[];
  const {N,SLOW,TPS_PLAIN,TPS_EAGLE,K,P_ACC,MEAN_TOK}=RACE, [A,B]=PANELS;
  A.cols=[]; B.cols=[]; A.done=B.done=false;
  if(reduce){ finalRace(); return; }
  let n1=0,n2=0,drafted=0,kept=0; const now=()=>performance.now()/1000;
  const plain=()=>{ if(n1>=N){ A.done=true; $("r1v").textContent=TPS_PLAIN.toFixed(1)+" tok/s"; return; }
    A.cols[n1]={h:colH(n1),st:"kept",t:now()}; n1++; $("r1v").textContent=n1+" tok"; raceT.push(setTimeout(plain,1000/TPS_PLAIN/SLOW)); };
  const eagle=()=>{ if(n2>=N){ B.done=true; $("r2v").textContent=TPS_EAGLE.toFixed(1)+" tok/s"; return; }
    B.cols[n2]={h:colH(n2),st:"kept",t:now()}; n2++;                       // the verifier's own token
    const ds=[]; for(let k=0;k<K&&n2+k<N;k++){ B.cols[n2+k]={h:colH(n2+k),st:"draft",t:now()}; ds.push(n2+k); }
    const step=MEAN_TOK/TPS_EAGLE/SLOW*1000;
    raceT.push(setTimeout(()=>{ let ok=true;
      ds.forEach(ix=>{ ok=ok&&Math.random()<P_ACC; drafted++;
        if(ok&&ix===n2&&n2<N){ B.cols[ix]={h:colH(ix),st:"kept",t:now()}; n2++; kept++; }
        else{ ok=false; B.cols[ix]={...B.cols[ix],st:"rej",t:now()}; } });
      $("r2v").textContent=Math.min(n2,N)+" tok"; 
      raceT.push(setTimeout(eagle,step*.3)); }, step*.7));
  };
  plain(); eagle();
}
function finalRace(){ const [A,B]=PANELS, n1=Math.round(RACE.N*RACE.TPS_PLAIN/RACE.TPS_EAGLE);
  A.cols=Array.from({length:n1},(_,n)=>({h:colH(n),st:"kept",t:-99})); B.cols=Array.from({length:RACE.N},(_,n)=>({h:colH(n),st:"kept",t:-99}));
  A.done=B.done=true; $("r1v").textContent=RACE.TPS_PLAIN.toFixed(1)+" tok/s"; $("r2v").textContent=RACE.TPS_EAGLE.toFixed(1)+" tok/s"; drawPanels(performance.now()); }
$("race").onclick=race;
sizePanels(); finalRace();
addEventListener("resize",()=>{ sizePanels(); drawPanels(performance.now()); });
(function(){ const sec=$("eaglesec"); if(!sec) return; let first=true;
  new IntersectionObserver(es=>es.forEach(en=>{ panelVisible=en.isIntersecting;
    if(panelVisible&&!reduce){ cancelAnimationFrame(panelRaf); panelRaf=requestAnimationFrame(panelLoop); if(first){ first=false; race(); } } }),{threshold:.3}).observe(sec); })();


window.wireGlow && wireGlow();
}, () => {});  // core.js already shows the load error
})();
