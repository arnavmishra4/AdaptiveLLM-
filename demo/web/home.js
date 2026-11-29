// Runs only on pages that have #yard.
(() => { if (!document.getElementById('yard')) return;
const {reduce, $, css, COL, perK, BUSY_CONCURRENCY, BUSY, TIERS, flap} = AL;
AL.data.then(D => {
const STREAM=D.stream, EX=D.examples, LOAD=D.load, BYTYPE=D.bytype;
document.getElementById("busy-lbl").textContent="Cost per 1,000, "+BUSY;
// ---------- hero yard: 200 real routing decisions as trains ----------
const cv=$("yard"), cx=cv.getContext("2d"); let W,H,DPR=Math.min(2,devicePixelRatio||1);
const ST={small:{y:.2,label:"Small",sub:"Qwen 1.5B"},"medium-eagle":{y:.5,label:"Medium + EAGLE",sub:"Qwen3-8B"},large:{y:.8,label:"Large",sub:"gpt-oss-120b"}};
const tally={small:{n:0,ok:0},"medium-eagle":{n:0,ok:0},large:{n:0,ok:0}};
const INK=css("--ink"), DIM=css("--dim"), LINE=css("--line"), BG=css("--bg");
let trains=[], rings=[], idx=0, done={n:0,ok:0,c:0,cl:0}, paused=false, focus=null;
function size(){const r=cv.getBoundingClientRect();W=r.width;H=r.height;cv.width=W*DPR;cv.height=H*DPR;cx.setTransform(DPR,0,0,DPR,0,0);}
addEventListener("resize",size); size();
const narrow=()=>W<640, SW=()=>W*(narrow()?.24:.42), EN=()=>W*(narrow()?.56:.80);   // switch x, station x
let TT=0; const FREQ={small:2.2,"medium-eagle":1.4,large:3.4};
function wave(tier,x,taper){ return reduce?0:taper*7*Math.sin(x/38 - TT*FREQ[tier]); }
function pt(tier,f){ const [x,y]=pt0(tier,f); const taper=Math.min(1,f*6)*Math.min(1,(1-f)*14); return [x,y+wave(tier,x,taper)]; }
function pt0(tier,f){ // position along the track: straight in, curve, straight out
  const y0=H*.5, y1=H*ST[tier].y, x0=W*.02, xs=SW(), xc=xs+W*.14, xe=EN();
  const L1=xs-x0, L2=Math.hypot(xc-xs,y1-y0)*1.12, L3=xe-xc, d=f*(L1+L2+L3);
  if(d<L1) return [x0+d,y0];
  if(d<L1+L2){const u=(d-L1)/L2, e=u*u*(3-2*u); return [xs+(xc-xs)*u, y0+(y1-y0)*e];}
  return [xc+(d-L1-L2),y1];
}
function track(tier,glow){
  cx.beginPath(); for(let f=0;f<=1.0001;f+=.01){const[x,y]=pt(tier,f); f?cx.lineTo(x,y):cx.moveTo(x,y);}
  cx.lineWidth=glow?4:2; cx.strokeStyle=glow?COL[tier]:LINE; cx.stroke();
}
function spawn(){
  if(paused||reduce) return;
  const r=STREAM[idx%STREAM.length]; idx++;
  trains.push({r,f:0,v:1/(60*(0.9+Math.min(r.t,14)*.12))});
  const tk=$("ticker"); const d=document.createElement("div"); d.textContent=r.q; tk.prepend(d); while(tk.children.length>8) tk.lastChild.remove();
}
function arrive(t){
  const r=t.r; tally[r.p].n++; tally[r.p].ok+=r.ok;
  done.n++; done.ok+=r.ok; done.c+=r.c; done.cl+=r.cl;
  if(done.n>STREAM.length){done={n:1,ok:+r.ok,c:r.c,cl:r.cl,c8:0}; for(const k in tally){tally[k]={n:0,ok:0};} tally[r.p]={n:1,ok:+r.ok};}
  flap($("f-n"),String(done.n).padStart(3,"0")); flap($("f-ok"),Math.round(done.ok/done.n*100)+"%");
  done.c8=(done.c8||0)+(r.p==="large"?r.c:r.c/BUSY_CONCURRENCY);
  flap($("f-c8"),perK(done.c8/done.n)); flap($("f-c"),perK(done.c/done.n)); flap($("f-cl"),perK(done.cl/done.n));
  if(r.ok&&!reduce){const[x,y]=pt(r.p,1); rings.push({x,y,l:1});}   // ink ring for a right answer, nothing for a wrong one
}
let lastT=performance.now();
function frame(now){
  now=now||performance.now(); const dt=Math.min(4,(now-lastT)/16.67); lastT=now; TT=now/1000;
  cx.clearRect(0,0,W,H);
  for(const k in ST) track(k, focus?focus===k:false);
  // switch box
  cx.fillStyle=INK; cx.beginPath(); cx.roundRect(SW()-40,H*.5-18,80,36,4); cx.fill();
  cx.fillStyle=BG; cx.font="600 20px 'Barlow Condensed'"; cx.textAlign="center"; cx.fillText("Router",SW(),H*.5+7);
  cx.fillStyle=DIM; cx.font="400 13px Barlow"; cx.fillText("14 ms on CPU (benchmark)",SW(),H*.5+38);
  // stations
  for(const k in ST){const y=H*ST[k].y, x=EN()+18, t=tally[k];
    cx.textAlign="left"; cx.fillStyle=COL[k]; cx.font=`600 ${narrow()?17:22}px 'Barlow Condensed'`; cx.fillText(ST[k].label,x,y+2);
    cx.fillStyle=DIM; cx.font="400 13px Barlow";
    cx.fillText(focus?ST[k].sub:`${t.n} sent, ${t.n?Math.round(t.ok/t.n*100):0}% right`,x,y+20);
    cx.beginPath(); cx.arc(EN()+4,y,5,0,7); cx.fillStyle=COL[k]; cx.fill();}
  // trains
  for(const t of trains){
    t.f=Math.min(1,t.f+t.v*dt*(t.big?0.55:1)); const n=t.big?14:7;
    for(let j=n;j>=0;j--){const[x,y]=pt(t.r.p,Math.max(0,t.f-j*.006)); cx.beginPath(); cx.arc(x,y,(t.big?10:4.5)*(1-j/n*.7),0,7);
      cx.fillStyle=COL[t.r.p]; cx.globalAlpha=(1-j/n)*.9; cx.fill();}
    cx.globalAlpha=1;
    if(t.big){const[x,y]=pt(t.r.p,t.f); cx.shadowColor=COL[t.r.p]; cx.shadowBlur=30; cx.beginPath(); cx.arc(x,y,11,0,7); cx.fillStyle=INK; cx.fill(); cx.shadowBlur=0;}
    if(t.f>=1&&!t.gone){t.gone=true; if(!t.big) arrive(t); else t.cb&&t.cb();}
  }
  trains=trains.filter(t=>!t.gone);
  for(const s of rings){s.l-=.042*dt; cx.globalAlpha=Math.max(0,s.l); cx.strokeStyle=INK; cx.lineWidth=1.5; cx.beginPath(); cx.arc(s.x,s.y,6+10*(1-s.l),0,7); cx.stroke();}
  cx.globalAlpha=1; rings=rings.filter(s=>s.l>0);
  requestAnimationFrame(frame);
}
flap($("f-n"),"000");flap($("f-ok"),"0%");flap($("f-c"),"$0.00");flap($("f-c8"),"$0.00");flap($("f-cl"),"$0.00");
if(!reduce){setInterval(spawn,600); requestAnimationFrame(frame);}
else{ // static summary for reduced motion
  STREAM.forEach(r=>arrive({r})); requestAnimationFrame(frame);}

// ---------- ask ----------
const label={gsm8k:"Maths word problem",mmlu:"Exam question",open:"Open writing",code:"Code"};
let cur=0, mode="rec", timers=[];
EX.forEach((e,i)=>{const b=document.createElement("button");b.textContent=label[e.source];b.setAttribute("aria-pressed",i===0);
  b.onclick=()=>{cur=i;[...$("ex").children].forEach((x,j)=>x.setAttribute("aria-pressed",j===i));$("q").value=e.prompt;};$("ex").appendChild(b);});
$("q").value=EX[0].prompt;
const setMode=m=>{mode=m;$("m-rec").setAttribute("aria-pressed",m==="rec");$("m-live").setAttribute("aria-pressed",m==="live");};
$("m-rec").onclick=()=>setMode("rec"); $("m-live").onclick=()=>setMode("live");
$("go").onclick=route;

function render(el,text,final,untrusted){
  if(!final||!window.marked||(untrusted&&!window.DOMPurify)){el.textContent=text; const c=document.createElement("span");c.className="caret";if(!final)el.appendChild(c);return;}
  const m=[]; let t=text.replace(/\\\[|\\\]/g,"$$$$").replace(/\\\(|\\\)/g,"$$"); t=t.replace(/\$\$[\s\S]+?\$\$|\$[^$\n]+?\$/g,x=>{m.push(x);return "@@"+(m.length-1)+"@@";}); const h=marked.parse(t).replace(/@@(\d+)@@/g,(_,i)=>m[i]); el.innerHTML=untrusted?DOMPurify.sanitize(h,{FORBID_TAGS:["img","style"]}):h;  // no images: a steered answer could load any URL
  window.renderMathInElement&&renderMathInElement(el,{delimiters:[{left:"$$",right:"$$",display:true},{left:"$",right:"$",display:false}],throwOnError:false});
}
let pend, ctl, liveT=[], routeMs=null;  // routeMs: measured by the live /route call
const tierName=k=>TIERS.find(t=>t.k===k).name;
const esc=s=>String(s).replace(/[&<>"]/g,ch=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[ch]));
const toExamples=`<a href="#ex" onclick="document.querySelector('#ex button').focus()">Try one of the examples</a>, they replay recorded answers from all four models.`;
function reset(){ // stop whatever the last Route it started
  clearTimeout(pend); timers.forEach(clearInterval); timers=[]; liveT.forEach(clearInterval); liveT=[];
  ctl&&ctl.abort(); ctl=null; $("lanes").innerHTML=""; $("score").hidden=true; $("note").hidden=true;
  $("stage").hidden=false; $("stage").querySelector(".decision").hidden=false;
  $("conf").innerHTML=""; $("confTxt").textContent=""; $("dest").textContent="…";
}
function note(html){
  $("stage").querySelector(".decision").hidden=true; $("lanes").innerHTML=""; $("note").innerHTML=html; $("note").hidden=false;
}
function decide(pickK,pr){
  paused=true; focus=pickK;
  // the prompt becomes one big train
  trains.push({r:{p:pickK,q:$("q").value,t:1},f:0,v:1/90,big:true,cb:()=>{paused=false;focus=null;}});
  $("dest").textContent=tierName(pickK);
  if(pr) probs(pr);
}
function probs(pr){
  $("conf").innerHTML=["small","medium","large"].map(k=>`<i style="background:${COL[k==="medium"?"medium-eagle":k]}" data-w="${pr[k]*100}"></i>`).join("");
  setTimeout(()=>[...$("conf").children].forEach(i=>i.style.width=i.dataset.w+"%"),50);
  $("confTxt").textContent=`Small ${Math.round(pr.small*100)}%, Medium ${Math.round(pr.medium*100)}%, Large ${Math.round(pr.large*100)}%`;
}
function route(){
  reset();
  const text=$("q").value.trim(), i=EX.findIndex(e=>e.prompt.trim()===text);
  if(i>=0){ // an example's prompt: replay the recorded answers
    cur=i; [...$("ex").children].forEach((x,j)=>x.setAttribute("aria-pressed",j===i));
    const e=EX[i], pickK=e.pick==="medium"?"medium-eagle":e.pick;
    decide(pickK,e.probs);
    pend=setTimeout(()=>lanes(e,pickK), reduce?0:900);
  } else if(!text) note(`Type a prompt first, or pick an example. ${toExamples}`);
  else if(text.length>2000) note(`That prompt is ${text.length.toLocaleString()} characters; live runs take up to 2,000. ${toExamples}`);
  else if(!window.DEMO_API) note(`Live mode isn't connected right now, so typed prompts can't run. ${toExamples}`);
  else live(text);
  $("stage").scrollIntoView({behavior:reduce?"auto":"smooth",block:"start"});
}

// ---------- live: POST /live, read its event stream into two lanes (router's pick and large) ----------
async function live(text){
  const api=window.DEMO_API.replace(/\/$/,""), c=ctl=new AbortController(), post=p=>fetch(api+p,{method:"POST",
    headers:{"Content-Type":"application/json"},body:JSON.stringify({prompt:text}),signal:c.signal});
  routeMs=null;
  post("/route").then(r=>r.ok&&r.json()).then(j=>{if(!j||ctl!==c) return; probs(j.probs);
    routeMs=j.route_ms==null?null:Number(j.route_ms); $("lanes").querySelectorAll(".route-ms").forEach(e=>e.textContent=routeMs+" ms");}).catch(()=>{});
  let res;
  try{ res=await post("/live"); }catch(err){ if(ctl===c) note(`Couldn't reach the live API. ${toExamples}`); return; }
  if(!res.ok){
    const j=await res.json().catch(()=>({})), m=j.message??(typeof j.detail==="string"?j.detail:null);
    if(ctl!==c) return;
    if(res.status===429) note(`${esc(m||"The live demo limit is reached for today.")} ${toExamples}`);
    else if(res.status===422) note(`That prompt can't be sent: it needs 1 to 2,000 characters. ${toExamples}`);
    else note(`The live API returned an error (${res.status}). ${toExamples}`);
    return;
  }
  const L={pick:liveLane(0,true),large:liveLane(1,false)}, el=$("lanes");
  el.className="lanes n2"; el.append(L.pick.d,L.large.d);
  const on=ev=>{const ln=L[ev.lane]; if(!ln) return;
    if(ev.type==="tier"){ln.tier(ev.tier); if(ev.lane==="pick") decide(ev.tier);}
    else if(ev.type==="waiting") ln.wait();
    else if(ev.type==="token") ln.token(ev.text);
    else if(ev.type==="done") ln.done(ev);
    else if(ev.type==="error") ln.fail(ev.message);};
  try{
    const rd=res.body.getReader(), dec=new TextDecoder(); let buf="";
    for(;;){const {value,done}=await rd.read(); if(done) break; buf+=dec.decode(value,{stream:true});
      let k; while((k=buf.indexOf("\n\n"))>=0){const chunk=buf.slice(0,k); buf=buf.slice(k+2);
        for(const line of chunk.split("\n")) if(line.startsWith("data:")) on(JSON.parse(line.slice(5)));}}
  }catch(err){}
  if(ctl===c) for(const ln of Object.values(L)) if(!ln.fin) ln.fail("The stream ended before an answer came back.");
}
function liveLane(ix,isPick){
  const d=document.createElement("article"), t0=performance.now();
  d.className="lane"+(isPick?" picked":""); d.style.setProperty("--c","var(--dim)");
  d.innerHTML=`<div class="rail"><div class="tr"></div><div class="done">arrived</div></div>
    <div class="lane-head"><div><div class="lane-name">${isPick?"Router's pick":"Large"}</div><div class="lane-model"></div></div><span class="badge${isPick?"":" base"}">${isPick?"router's pick":"baseline"}, live</span></div>
    <div class="meters"><div class="meter"><div class="flap clk"></div><small>time</small></div><div class="meter"><div class="flap cst"></div><small>cost of this answer</small><small class="busy"></small></div></div>
    <div class="out" tabindex="0"></div><div class="verdict-stamp"></div><div class="why"></div>`;
  setTimeout(()=>d.classList.add("in"),ix*110);
  const q=s=>d.querySelector(s), out=q(".out"), tr=q(".tr"), secs=()=>(performance.now()-t0)/1000;
  const stamp=s=>{const st=q(".verdict-stamp"); st.className="verdict-stamp bad"; st.textContent=s; setTimeout(()=>st.classList.add("show"),30);};
  flap(q(".clk"),"0.0s"); flap(q(".cst"),"$0.00000");
  let k="large", text="";
  const ln={d,waiting:false,fin:false,
    tier(tier){k=tier; const t=TIERS.find(x=>x.k===tier); q(".lane-name").textContent=t.name; q(".lane-model").textContent=t.model; d.style.setProperty("--c",t.c);},
    token(s){ln.waiting=false; text+=s; render(out,text,false); out.scrollTop=out.scrollHeight;
      tr.style.left=`calc(${Math.min(.95,text.length/1200)} * (100% - 32px) + 10px)`;},  // ~300 tokens max, so ~1,200 characters
    done(raw){const ev=nums(raw); ln.end(); render(out,text,true,true); flap(q(".clk"),ev.latency_s.toFixed(1)+"s");
      flap(q(".cst"),ev.cost==null?"n/a":"$"+ev.cost.toFixed(5));
      if(k!=="large"&&ev.cost!=null) q(".busy").textContent=BUSY+": $"+(ev.cost/BUSY_CONCURRENCY).toFixed(5);
      tr.style.left=`calc(100% - 22px)`; q(".done").style.opacity=1; stamp("Not graded live");
      q(".why").innerHTML=breakdown(k,ev,routeMs); setTimeout(()=>q(".why").querySelectorAll(".tl i").forEach(i=>i.style.width=i.dataset.w+"%"),40);},
    fail(m){ln.end(); if(text) render(out,text,true,true); else out.textContent=""; stamp(m);},
    end(){ln.fin=true; ln.waiting=false; clearInterval(id);}};
  const gpu=()=>{if(ln.waiting&&!text) out.textContent=`GPU starting… ${Math.round(secs())} s`;};
  ln.wait=()=>{ln.waiting=true; gpu();};
  const id=setInterval(()=>{const s=secs(); if(((s*10)|0)%2===0) flap(q(".clk"),s.toFixed(1)+"s"); gpu();},100);
  liveT.push(id);
  return ln;
}
function lanes(e,pickK){
  timers.forEach(clearInterval); timers=[];
  const shown=mode==="rec"?TIERS:TIERS.filter(t=>t.k===pickK||t.k==="large");
  const el=$("lanes"); el.className="lanes n"+shown.length; el.innerHTML=""; $("score").hidden=true;
  let fin=0;
  shown.forEach((t,ix)=>{
    const L=e.lanes[t.k], d=document.createElement("article");
    d.className="lane"+(t.k===pickK?" picked":""); d.style.setProperty("--c",t.c);
    const tag=t.k===pickK?`<span class="badge">router's pick</span>`:t.k==="large"?`<span class="badge base">baseline</span>`:"";
    d.innerHTML=`<div class="rail"><div class="tr"></div><div class="done">arrived</div></div>
      <div class="lane-head"><div><div class="lane-name">${t.name}</div><div class="lane-model">${t.model}</div></div>${tag}</div>
      <div class="meters"><div class="meter"><div class="flap clk"></div><small>time</small></div><div class="meter"><div class="flap cst"></div><small>cost of this answer, idle GPU</small><small class="busy"></small></div></div>
      <div class="out" tabindex="0"></div><div class="verdict-stamp"></div><div class="why"></div>`;
    el.appendChild(d); setTimeout(()=>d.classList.add("in"),ix*110);
    const q=s=>d.querySelector(s), out=q(".out"), tr=q(".tr"), rail=q(".rail");
    const T=L.latency_s*1000, ttft=(L.ttft_s??.3)*1000, t0=performance.now()+ix*110;
    flap(q(".clk"),"0.0s"); flap(q(".cst"),"$0.00000");
    const finish=()=>{
      render(out,L.text,true); flap(q(".clk"),L.latency_s.toFixed(1)+"s"); flap(q(".cst"),"$"+L.cost.toFixed(5));
      q(".busy").textContent=t.k==="large"?"same at any load":BUSY+": $"+(L.cost/BUSY_CONCURRENCY).toFixed(5);
      tr.style.left=`calc(100% - 22px)`; q(".done").style.opacity=1;
      const st=q(".verdict-stamp"); st.className="verdict-stamp "+(L.correct?"ok":"bad"); st.textContent=L.correct?"Correct":"✗ Wrong"; setTimeout(()=>st.classList.add("show"),30);
      q(".why").innerHTML=breakdown(t.k,L); setTimeout(()=>q(".why").querySelectorAll(".tl i").forEach(i=>i.style.width=i.dataset.w+"%"),40);
      if(++fin===shown.length) score(e,shown,pickK);
    };
    if(reduce){finish();return;}
    let last=-1;
    const id=setInterval(()=>{
      const ms=performance.now()-t0; if(ms<0) return;
      const f=Math.max(0,Math.min(1,(ms-ttft)/(T-ttft))), n=Math.floor(f*L.text.length);
      tr.style.left=`calc(${Math.min(1,ms/T)} * (100% - 32px) + 10px)`;
      if(n!==last){render(out,L.text.slice(0,n),false); out.scrollTop=out.scrollHeight; last=n;}
      if(((ms/100)|0)%2===0){flap(q(".clk"),(Math.min(ms,T)/1000).toFixed(1)+"s"); flap(q(".cst"),"$"+(L.cost*Math.min(1,ms/T)).toFixed(5));}
      if(ms>=T){clearInterval(id);finish();}
    },60);
    timers.push(id);
  });
}
// server fields may arrive as strings: coerce, keeping null as null (Number(null) is 0)
const NUMS=["latency_s","ttft_s","tokens_in","tokens","cost"];
const nums=o=>({...o,...Object.fromEntries(NUMS.map(f=>[f,o[f]==null?null:Number(o[f])]))});
// live: routeMs is the real /route time (null until it arrives); recorded: undefined, so the benchmark's 14 ms
function breakdown(k,raw,routeMs){
  const L=nums(raw), live=routeMs!==undefined, route=live?(routeMs??0)/1000:.014;
  const rlab=live?`<span class="route-ms">${routeMs==null?"–":routeMs+" ms"}</span>`:"14 ms (benchmark)";
  const ttft=L.ttft_s??0, write=Math.max(0,L.latency_s-ttft), tot=route+L.latency_s;
  const seg=(w,c)=>`<i style="background:${c}" data-w="${w/tot*100}"></i>`;
  const n=v=>v??"–";
  const money=k==="large"?`${n(L.tokens_in)} tokens in × $0.15/M + ${n(L.tokens)} out × $0.60/M`:`${L.latency_s.toFixed(1)} s of an L4 GPU × $0.80/h`;
  return `<div class="tl">${seg(route,"var(--chalk)")}${seg(ttft,"color-mix(in srgb,var(--c) 45%,var(--deep))")}${seg(write,"var(--c)")}</div>
  <dl><div><dt>Routing</dt><dd>${rlab}</dd></div><div><dt>First word</dt><dd>${ttft.toFixed(2)} s</dd></div><div><dt>Writing</dt><dd>${write.toFixed(1)} s</dd></div>
  <div><dt>Tokens in / out</dt><dd>${n(L.tokens_in)} / ${n(L.tokens)}</dd></div><div><dt>Speed</dt><dd>${L.tokens==null?"–":Math.round(L.tokens/Math.max(write,.01))+" tok/s"}</dd></div><div><dt>1,000 like it</dt><dd>${L.cost==null?"–":perK(L.cost)}</dd></div></dl>
  <p class="how">${money}</p>`;
}
function score(e,shown,pickK){
  const b=$("score"); b.hidden=false;
  const mx=k=>Math.max(...shown.map(t=>e.lanes[t.k][k]));
  const grp=(title,k,fmt)=>`<div><h3>${title}</h3>${shown.map(t=>`<div class="bar-row" style="--c:${t.c}"><span>${t.name}</span><div class="bar"><i data-w="${e.lanes[t.k][k]/mx(k)*100}"></i></div><span>${fmt(e.lanes[t.k][k])}</span></div>`).join("")}</div>`;
  const corr=`<div><h3>Got it right</h3>${shown.map(t=>`<div class="bar-row" style="--c:${t.c}"><span>${t.name}</span><div class="bar"><i data-w="${e.lanes[t.k].correct?100:4}"></i></div><span>${e.lanes[t.k].correct?"yes":"no"}</span></div>`).join("")}</div>`;
  const p=e.lanes[pickK], g=e.lanes.large, r=p.cost/g.cost;
  const busy=p.cost/BUSY_CONCURRENCY, rb=busy/g.cost, both=p.correct&&g.correct;
  const say=pickK==="large"?`The router sent this one to the large model.`
    : `Estimated at ${BUSY_CONCURRENCY} requests sharing the GPU, the router's pick costs $${busy.toFixed(5)} against $${g.cost.toFixed(5)} for the large model, `
      +(rb<1?`${(1/rb).toFixed(1)}× cheaper`:`${rb.toFixed(1)}× more`)
      +(both?", and both got it right.":".")
      +(r>1?` With one request on the GPU it costs ${r.toFixed(1)}× more, because the GPU sits idle between tokens.`:` Even with one request on the GPU it costs ${(1/r).toFixed(1)}× less.`);
  b.innerHTML=grp("Cost per 1,000 answers","cost",perK)+grp("Time to full answer","latency_s",v=>v.toFixed(1)+" s")+corr+`<p class="say">${say}</p>`;
  setTimeout(()=>b.querySelectorAll("i[data-w]").forEach(i=>i.style.width=Math.max(1.5,i.dataset.w)+"%"),40);
}


window.wireGlow && wireGlow();
}, () => {});  // core.js already shows the load error
})();
