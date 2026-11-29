(function(){
  const c=document.getElementById("stars"), x=c.getContext("2d"), still=matchMedia("(prefers-reduced-motion: reduce)").matches;
  let w,h,stars=[]; const dpr=Math.min(2,devicePixelRatio||1);
  function size(){ w=innerWidth; h=innerHeight; c.width=w*dpr; c.height=h*dpr; x.setTransform(dpr,0,0,dpr,0,0);
    stars=Array.from({length:Math.round(w*h/5200)},()=>({x:Math.random()*w,y:Math.random()*h,r:Math.random()<.92?Math.random()*.9+.3:Math.random()*1.2+1,
      v:Math.random()*.05+.01,p:Math.random()*6.28,s:Math.random()*.8+.4})); }
  function draw(t){ x.clearRect(0,0,w,h);
    for(const s of stars){ if(!still){ s.x-=s.v; if(s.x<-2) s.x=w+2; }
      const a=still?.7:.45+.55*Math.abs(Math.sin(t/1000*s.s+s.p));
      x.globalAlpha=a; x.fillStyle="#EDEFF2"; x.beginPath(); x.arc(s.x,s.y,s.r,0,6.283); x.fill(); }
    x.globalAlpha=1; if(!still) requestAnimationFrame(draw); }
  addEventListener("resize",size); size(); requestAnimationFrame(draw);
})();


// Stardust: a burst from the slider handle and the newly lit GPU slot each time the load goes up.
(function(){
  const c=document.getElementById("dust"), x=c.getContext("2d"), range=document.getElementById("conc"), slots=document.getElementById("slots");
  if(!range||matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  const dpr=Math.min(2,devicePixelRatio||1), COLS=["#FFFFFF","#EDEFF2","#7C9EF0","#AFC4FF"];
  let ps=[], run=false, last=+range.value;
  function size(){ c.width=innerWidth*dpr; c.height=innerHeight*dpr; x.setTransform(dpr,0,0,dpr,0,0); }
  addEventListener("resize",size); size();
  function thumb(){ const r=range.getBoundingClientRect(), f=(range.value-range.min)/(range.max-range.min); return [r.left+8+f*(r.width-16), r.top+r.height/2]; }
  function emit(px,py,n,spread){
    for(let i=0;i<n;i++){ const a=-Math.PI/2+(Math.random()-.5)*spread, v=.6+Math.random()*2.4;
      ps.push({x:px+(Math.random()-.5)*10,y:py+(Math.random()-.5)*6,vx:Math.cos(a)*v,vy:Math.sin(a)*v,
        r:Math.random()<.85?Math.random()*1.3+.4:Math.random()*1.6+1.4, life:1, decay:.006+Math.random()*.012,
        tw:Math.random()*6.28, col:COLS[(Math.random()*COLS.length)|0]}); }
    if(!run){ run=true; requestAnimationFrame(tick); }
  }
  function tick(){
    x.clearRect(0,0,innerWidth,innerHeight);
    for(const p of ps){ p.x+=p.vx; p.y+=p.vy; p.vx*=.985; p.vy=p.vy*.985-.012; p.life-=p.decay; p.tw+=.25;
      const a=Math.max(0,p.life)*(.55+.45*Math.sin(p.tw));
      x.globalAlpha=a; x.fillStyle=p.col; x.beginPath(); x.arc(p.x,p.y,p.r,0,6.283); x.fill();
      if(p.r>1.4){ x.globalAlpha=a*.35; x.fillRect(p.x-p.r*3,p.y-.4,p.r*6,.8); x.fillRect(p.x-.4,p.y-p.r*3,.8,p.r*6); } }
    x.globalAlpha=1; ps=ps.filter(p=>p.life>0);
    if(ps.length) requestAnimationFrame(tick); else { run=false; x.clearRect(0,0,innerWidth,innerHeight); }
  }
  range.addEventListener("input",()=>{
    const v=+range.value, up=v>last, [tx,ty]=thumb();
    if(up){ for(let k=last;k<v;k++){ const sl=slots&&slots.children[k]; if(sl){ const r=sl.getBoundingClientRect(); emit(r.left+r.width/2,r.top+r.height/2,26,Math.PI*1.1); } }
            emit(tx,ty,34+(v-last)*10,Math.PI*.9); }
    else emit(tx,ty,8,Math.PI*.6);
    last=v;
  });
})();


// Spotlight that follows the pointer on table cells and text panels; row/column crosshair on the matrix;
// accuracy counts up once when the matrix scrolls into view.
(function(){
  const still=matchMedia("(prefers-reduced-motion: reduce)").matches;
  function wire(){
    document.querySelectorAll(".matrix .cell,.stats>div,.hair>div,.hair>li,.notes>div").forEach(el=>{
      if(el.classList.contains("glow")) return; el.classList.add("glow");
      el.addEventListener("pointermove",e=>{const r=el.getBoundingClientRect(); el.style.setProperty("--mx",(e.clientX-r.left)+"px"); el.style.setProperty("--my",(e.clientY-r.top)+"px");});
    });
    const m=document.getElementById("matrix"); if(!m||m.dataset.wired) return; m.dataset.wired=1;
    const cols=getComputedStyle(m).gridTemplateColumns.split(" ").length;
    const kids=[...m.children];
    kids.forEach((el,i)=>{ if(!el.classList.contains("cell")) return;
      el.addEventListener("pointerenter",()=>{ const r=Math.floor(i/cols), c=i%cols;
        kids.forEach((k,j)=>{ if(j!==i&&(Math.floor(j/cols)===r||j%cols===c)) k.classList.add("xhl"); }); });
      el.addEventListener("pointerleave",()=>kids.forEach(k=>k.classList.remove("xhl")));
    });
    if(still) return;
    new IntersectionObserver((es,o)=>es.forEach(en=>{ if(!en.isIntersecting) return; o.disconnect();
      m.querySelectorAll(".acc").forEach((a,i)=>{ const v=parseInt(a.textContent); if(isNaN(v)) return; const t0=performance.now()+i*25;
        (function up(now){ const f=Math.max(0,Math.min(1,(now-t0)/900)), e=1-Math.pow(1-f,3); a.textContent=Math.round(v*e)+"%"; if(f<1) requestAnimationFrame(up); })(performance.now()); });
    }),{threshold:.25}).observe(m);
  }
  window.wireGlow=wire;  // called once demo.json has built the matrix
})();
