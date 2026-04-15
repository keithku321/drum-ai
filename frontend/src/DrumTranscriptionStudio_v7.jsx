import { useState, useRef, useEffect, useCallback, useReducer } from "react";

// ═══════════════════════════════════════════════════════════════════════════
//  GEOMETRY
// ═══════════════════════════════════════════════════════════════════════════
const LS          = 13;
const STAFF_TOP   = 68;
const R           = 5.2;
const XS          = 5.2;
const STEM_LEN    = 38;
const LEFT_MARGIN = 92;
const SCORE_H     = 180;
const WAVE_H      = 56;
const TOTAL_H     = SCORE_H + WAVE_H;
const MIN_W       = 820;
const BASE_PPB    = 96;
const FFT_SIZE    = 2048;
const HIT_RADIUS  = 14;

const DRUM_ORDER = ["crash","closedHiHat","openHiHat","ride","tom1","tom2","snare","floorTom","bassDrum"];

// ═══════════════════════════════════════════════════════════════════════════
//  NOTATION MAP  (MuseScore 4)
// ═══════════════════════════════════════════════════════════════════════════
function getNotePosition(drumType) {
  const line  = n => STAFF_TOP + LS * (n - 1);
  const space = n => STAFF_TOP + LS * (n - 1) - LS / 2;
  return ({
    snare:       { y: space(3),         noteType:"standard", stemDir:"up"   },
    tom1:        { y: space(2),         noteType:"standard", stemDir:"up"   },
    tom2:        { y: line(2),          noteType:"standard", stemDir:"up"   },
    floorTom:    { y: line(4),          noteType:"standard", stemDir:"up"   },
    bassDrum:    { y: space(5),         noteType:"standard", stemDir:"down" },
    closedHiHat: { y: space(1),         noteType:"x",        stemDir:"up"   },
    openHiHat:   { y: space(1),         noteType:"xcircle",  stemDir:"up"   },
    crash:       { y: STAFF_TOP-LS*1.5, noteType:"star",     stemDir:"up",  ledger:true },
    ride:        { y: line(1),          noteType:"diamond",  stemDir:"up"   },
  })[drumType] ?? null;
}

function yToDrumType(y) {
  let best = "snare", minD = Infinity;
  DRUM_ORDER.forEach(d => {
    const p = getNotePosition(d); if (!p) return;
    const dist = Math.abs(y - p.y);
    if (dist < minD) { minD = dist; best = d; }
  });
  return best;
}

// ═══════════════════════════════════════════════════════════════════════════
//  COORDINATE FORMULA
// ═══════════════════════════════════════════════════════════════════════════
function timestampToX(ms, bpm, ppb = BASE_PPB, lm = LEFT_MARGIN) {
  return lm + ms * (bpm / 60_000) * ppb;
}
function xToTimestamp(x, bpm, ppb = BASE_PPB, lm = LEFT_MARGIN) {
  return Math.max(0, (x - lm) / ((bpm / 60_000) * ppb));
}

// ═══════════════════════════════════════════════════════════════════════════
//  UNDO / REDO  (max 40 snapshots)
// ═══════════════════════════════════════════════════════════════════════════
function useUndoRedo(notes, dispatch) {
  const undoStack = useRef([]);
  const redoStack = useRef([]);
  const pushUndo  = useCallback(prev => {
    undoStack.current = [...undoStack.current.slice(-39), prev];
    redoStack.current = [];
  }, []);
  const undo = useCallback(cur => {
    if (!undoStack.current.length) return;
    const prev = undoStack.current.at(-1);
    undoStack.current = undoStack.current.slice(0,-1);
    redoStack.current = [...redoStack.current, cur];
    dispatch({ type:"REPLACE", notes:prev });
  }, [dispatch]);
  const redo = useCallback(cur => {
    if (!redoStack.current.length) return;
    const next = redoStack.current.at(-1);
    redoStack.current = redoStack.current.slice(0,-1);
    undoStack.current = [...undoStack.current, cur];
    dispatch({ type:"REPLACE", notes:next });
  }, [dispatch]);
  return {
    pushUndo, undo, redo,
    canUndo: () => undoStack.current.length > 0,
    canRedo: () => redoStack.current.length > 0,
  };
}

// ═══════════════════════════════════════════════════════════════════════════
//  INTERACTION STATE FACTORIES
// ═══════════════════════════════════════════════════════════════════════════
const mkDrag   = () => ({ active:false, noteIds:new Set(), origNotes:new Map(), startX:0, startY:0, currentX:0, currentY:0, mode:"free", modeLockedIn:false, deltaMs:0, newDrumType:null });
const mkRubber = () => ({ active:false, startX:0, startY:0, currentX:0, currentY:0 });
const mkHover  = () => ({ noteId:null });

// ═══════════════════════════════════════════════════════════════════════════
//  CANVAS DRAWING UTILITIES
// ═══════════════════════════════════════════════════════════════════════════
const DRUM_COLOR = { snare:"#334155",tom1:"#92400e",tom2:"#c2810d",floorTom:"#d97706",bassDrum:"#1e293b",closedHiHat:"#1d4ed8",openHiHat:"#7c3aed",crash:"#dc2626",ride:"#059669" };
const DRUM_FULL  = { snare:"Snare",tom1:"Tom 1",tom2:"Tom 2",floorTom:"Floor Tom",bassDrum:"Bass Drum",closedHiHat:"Cl.HH",openHiHat:"Op.HH",crash:"Crash",ride:"Ride" };

function drawNoteGlyph(ctx, x, drumType, opts={}) {
  const { alpha=1, col:overrideCol, stemLen=STEM_LEN } = opts;
  const p = getNotePosition(drumType); if (!p) return;
  const { y, noteType, stemDir, ledger } = p;
  const col = overrideCol ?? DRUM_COLOR[drumType] ?? "#333";
  ctx.save(); ctx.globalAlpha=alpha; ctx.strokeStyle=col; ctx.fillStyle=col;
  if (ledger) { ctx.lineWidth=1.2; ctx.beginPath(); ctx.moveTo(x-R*1.9,y); ctx.lineTo(x+R*1.9,y); ctx.stroke(); }
  if (noteType!=="star") {
    ctx.lineWidth=1.5; ctx.beginPath();
    stemDir==="up"?(ctx.moveTo(x+R*.85,y),ctx.lineTo(x+R*.85,y-stemLen)):(ctx.moveTo(x-R*.85,y),ctx.lineTo(x-R*.85,y+stemLen));
    ctx.stroke();
  }
  switch(noteType){
    case"standard": ctx.beginPath();ctx.ellipse(x,y,R,R*.72,-0.28,0,Math.PI*2);ctx.fill();break;
    case"x":        ctx.lineWidth=2;ctx.beginPath();ctx.moveTo(x-XS,y-XS);ctx.lineTo(x+XS,y+XS);ctx.moveTo(x+XS,y-XS);ctx.lineTo(x-XS,y+XS);ctx.stroke();break;
    case"xcircle":  {const s=XS*.72;ctx.lineWidth=1.4;ctx.beginPath();ctx.arc(x,y,R*1.55,0,Math.PI*2);ctx.stroke();ctx.lineWidth=2;ctx.beginPath();ctx.moveTo(x-s,y-s);ctx.lineTo(x+s,y+s);ctx.moveTo(x+s,y-s);ctx.lineTo(x-s,y+s);ctx.stroke();break;}
    case"star":     ctx.lineWidth=2.2;for(let i=0;i<6;i++){const a=i*Math.PI/3,sr=R*1.35;ctx.beginPath();ctx.moveTo(x-sr*Math.cos(a),y-sr*Math.sin(a));ctx.lineTo(x+sr*Math.cos(a),y+sr*Math.sin(a));ctx.stroke();}break;
    case"diamond":  ctx.lineWidth=1.5;ctx.beginPath();ctx.moveTo(x,y-R*1.35);ctx.lineTo(x+R*1.35,y);ctx.lineTo(x,y+R*1.35);ctx.lineTo(x-R*1.35,y);ctx.closePath();ctx.stroke();break;
  }
  ctx.restore();
}

// ── Score canvas (static layer) ────────────────────────────────────────────
function renderScoreCanvas({ canvas, notes, bpm, ppb, selectedIds=new Set(), draggingIds=new Set(), showQuantGrid=false, subdivision=4, confThreshold=0 }) {
  if(!canvas)return 0;
  const ctx=canvas.getContext("2d");
  const maxX=notes.length?Math.max(...notes.map(n=>timestampToX(n.timestamp,bpm,ppb))):0;
  const W=Math.max(MIN_W,maxX+180); canvas.width=W; canvas.height=SCORE_H;
  ctx.fillStyle="#fffef8"; ctx.fillRect(0,0,W,SCORE_H);
  ctx.strokeStyle="rgba(200,175,110,0.05)"; ctx.lineWidth=1;
  for(let y=0;y<SCORE_H;y+=3){ctx.beginPath();ctx.moveTo(0,y);ctx.lineTo(W,y);ctx.stroke();}
  const mpb=60_000/bpm;
  ctx.strokeStyle="rgba(180,140,70,0.08)"; ctx.lineWidth=1; ctx.setLineDash([3,4]);
  for(let t=mpb;;t+=mpb){const x=timestampToX(t,bpm,ppb);if(x>W)break;ctx.beginPath();ctx.moveTo(x,STAFF_TOP-LS*2.5);ctx.lineTo(x,STAFF_TOP+LS*5);ctx.stroke();}
  ctx.setLineDash([]);
  if(showQuantGrid){const mps=mpb/subdivision;ctx.strokeStyle="rgba(99,102,241,0.22)";ctx.lineWidth=0.8;ctx.setLineDash([2,6]);for(let t=mps;;t+=mps){const x=timestampToX(t,bpm,ppb);if(x>W)break;ctx.beginPath();ctx.moveTo(x,STAFF_TOP-2);ctx.lineTo(x,STAFF_TOP+LS*4+2);ctx.stroke();}ctx.setLineDash([]);}
  ctx.strokeStyle="#2c2010"; ctx.lineWidth=1.1;
  for(let i=0;i<5;i++){const y=STAFF_TOP+i*LS;ctx.beginPath();ctx.moveTo(LEFT_MARGIN-20,y);ctx.lineTo(W-12,y);ctx.stroke();}
  ctx.lineWidth=2.2;ctx.beginPath();ctx.moveTo(LEFT_MARGIN-20,STAFF_TOP);ctx.lineTo(LEFT_MARGIN-20,STAFF_TOP+LS*4);ctx.stroke();
  ctx.fillStyle="#2c2010";ctx.fillRect(12,STAFF_TOP,5,LS*4);ctx.fillRect(22,STAFF_TOP,5,LS*4);
  ctx.font=`bold ${LS*2}px 'Times New Roman',serif`;ctx.textAlign="center";ctx.textBaseline="middle";
  ctx.fillText("4",52,STAFF_TOP+LS);ctx.fillText("4",52,STAFF_TOP+LS*3);
  ctx.strokeStyle="#2c2010"; ctx.lineWidth=1.2;
  for(let t=mpb*4;;t+=mpb*4){const x=timestampToX(t,bpm,ppb);if(x>W)break;ctx.beginPath();ctx.moveTo(x,STAFF_TOP);ctx.lineTo(x,STAFF_TOP+LS*4);ctx.stroke();}
  ctx.fillStyle="rgba(160,120,50,0.42)";ctx.font="8px monospace";ctx.textAlign="center";
  for(let t=0,i=1;;t+=mpb,i++){const x=timestampToX(t,bpm,ppb);if(x>W)break;ctx.fillText(i,x,STAFF_TOP-LS*2);}
  [...notes].sort((a,b)=>a.timestamp-b.timestamp).forEach(n=>{
    const x=timestampToX(n.timestamp,bpm,ppb);
    const isSel=selectedIds.has(n.id), isDrag=draggingIds.has(n.id);
    const confAlpha = Math.max(0.2, Math.min(1, n.conf??1));
    const belowThresh = (n.conf??1) < confThreshold;
    drawNoteGlyph(ctx,x,n.drumType,{
      alpha:  belowThresh ? 0.12 : isDrag ? 0.22 : confAlpha,
      col:    isSel ? "#ef4444" : belowThresh ? "#475569" : undefined,
      stemLen:STEM_LEN*(0.55+Math.max(0.3,Math.min(1,n.conf??1))*0.45),
    });
  });
  const ex=W-12;
  ctx.strokeStyle="#2c2010";
  ctx.lineWidth=1.5;ctx.beginPath();ctx.moveTo(ex-5,STAFF_TOP);ctx.lineTo(ex-5,STAFF_TOP+LS*4);ctx.stroke();
  ctx.lineWidth=4;ctx.beginPath();ctx.moveTo(ex,STAFF_TOP);ctx.lineTo(ex,STAFF_TOP+LS*4);ctx.stroke();
  return W;
}

// ── Waveform canvas ────────────────────────────────────────────────────────
function renderWaveform(canvas, audioBuf, bpm, ppb, cursorMs, isPlaying) {
  if(!canvas||!audioBuf)return;
  const ctx=canvas.getContext("2d"),W=canvas.width,H=canvas.height;
  const sr=audioBuf.sampleRate,data=audioBuf.getChannelData(0),mid=H/2;
  ctx.fillStyle="#f5f0e8";ctx.fillRect(0,0,W,H);
  ctx.strokeStyle="rgba(180,150,90,0.2)";ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(0,mid);ctx.lineTo(W,mid);ctx.stroke();
  const mpb=60_000/bpm;
  ctx.strokeStyle="rgba(180,140,70,0.12)";ctx.lineWidth=1;
  for(let t=0;;t+=mpb){const x=timestampToX(t,bpm,ppb);if(x>W)break;ctx.beginPath();ctx.moveTo(x,0);ctx.lineTo(x,H);ctx.stroke();}
  const cx=cursorMs>0?timestampToX(cursorMs,bpm,ppb):-1;
  for(let px=LEFT_MARGIN;px<W;px++){
    const mlo=xToTimestamp(px,bpm,ppb),mhi=xToTimestamp(px+1,bpm,ppb);
    const slo=Math.max(0,Math.floor(mlo/1000*sr)),shi=Math.min(data.length-1,Math.ceil(mhi/1000*sr));
    let mn=0,mx=0;
    for(let i=slo;i<=shi;i++){if(data[i]<mn)mn=data[i];if(data[i]>mx)mx=data[i];}
    const yMax=mid-mx*mid*.88,barH=Math.max(1,(mx-mn)*mid*.88);
    const dist=Math.abs(px-cx);
    ctx.fillStyle=(isPlaying&&dist<80)?`rgba(245,158,11,${0.5+((80-dist)/80)*0.45})`:"rgba(100,70,30,0.42)";
    ctx.fillRect(px,yMax,1,barH);
  }
  ctx.fillStyle="#f5f0e8";ctx.fillRect(0,0,LEFT_MARGIN-2,H);
  ctx.fillStyle="rgba(150,110,50,0.4)";ctx.font="8px monospace";ctx.textAlign="left";ctx.fillText("AUDIO",4,mid+4);
}

// ── Overlay canvas (60fps: cursor + drag ghost + rubber-band + hover) ──────
function drawOverlay(canvas, { cursorMs, bpm, ppb, loopPoints, recElapsed, drag, hover, rubber, notes, editMode, drawDrumType, mousePos }) {
  if(!canvas)return;
  const ctx=canvas.getContext("2d"); const W=canvas.width,H=canvas.height;
  ctx.clearRect(0,0,W,H);

  // Loop region
  if(loopPoints){
    const xa=timestampToX(loopPoints.a,bpm,ppb),xb=timestampToX(loopPoints.b,bpm,ppb);
    ctx.fillStyle="rgba(99,102,241,0.07)";ctx.fillRect(xa,0,xb-xa,H);
    ctx.strokeStyle="rgba(99,102,241,0.4)";ctx.lineWidth=1.5;ctx.setLineDash([4,3]);
    [xa,xb].forEach(lx=>{ctx.beginPath();ctx.moveTo(lx,0);ctx.lineTo(lx,H);ctx.stroke();});
    ctx.setLineDash([]);
  }

  // Recording head
  if(recElapsed>0){
    const rx=timestampToX(recElapsed,bpm,ppb);
    ctx.save();ctx.strokeStyle="rgba(59,130,246,0.65)";ctx.lineWidth=1.2;ctx.setLineDash([3,4]);
    ctx.beginPath();ctx.moveTo(rx,0);ctx.lineTo(rx,H);ctx.stroke();ctx.setLineDash([]);ctx.restore();
  }

  // Hover ring
  if(hover.noteId!==null){
    const n=notes.find(x=>x.id===hover.noteId);
    if(n){const p=getNotePosition(n.drumType);if(p){const hx=timestampToX(n.timestamp,bpm,ppb);ctx.save();ctx.strokeStyle=DRUM_COLOR[n.drumType]??"#aaa";ctx.lineWidth=1.5;ctx.globalAlpha=0.5;ctx.beginPath();ctx.arc(hx,p.y,R+5,0,Math.PI*2);ctx.stroke();ctx.globalAlpha=0.15;ctx.fillStyle=DRUM_COLOR[n.drumType]??"#aaa";ctx.fill();ctx.restore();}}
  }

  // Draw mode ghost — preview note at mouse position
  if(editMode==="draw" && mousePos){
    const{cx,cy}=mousePos;
    if(cx>LEFT_MARGIN){
      const ghostDrum=drawDrumType;
      const p=getNotePosition(ghostDrum);
      if(p){
        // Crosshair guides
        ctx.save();ctx.strokeStyle="rgba(34,197,94,0.3)";ctx.lineWidth=1;ctx.setLineDash([4,5]);
        ctx.beginPath();ctx.moveTo(cx,0);ctx.lineTo(cx,SCORE_H);ctx.stroke();
        ctx.beginPath();ctx.moveTo(LEFT_MARGIN-20,p.y);ctx.lineTo(W-12,p.y);ctx.stroke();
        ctx.setLineDash([]);
        drawNoteGlyph(ctx,cx,ghostDrum,{alpha:0.45,col:"#22c55e"});
        // Label
        ctx.globalAlpha=0.85;ctx.fillStyle="#14532d";ctx.font="9px monospace";ctx.textAlign="left";
        ctx.fillText(`✏ ${DRUM_FULL[ghostDrum]}  ${(xToTimestamp(cx,bpm,ppb)/1000).toFixed(3)}s`,cx+8,p.y-9);
        ctx.restore();
      }
    }
  }

  // Rubber-band
  if(rubber.active){
    const rx=Math.min(rubber.startX,rubber.currentX),ry=Math.min(rubber.startY,rubber.currentY);
    const rw=Math.abs(rubber.currentX-rubber.startX),rh=Math.abs(rubber.currentY-rubber.startY);
    ctx.save();ctx.strokeStyle="rgba(99,102,241,0.8)";ctx.lineWidth=1.2;ctx.setLineDash([4,3]);
    ctx.strokeRect(rx,ry,rw,rh);ctx.fillStyle="rgba(99,102,241,0.06)";ctx.fillRect(rx,ry,rw,rh);
    ctx.setLineDash([]);ctx.restore();
  }

  // Drag ghosts
  if(drag.active&&drag.modeLockedIn){
    const mode=drag.mode;
    drag.origNotes.forEach((orig,id)=>{
      const newTs  = mode==="repitch"?orig.timestamp:Math.max(0,orig.timestamp+drag.deltaMs);
      const newDrum= (mode==="repitch"&&drag.noteIds.size===1)?(drag.newDrumType??orig.drumType):orig.drumType;
      const gx=timestampToX(newTs,bpm,ppb);
      const ghostPos=getNotePosition(newDrum);if(!ghostPos)return;
      if(mode==="repitch"||mode==="free"){ctx.save();ctx.strokeStyle=`${DRUM_COLOR[newDrum]??"#aaa"}55`;ctx.lineWidth=1;ctx.setLineDash([3,5]);ctx.beginPath();ctx.moveTo(LEFT_MARGIN-20,ghostPos.y);ctx.lineTo(W-12,ghostPos.y);ctx.stroke();ctx.setLineDash([]);ctx.restore();}
      if(mode==="retime"||mode==="free"){ctx.save();ctx.strokeStyle="rgba(239,68,68,0.2)";ctx.lineWidth=1;ctx.setLineDash([4,5]);ctx.beginPath();ctx.moveTo(gx,0);ctx.lineTo(gx,SCORE_H);ctx.stroke();ctx.setLineDash([]);ctx.restore();}
      drawNoteGlyph(ctx,gx,newDrum,{alpha:0.92,col:DRUM_COLOR[newDrum]});
      if(drag.noteIds.size===1){
        ctx.save();ctx.globalAlpha=0.9;
        const lbl=`${DRUM_FULL[newDrum]} · ${(newTs/1000).toFixed(3)}s`;
        ctx.font="9px monospace";const lw=ctx.measureText(lbl).width+12;
        const lx=Math.min(gx+10,W-lw-4),ly=ghostPos.y-20;
        ctx.fillStyle="#1e293b";ctx.beginPath();ctx.rect(lx,ly,lw,16);ctx.fill();
        ctx.fillStyle="#f0fdf4";ctx.textAlign="left";ctx.fillText(lbl,lx+6,ly+11);
        ctx.restore();
      }
    });
    if(drag.noteIds.size>1){ctx.save();ctx.fillStyle="rgba(239,68,68,0.85)";ctx.font="bold 11px monospace";ctx.textAlign="center";ctx.fillText(`${drag.noteIds.size} notes`,drag.currentX,drag.currentY-18);ctx.restore();}
  }

  // Playback cursor
  const cx2=timestampToX(cursorMs,bpm,ppb);
  const grd=ctx.createLinearGradient(cx2-16,0,cx2+16,0);
  grd.addColorStop(0,"rgba(239,68,68,0)");grd.addColorStop(0.5,"rgba(239,68,68,0.11)");grd.addColorStop(1,"rgba(239,68,68,0)");
  ctx.fillStyle=grd;ctx.fillRect(cx2-16,0,32,H);
  ctx.strokeStyle="rgba(239,68,68,0.88)";ctx.lineWidth=1.5;ctx.beginPath();ctx.moveTo(cx2,0);ctx.lineTo(cx2,H);ctx.stroke();
  ctx.fillStyle="#ef4444";ctx.beginPath();ctx.moveTo(cx2-7,0);ctx.lineTo(cx2+7,0);ctx.lineTo(cx2,13);ctx.closePath();ctx.fill();
  ctx.beginPath();ctx.arc(cx2,H-5,4,0,Math.PI*2);ctx.fill();
  ctx.fillStyle="rgba(239,68,68,0.65)";ctx.font="9px 'Courier New',monospace";ctx.textAlign="left";
  ctx.fillText(`${(cursorMs/1000).toFixed(3)}s`,cx2+9,11);
}

function drawSpectrum(ctx,fd,wd,W,H){
  ctx.fillStyle="#030a04";ctx.fillRect(0,0,W,H);
  for(let y=0;y<H;y+=2){ctx.fillStyle="rgba(0,0,0,0.15)";ctx.fillRect(0,y,W,1);}
  const bW=W/fd.length;
  for(let i=0;i<fd.length;i++){const v=fd[i]/255,h=v*H;const g=ctx.createLinearGradient(0,H-h,0,H);g.addColorStop(0,`rgba(74,222,128,${.9*v})`);g.addColorStop(1,"rgba(21,128,61,0.3)");ctx.fillStyle=g;ctx.fillRect(i*bW,H-h,Math.max(bW-.5,1),h);}
  if(wd?.length){ctx.save();ctx.strokeStyle="rgba(134,239,172,0.45)";ctx.lineWidth=1;ctx.beginPath();for(let i=0;i<wd.length;i++){const x=(i/wd.length)*W,y=((wd[i]/128)-1)*H*.22+H*.13;i===0?ctx.moveTo(x,y):ctx.lineTo(x,y);}ctx.stroke();ctx.restore();}
}

// ═══════════════════════════════════════════════════════════════════════════
//  AUDIO ANALYSIS
// ═══════════════════════════════════════════════════════════════════════════
const BANDS={sub:{lo:30,hi:100},bass:{lo:100,hi:250},low_mid:{lo:250,hi:900},high_mid:{lo:900,hi:4000},presence:{lo:4000,hi:8000},air:{lo:8000,hi:20000}};
function hzToBin(hz,sr){return Math.round(hz/(sr/FFT_SIZE));}
function bandEnergy(fd,lo,hi,sr){const lb=hzToBin(lo,sr),hb=Math.min(hzToBin(hi,sr),fd.length-1);if(hb<=lb)return 0;let s=0;for(let i=lb;i<=hb;i++)s+=fd[i];return s/(hb-lb+1);}
function classifyDrumType(fd,be,sr){
  const{sub,bass,low_mid,high_mid,presence,air}=be,tot=(sub+bass+low_mid+high_mid+presence+air)+1e-6;
  const sR=(sub+bass)/tot,mR=(low_mid+high_mid)/tot,hR=(presence+air)/tot,aR=air/tot;
  let wS=0,eS=0;for(let i=0;i<fd.length;i++){wS+=i*fd[i];eS+=fd[i];}
  const cent=eS>0?(wS/eS)*(sr/FFT_SIZE):0;
  if(sR>0.45&&cent<400)return{drumType:"bassDrum",conf:sR};
  if(aR>0.40&&(sub+bass)>15)return{drumType:"crash",conf:aR};
  if(hR>0.55&&cent>5000)return{drumType:"closedHiHat",conf:hR};
  if(hR>0.40&&cent>3500)return{drumType:"openHiHat",conf:hR};
  if(presence>40&&aR>0.20&&cent>2500)return{drumType:"ride",conf:presence/255};
  if(mR>0.40&&hR>0.15&&cent>800)return{drumType:"snare",conf:mR};
  if(mR>0.55&&cent>400&&cent<1000)return{drumType:"tom1",conf:mR};
  if(mR>0.45&&cent<600)return{drumType:"floorTom",conf:mR};
  return{drumType:"snare",conf:0.3};
}
class OnsetDetector{
  constructor(){this._pm={low:0,mid:0,high:0};this._lh={low:-Infinity,mid:-Infinity,high:-Infinity};}
  analyze(fd,sr,thr,now){
    const be={};Object.entries(BANDS).forEach(([k,d])=>{be[k]=bandEnergy(fd,d.lo,d.hi,sr);});
    const mc={low:be.sub+be.bass,mid:be.low_mid+be.high_mid,high:be.presence+be.air};
    let bm=null,bd=0;
    Object.entries(mc).forEach(([k,e])=>{const d=e-this._pm[k],t=thr[k]??30;if(d>t&&now-this._lh[k]>120&&d>bd){bd=d;bm=k;}});
    Object.entries(mc).forEach(([k,e])=>{this._pm[k]=this._pm[k]*.6+e*.4;});
    if(bm){this._lh[bm]=now;const r=classifyDrumType(fd,be,sr);return{fired:true,...r,be};}
    return{fired:false,be};
  }
}

// ── File transcription (stores decoded buffer for re-transcribe) ────────────
async function loadAndTranscribe({file,bpm,sensitivity,audioBufRef,onNote,onProgress,onDone,cancelRef}){
  const ab=await file.arrayBuffer();
  const ctx=new(window.AudioContext||window.webkitAudioContext)({sampleRate:44100});
  const audioBuf=await ctx.decodeAudioData(ab);audioBufRef.current=audioBuf;
  await transcribeAudioBuffer({audioBuf,bpm,sensitivity,onNote,onProgress,onDone,cancelRef,ctx});
}

// ── ⑨ RE-TRANSCRIBE: runs analysis on existing AudioBuffer (no re-upload) ──
async function transcribeAudioBuffer({audioBuf,bpm,sensitivity,onNote,onProgress,onDone,cancelRef,ctx:existingCtx}){
  const ctx=existingCtx??new(window.AudioContext||window.webkitAudioContext)({sampleRate:44100});
  const an=ctx.createAnalyser();an.fftSize=FFT_SIZE;an.smoothingTimeConstant=0.55;
  const src=ctx.createBufferSource();src.buffer=audioBuf;src.connect(an);
  const fd=new Uint8Array(an.frequencyBinCount),det=new OnsetDetector(),t0=ctx.currentTime;
  src.start(t0);let id=0;
  return new Promise(res=>{
    function tick(){
      if(cancelRef?.current){src.stop();ctx.close();res();return;}
      const ms=(ctx.currentTime-t0)*1000;
      onProgress(Math.min(ms/(audioBuf.duration*1000),1));
      if(ms>=audioBuf.duration*1000+60){ctx.close();onDone();res();return;}
      an.getByteFrequencyData(fd);
      const thr={low:5+(100-sensitivity.low)*.75,mid:5+(100-sensitivity.mid)*.75,high:5+(100-sensitivity.high)*.75};
      const r=det.analyze(fd,ctx.sampleRate,thr,ms);
      if(r.fired)onNote({id:id++,drumType:r.drumType,timestamp:ms,conf:r.conf??0.5});
      requestAnimationFrame(tick);
    }
    requestAnimationFrame(tick);
  });
}

// ═══════════════════════════════════════════════════════════════════════════
//  EXPORT UTILITIES
// ═══════════════════════════════════════════════════════════════════════════
const GM_DRUM={bassDrum:36,snare:38,closedHiHat:42,openHiHat:46,crash:49,ride:51,tom1:50,tom2:47,floorTom:43};
function encodeVLQ(v){if(v===0)return[0];const b=[];b.push(v&0x7F);v>>>=7;while(v>0){b.unshift((v&0x7F)|0x80);v>>>=7;}return b;}
function generateMIDI(notes,bpm,tpq=96){
  const mpb=60_000/bpm,uspb=Math.round(60_000_000/bpm),dur=Math.round(tpq/4);
  const mtt=ms=>Math.round((ms/mpb)*tpq);
  const evs=[{tick:0,bytes:[0xFF,0x51,0x03,(uspb>>>16)&0xFF,(uspb>>>8)&0xFF,uspb&0xFF]}];
  [...notes].sort((a,b)=>a.timestamp-b.timestamp).forEach(n=>{const nn=GM_DRUM[n.drumType]??38,t=mtt(n.timestamp);evs.push({tick:t,bytes:[0x99,nn,100]},{tick:t+dur,bytes:[0x89,nn,0]});});
  evs.sort((a,b)=>a.tick-b.tick);
  const td=[];let prev=0;evs.forEach(e=>{td.push(...encodeVLQ(e.tick-prev),...e.bytes);prev=e.tick;});td.push(0,0xFF,0x2F,0);
  const tl=td.length;
  return new Uint8Array([0x4D,0x54,0x68,0x64,0,0,0,6,0,0,0,1,0,tpq,0x4D,0x54,0x72,0x6B,(tl>>>24)&0xFF,(tl>>>16)&0xFF,(tl>>>8)&0xFF,tl&0xFF,...td]);
}
function downloadBytes(bytes,name,mime="audio/midi"){const a=Object.assign(document.createElement("a"),{href:URL.createObjectURL(new Blob([bytes],{type:mime})),download:name});a.click();setTimeout(()=>URL.revokeObjectURL(a.href),2000);}

// jsPDF loader
async function loadJsPDF(){if(window.jspdf?.jsPDF)return window.jspdf.jsPDF;return new Promise((res,rej)=>{const s=document.createElement("script");s.src="https://cdnjs.cloudflare.com/ajax/libs/jspdf/2.5.1/jspdf.umd.min.js";s.onload=()=>res(window.jspdf?.jsPDF);s.onerror=()=>rej(new Error("jsPDF load failed"));document.head.appendChild(s);});}
// JSZip loader
async function loadJSZip(){if(window.JSZip)return window.JSZip;return new Promise((res,rej)=>{const s=document.createElement("script");s.src="https://cdnjs.cloudflare.com/ajax/libs/jszip/3.10.1/jszip.min.js";s.onload=()=>window.JSZip?res(window.JSZip):rej(new Error("JSZip not on window"));s.onerror=()=>rej(new Error("JSZip load failed"));document.head.appendChild(s);});}

// renderSystemCanvas — used by PDF export
function renderSystemCanvas(systemNotes, bpm, systemIndex, totalSystems) {
  const PRINT_W=2048,PRINT_H=SCORE_H,RIGHT_PAD=28;
  const printPPB=(PRINT_W-LEFT_MARGIN-RIGHT_PAD)/16;
  const msPerBar=(60_000/bpm)*4;
  const off=document.createElement("canvas");off.width=PRINT_W;off.height=PRINT_H;
  const ctx=off.getContext("2d");
  ctx.fillStyle="#fffef8";ctx.fillRect(0,0,PRINT_W,PRINT_H);
  ctx.strokeStyle="rgba(200,175,110,0.04)";ctx.lineWidth=1;
  for(let y=0;y<PRINT_H;y+=3){ctx.beginPath();ctx.moveTo(0,y);ctx.lineTo(PRINT_W,y);ctx.stroke();}
  const msPerBeat=60_000/bpm;
  ctx.strokeStyle="rgba(180,140,70,0.07)";ctx.lineWidth=1;ctx.setLineDash([3,5]);
  for(let t=msPerBeat;t<msPerBar*4+msPerBeat;t+=msPerBeat){const x=timestampToX(t,bpm,printPPB);ctx.beginPath();ctx.moveTo(x,STAFF_TOP-LS*2.5);ctx.lineTo(x,STAFF_TOP+LS*5);ctx.stroke();}
  ctx.setLineDash([]);
  ctx.strokeStyle="#2c2010";ctx.lineWidth=1.4;
  for(let i=0;i<5;i++){const y=STAFF_TOP+i*LS;ctx.beginPath();ctx.moveTo(LEFT_MARGIN-22,y);ctx.lineTo(PRINT_W-RIGHT_PAD,y);ctx.stroke();}
  ctx.lineWidth=2.8;ctx.beginPath();ctx.moveTo(LEFT_MARGIN-22,STAFF_TOP);ctx.lineTo(LEFT_MARGIN-22,STAFF_TOP+LS*4);ctx.stroke();
  ctx.fillStyle="#2c2010";ctx.fillRect(14,STAFF_TOP,6,LS*4);ctx.fillRect(28,STAFF_TOP,6,LS*4);
  if(systemIndex===0){ctx.font=`bold ${LS*2.1}px 'Times New Roman',serif`;ctx.textAlign="center";ctx.textBaseline="middle";ctx.fillText("4",60,STAFF_TOP+LS*1);ctx.fillText("4",60,STAFF_TOP+LS*3);}
  ctx.strokeStyle="#2c2010";ctx.lineWidth=1.4;
  for(let b=1;b<=3;b++){const x=timestampToX(b*msPerBar,bpm,printPPB);ctx.beginPath();ctx.moveTo(x,STAFF_TOP);ctx.lineTo(x,STAFF_TOP+LS*4);ctx.stroke();}
  ctx.fillStyle="rgba(160,120,50,0.38)";ctx.font="11px monospace";ctx.textAlign="center";
  for(let b=0;b<4;b++)for(let beat=0;beat<4;beat++){const t=(b*4+beat)*msPerBeat;const x=timestampToX(t,bpm,printPPB);ctx.fillText(b*4+beat+1,x,STAFF_TOP-LS*2);}
  [...systemNotes].sort((a,b)=>a.timestamp-b.timestamp).forEach(n=>{const x=timestampToX(n.timestamp,bpm,printPPB);drawNoteGlyph(ctx,x,n.drumType,{stemLen:STEM_LEN*(0.55+Math.max(0.3,Math.min(1,n.conf??1))*0.45)});});
  const isLast=systemIndex===totalSystems-1,closeX=PRINT_W-RIGHT_PAD;
  ctx.strokeStyle="#2c2010";
  if(isLast){ctx.lineWidth=1.8;ctx.beginPath();ctx.moveTo(closeX-6,STAFF_TOP);ctx.lineTo(closeX-6,STAFF_TOP+LS*4);ctx.stroke();ctx.lineWidth=5;ctx.beginPath();ctx.moveTo(closeX,STAFF_TOP);ctx.lineTo(closeX,STAFF_TOP+LS*4);ctx.stroke();}
  else{ctx.lineWidth=1.4;ctx.beginPath();ctx.moveTo(closeX,STAFF_TOP);ctx.lineTo(closeX,STAFF_TOP+LS*4);ctx.stroke();}
  ctx.fillStyle="rgba(160,120,50,0.3)";ctx.font="10px monospace";ctx.textAlign="left";ctx.fillText(`${systemIndex+1}`,4,STAFF_TOP+LS*2);
  return off;
}

async function exportScorePDF({notes,bpm,onStart,onDone}){
  onStart?.();
  try{
    const JsPDF=await loadJsPDF();
    const PAGE_W=595,PAGE_H=842,M_LEFT=36,M_RIGHT=36,M_TOP=40,M_BOT=36,HEADER_H=52,SYSTEM_H=86,SYSTEM_GAP=20,USABLE_W=PAGE_W-M_LEFT-M_RIGHT;
    const systemsPerPage=Math.max(1,Math.floor((PAGE_H-M_TOP-M_BOT-HEADER_H)/(SYSTEM_H+SYSTEM_GAP)));
    const msPerBar=(60_000/bpm)*4;
    const maxTs=notes.length?Math.max(...notes.map(n=>n.timestamp)):0;
    const paddedBars=Math.ceil(Math.max(4,Math.ceil(maxTs/msPerBar+1))/4)*4;
    const numSystems=paddedBars/4;
    const systems=Array.from({length:numSystems},(_,si)=>{const ts=si*4*msPerBar;return notes.filter(n=>n.timestamp>=ts&&n.timestamp<ts+4*msPerBar).map(n=>({...n,timestamp:n.timestamp-ts}));});
    const pdf=new JsPDF({orientation:"portrait",unit:"pt",format:"a4"});
    const totalPages=Math.ceil(numSystems/systemsPerPage);
    const drawHeader=(pageNum)=>{
      pdf.setFont("Helvetica","bold");pdf.setFontSize(15);pdf.setTextColor(30,20,10);
      pdf.text("Drum Transcription Score",PAGE_W/2,M_TOP+16,{align:"center"});
      pdf.setFont("Helvetica","normal");pdf.setFontSize(9);pdf.setTextColor(100,80,40);
      pdf.text(`${bpm} BPM  ·  ${notes.length} hits  ·  ${numSystems} systems  ·  4 bars/system`,PAGE_W/2,M_TOP+30,{align:"center"});
      pdf.setDrawColor(180,150,90);pdf.setLineWidth(0.5);pdf.line(M_LEFT,M_TOP+38,PAGE_W-M_RIGHT,M_TOP+38);
      pdf.setFontSize(8);pdf.setTextColor(150,120,60);pdf.text(`Page ${pageNum} of ${totalPages}`,PAGE_W-M_RIGHT,PAGE_H-20,{align:"right"});
      pdf.setFontSize(7.5);pdf.setTextColor(80,60,30);
      pdf.text("SN=Snare  BD=Bass  HH=Hi-Hat  OH=Op.HH  CR=Crash  RD=Ride  T1=Tom1  T2=Tom2  FT=FloorTom",M_LEFT,PAGE_H-20);
    };
    let page=0,yPos=M_TOP+HEADER_H;drawHeader(1);
    for(let si=0;si<numSystems;si++){
      if(si>0&&si%systemsPerPage===0){pdf.addPage();page++;yPos=M_TOP+HEADER_H;drawHeader(page+1);}
      const sysCanvas=renderSystemCanvas(systems[si],bpm,si,numSystems);
      pdf.addImage(sysCanvas.toDataURL("image/png"),"PNG",M_LEFT,yPos,USABLE_W,SYSTEM_H);
      if(si%systemsPerPage<systemsPerPage-1){pdf.setDrawColor(210,190,140);pdf.setLineWidth(0.3);pdf.line(M_LEFT+10,yPos+SYSTEM_H+SYSTEM_GAP/2,PAGE_W-M_RIGHT-10,yPos+SYSTEM_H+SYSTEM_GAP/2);}
      yPos+=SYSTEM_H+SYSTEM_GAP;
    }
    pdf.save("drum-score.pdf");onDone?.();
  }catch(err){console.error(err);onDone?.();alert("PDF export failed: "+err.message);}
}

function generateMSCX(notes,bpm){
  const DIV=480,BEATS=4,TPM=DIV*BEATS,SIX=DIV/4,msPerTick=60_000/(bpm*DIV);
  const DRUM_MAP={crash:{pitch:49,line:-2,head:2,voice:0,stem:"Up"},closedHiHat:{pitch:42,line:-1,head:6,voice:0,stem:"Up"},openHiHat:{pitch:46,line:-1,head:14,voice:0,stem:"Up"},ride:{pitch:51,line:0,head:6,voice:0,stem:"Up"},tom1:{pitch:50,line:1,head:0,voice:0,stem:"Up"},tom2:{pitch:47,line:2,head:0,voice:0,stem:"Up"},snare:{pitch:38,line:3,head:0,voice:0,stem:"Up"},floorTom:{pitch:43,line:6,head:0,voice:0,stem:"Up"},bassDrum:{pitch:36,line:7,head:0,voice:1,stem:"Down"}};
  const mapped=notes.filter(n=>DRUM_MAP[n.drumType]).map(n=>({...n,info:DRUM_MAP[n.drumType],tick:Math.round(n.timestamp/msPerTick/SIX)*SIX})).sort((a,b)=>a.tick-b.tick);
  if(!mapped.length)return null;
  const maxTick=Math.max(...mapped.map(n=>n.tick));
  const totalMeasures=Math.max(1,Math.ceil((maxTick+SIX)/TPM));
  const DURS=[[TPM*2,"breve"],[TPM,"whole"],[960,"half"],[480,"quarter"],[240,"eighth"],[120,"16th"],[60,"32nd"],[30,"64th"]];
  function fitDur(r){for(const[t,name]of DURS)if(t<=r)return{t,name};return{t:30,name:"64th"};}
  function buildVoice(nm){const evts=[...nm.entries()].sort((a,b)=>a[0]-b[0]);const seq=[];let cur=0;for(const[rt,na]of evts){let gap=rt-cur;while(gap>0){const{t,name}=fitDur(gap);seq.push({isRest:true,durName:name,durTicks:t});gap-=t;cur+=t;}seq.push({isRest:false,durName:"16th",durTicks:SIX,notes:na});cur+=SIX;}let tail=TPM-cur;while(tail>0){const{t,name}=fitDur(tail);seq.push({isRest:true,durName:name,durTicks:t});tail-=t;}return seq;}
  const measures=Array.from({length:totalMeasures},(_,mi)=>{const ms=mi*TPM,me=ms+TPM,vms=[new Map(),new Map()];mapped.filter(n=>n.tick>=ms&&n.tick<me).forEach(n=>{const rt=n.tick-ms,v=n.info.voice;if(!vms[v].has(rt))vms[v].set(rt,[]);vms[v].get(rt).push(n);});return vms.map(vm=>buildVoice(vm));});
  const L=[];const ln=s=>L.push(s);
  ln('<?xml version="1.0" encoding="UTF-8"?>');ln('<museScore version="3.01">');ln('  <Score>');ln(`    <Division>${DIV}</Division>`);ln('    <Style><Spatium>1.74978</Spatium></Style>');
  ln('    <showInvisible>1</showInvisible><showUnprintable>1</showUnprintable><showFrames>1</showFrames><showPageborders>0</showPageborders>');
  ln(`    <metaTag name="composer">DrumAI Transcription</metaTag>`);ln(`    <metaTag name="title">Drum Transcription</metaTag>`);
  ln('    <Part>');ln('      <Staff id="1"><StaffType group="percussion"><n>perc5</n></StaffType><defaultClef>PERC</defaultClef></Staff>');
  ln('      <Instrument id="drumset"><longName>Drumset</longName><shortName>Dr.</shortName><trackName>Drumset</trackName><minPitchP>0</minPitchP><maxPitchP>127</maxPitchP><minPitchA>0</minPitchA><maxPitchA>127</maxPitchA>');
  Object.entries(DRUM_MAP).forEach(([name,info])=>{ln(`        <Drum pitch="${info.pitch}" head="${info.head}" line="${info.line}" voice="${info.voice}" stemDirection="${info.stem}"><n>${name}</n></Drum>`);});
  ln('      </Instrument>');ln('    </Part>');ln('    <Staff id="1">');
  measures.forEach((vt,mi)=>{
    ln(`      <Measure number="${mi+1}">`);
    if(mi===0){ln('        <TimeSig><sigN>4</sigN><sigD>4</sigD></TimeSig>');ln(`        <Tempo><tempo>${(bpm/60).toFixed(4)}</tempo><text>\u2669=${bpm}</text></Tempo>`);}
    vt.forEach((timeline,vi)=>{
      if(vi===1&&timeline.every(e=>e.isRest)){ln(`        <Rest><voice>1</voice><durationType>measure</durationType><duration>4/4</duration></Rest>`);return;}
      timeline.forEach(ev=>{
        if(ev.isRest){ln(`        <Rest><voice>${vi}</voice><durationType>${ev.durName}</durationType></Rest>`);}
        else{ln(`        <Chord><voice>${vi}</voice><durationType>${ev.durName}</durationType>`);ev.notes.forEach(n=>{ln(`          <Note><pitch>${n.info.pitch}</pitch><tpc>14</tpc>${n.info.head!==0?`<head>${n.info.head}</head>`:""}</Note>`);});ln("        </Chord>");}
      });
    });
    ln(`      </Measure>`);
  });
  ln('    </Staff>');ln('  </Score>');ln('</museScore>');
  return L.join("\n");
}
async function exportMSCZ({notes,bpm,onStart,onDone}){
  onStart?.();
  try{
    const JSZip=await loadJSZip();const mscxContent=generateMSCX(notes,bpm);if(!mscxContent)throw new Error("No notes");
    const zip=new JSZip();zip.file("score.mscx",mscxContent);
    const blob=await zip.generateAsync({type:"blob",compression:"DEFLATE",compressionOptions:{level:6}});
    const a=Object.assign(document.createElement("a"),{href:URL.createObjectURL(blob),download:"drum-transcription.mscz"});
    a.click();setTimeout(()=>URL.revokeObjectURL(a.href),2000);onDone?.();
  }catch(err){console.error(err);onDone?.();alert("MuseScore export failed: "+err.message);}
}

function quantizeNotes(notes,bpm,subdiv){const g=(60_000/bpm)/subdiv;return notes.map(n=>({...n,timestamp:Math.round(n.timestamp/g)*g,quantized:true}));}

// Notes reducer
function notesReducer(s,a){
  switch(a.type){
    case"ADD":    return[...s,a.note];
    case"REMOVE": return s.filter(n=>!a.ids.has(n.id));
    case"REPLACE":return a.notes;
    case"CLEAR":  return[];
    default:      return s;
  }
}
function fmtMs(ms){const m=Math.floor(ms/60000),s=Math.floor((ms%60000)/1000),c=Math.floor((ms%1000)/10);return`${m}:${String(s).padStart(2,"0")}.${String(c).padStart(2,"0")}`;}

// ── Musical position from timestamp ────────────────────────────────────────
function musicalPos(ms, bpm) {
  const mpb = 60_000 / bpm;
  const totalBeats = ms / mpb;
  const measure  = Math.floor(totalBeats / 4) + 1;
  const beat     = Math.floor(totalBeats % 4) + 1;
  const sixteenth = Math.round(((totalBeats % 1) * 4)) + 1;
  return `Bar ${measure}  Beat ${beat}  16th ${Math.min(sixteenth,4)}`;
}

// ═══════════════════════════════════════════════════════════════════════════
//  SESSION PERSISTENCE KEY
// ═══════════════════════════════════════════════════════════════════════════
const SESSION_KEY = "drumStudio_v6_session";

// ═══════════════════════════════════════════════════════════════════════════
//  MAIN COMPONENT
// ═══════════════════════════════════════════════════════════════════════════
export default function DrumTranscriptionStudio() {

  // ── Score state ──────────────────────────────────────────────────────────
  const [notes,        dispatch]      = useReducer(notesReducer, []);
  const [displayNotes, setDisplay]    = useState([]);
  const [selected,     setSelected]   = useState(new Set());
  const [bpm,          setBpm]        = useState(120);
  const [ppb,          setPpb]        = useState(BASE_PPB);
  const [quantMode,    setQMode]      = useState(false);
  const [subdivision,  setSubdiv]     = useState(4);
  const [showGrid,     setShowGrid]   = useState(false);
  const [showWave,     setShowWave]   = useState(true);

  // ── NEW: Edit mode + draw tool ──────────────────────────────────────────
  const [editMode,     setEditMode]   = useState("select"); // "select" | "draw"
  const [drawDrumType, setDrawDrum]   = useState("snare");
  const editModeRef = useRef("select");
  useEffect(()=>{ editModeRef.current=editMode; },[editMode]);
  const drawDrumRef = useRef("snare");
  useEffect(()=>{ drawDrumRef.current=drawDrumType; },[drawDrumType]);

  // ── NEW: Confidence threshold ───────────────────────────────────────────
  const [confThreshold, setConfThresh] = useState(0);

  // ── NEW: Session state ──────────────────────────────────────────────────
  const [hasSession,   setHasSession]  = useState(false);
  const [sessionBanner,setSessionBanner]=useState(false); // show restore banner

  // ── Export state ─────────────────────────────────────────────────────────
  const [pdfExporting,  setPdfExporting]  = useState(false);
  const [msczExporting, setMsczExporting] = useState(false);

  // ── Recording state ──────────────────────────────────────────────────────
  const [micState,     setMicState]   = useState("idle");
  const [recElapsed,   setRecElapsed] = useState(0);
  const [vuData,       setVuData]     = useState({low:0,mid:0,high:0});
  const [vuFire,       setVuFire]     = useState({low:false,mid:false,high:false});
  const [lastHit,      setLastHit]    = useState(null);
  const [hitFlash,     setHitFlash]   = useState(false);

  // ── File state ───────────────────────────────────────────────────────────
  const [fileInfo,     setFileInfo]   = useState(null);
  const [fileState,    setFileState]  = useState("idle");
  const [fileProgress, setFileProg]   = useState(0);
  const [dragOver,     setDragOver]   = useState(false);
  const [activeTab,    setActiveTab]  = useState("record");

  // ── Playback state ───────────────────────────────────────────────────────
  const [playState,    setPlayState]  = useState("stopped");
  const [cursorMs,     setCursorMs]   = useState(0);
  const [loopMode,     setLoopMode]   = useState(false);
  const [loopPoints,   setLoopPoints] = useState(null);
  const [settingLoop,  setSettingLoop]= useState(null);

  // ── Cursor style ─────────────────────────────────────────────────────────
  const [cursorStyle,  setCursorStyle]= useState("crosshair");

  // ── Mouse position (for draw-mode ghost) ─────────────────────────────────
  const mousePosRef = useRef(null);

  // ── Undo/Redo ────────────────────────────────────────────────────────────
  const { pushUndo, undo, redo, canUndo, canRedo } = useUndoRedo(notes, dispatch);

  // ── Interaction refs ──────────────────────────────────────────────────────
  const dragRef    = useRef(mkDrag());
  const rubberRef  = useRef(mkRubber());
  const hoverRef   = useRef(mkHover());

  // ── NEW: Clipboard + tap tempo ────────────────────────────────────────────
  const clipboardRef      = useRef([]);
  const tapTimestampsRef  = useRef([]);

  // ── Audio refs ────────────────────────────────────────────────────────────
  const audioCtxRef  = useRef(null);
  const analyserRef  = useRef(null);
  const streamRef    = useRef(null);
  const recRafRef    = useRef(null);
  const detectorRef  = useRef(new OnsetDetector());
  const startTimeRef = useRef(0);
  const freqBufRef   = useRef(null);
  const waveBufRef   = useRef(null);
  const noteIdRef    = useRef(0);
  const cancelRef    = useRef(false);
  const audioBufRef  = useRef(null);
  const sensRef      = useRef({low:55,mid:60,high:65});

  // ── Canvas refs ───────────────────────────────────────────────────────────
  const scoreCvs   = useRef(null);
  const waveCvs    = useRef(null);
  const overlayCvs = useRef(null);
  const scoreWrap  = useRef(null);
  const specCvs    = useRef(null);
  const scrubRef   = useRef(null);

  // ── Playback refs ─────────────────────────────────────────────────────────
  const playActxRef       = useRef(null);
  const playSourceRef     = useRef(null);
  const rafRef            = useRef(null);
  const playStartClockRef = useRef(0);
  const playStartMsRef    = useRef(0);
  const cursorMsRef       = useRef(0);
  const playStateRef      = useRef("stopped");
  const loopModeRef       = useRef(false);
  const loopPointsRef     = useRef(null);

  // Stable refs
  const bpmRef  = useRef(bpm); useEffect(()=>{bpmRef.current=bpm},[bpm]);
  const ppbRef  = useRef(ppb); useEffect(()=>{ppbRef.current=ppb},[ppb]);
  useEffect(()=>{loopModeRef.current=loopMode},[loopMode]);
  useEffect(()=>{loopPointsRef.current=loopPoints},[loopPoints]);
  useEffect(()=>{playStateRef.current=playState},[playState]);
  const notesRef    = useRef(notes); useEffect(()=>{notesRef.current=notes},[notes]);
  const selectedRef = useRef(selected); useEffect(()=>{selectedRef.current=selected},[selected]);
  const recElapsedRef = useRef(0); useEffect(()=>{recElapsedRef.current=recElapsed},[recElapsed]);
  const confThreshRef = useRef(0); useEffect(()=>{confThreshRef.current=confThreshold},[confThreshold]);

  const scoreDurationMs = notes.length
    ? Math.max(...notes.map(n=>n.timestamp)) + (60_000/bpm)*4
    : (60_000/bpm)*8;

  // ── ⑥ SESSION: Load on mount ──────────────────────────────────────────────
  useEffect(()=>{
    try{
      const raw=localStorage.getItem(SESSION_KEY);
      if(!raw)return;
      const {notes:sn,bpm:sb,version}=JSON.parse(raw);
      if(version!==1||!sn?.length)return;
      dispatch({type:"REPLACE",notes:sn.map((n,i)=>({...n,id:i}))});
      noteIdRef.current=sn.length;
      if(sb)setBpm(sb);
      setSessionBanner(true);
      setHasSession(true);
    }catch(e){}
  },[]);

  // ── ⑥ SESSION: Auto-save on notes/BPM change ─────────────────────────────
  useEffect(()=>{
    if(!notes.length)return;
    try{
      localStorage.setItem(SESSION_KEY,JSON.stringify({version:1,savedAt:Date.now(),bpm,notes}));
    }catch(e){}
  },[notes,bpm]);

  // ── Display notes (quantize + conf filter) ────────────────────────────────
  useEffect(()=>{
    const base = quantMode ? quantizeNotes(notes,bpm,subdivision) : notes;
    setDisplay(base);
  },[notes,bpm,ppb,quantMode,subdivision]);

  // ── Derived: selected single note info ────────────────────────────────────
  const selectedNote = selected.size===1
    ? notes.find(n=>n.id===[...selected][0]) ?? null
    : null;

  // ── Static score repaint ──────────────────────────────────────────────────
  useEffect(()=>{
    const draggingIds = dragRef.current.active ? dragRef.current.noteIds : new Set();
    const W = renderScoreCanvas({
      canvas:scoreCvs.current, notes:displayNotes, bpm, ppb,
      selectedIds:selected, draggingIds,
      showQuantGrid:showGrid, subdivision, confThreshold,
    });
    if(overlayCvs.current&&W){ overlayCvs.current.width=W; overlayCvs.current.height=TOTAL_H; }
    if(waveCvs.current&&W){ waveCvs.current.width=W; waveCvs.current.height=WAVE_H; }
    if(showWave&&audioBufRef.current) renderWaveform(waveCvs.current,audioBufRef.current,bpm,ppb,cursorMsRef.current,playStateRef.current==="playing");
  },[displayNotes,bpm,ppb,selected,showGrid,subdivision,showWave,confThreshold]);

  // ── Master RAF loop ────────────────────────────────────────────────────────
  const masterLoop = useCallback(()=>{
    if(playStateRef.current==="playing"&&playActxRef.current){
      const rawMs=(playActxRef.current.currentTime-playStartClockRef.current)*1000+playStartMsRef.current;
      if(loopModeRef.current&&loopPointsRef.current&&rawMs>=loopPointsRef.current.b){ _restartSourceFn(loopPointsRef.current.a);rafRef.current=requestAnimationFrame(masterLoop);return; }
      if(rawMs>=scoreDurationMs+500){ stopPlaybackFn();rafRef.current=requestAnimationFrame(masterLoop);return; }
      cursorMsRef.current=rawMs; setCursorMs(rawMs);
      if(scoreWrap.current){const x=timestampToX(rawMs,bpmRef.current,ppbRef.current);const target=x-scoreWrap.current.clientWidth*.30;if(Math.abs(target-scoreWrap.current.scrollLeft)>40)scoreWrap.current.scrollLeft=Math.max(0,target);}
      if(showWave&&audioBufRef.current&&waveCvs.current) renderWaveform(waveCvs.current,audioBufRef.current,bpmRef.current,ppbRef.current,rawMs,"playing");
    }
    drawOverlay(overlayCvs.current,{
      cursorMs:cursorMsRef.current, bpm:bpmRef.current, ppb:ppbRef.current,
      loopPoints:loopPointsRef.current, recElapsed:recElapsedRef.current,
      drag:dragRef.current, hover:hoverRef.current, rubber:rubberRef.current,
      notes:notesRef.current,
      editMode:editModeRef.current, drawDrumType:drawDrumRef.current,
      mousePos:mousePosRef.current,
    });
    rafRef.current=requestAnimationFrame(masterLoop);
  // eslint-disable-next-line react-hooks/exhaustive-deps
  },[scoreDurationMs,showWave]);

  useEffect(()=>{ if(rafRef.current)cancelAnimationFrame(rafRef.current); rafRef.current=requestAnimationFrame(masterLoop); return()=>cancelAnimationFrame(rafRef.current); },[masterLoop]);

  // ── Playback engine ────────────────────────────────────────────────────────
  function _restartSourceFn(fromMs){ try{playSourceRef.current?.stop();}catch(_){} const actx=playActxRef.current;if(!actx)return; playStartClockRef.current=actx.currentTime; playStartMsRef.current=fromMs;cursorMsRef.current=fromMs;setCursorMs(fromMs); if(audioBufRef.current){const src=actx.createBufferSource();src.buffer=audioBufRef.current;src.connect(actx.destination);src.start(actx.currentTime,Math.max(0,fromMs/1000));playSourceRef.current=src;} }
  const startPlaybackFn=useCallback(()=>{ if(playStateRef.current==="playing")return;const actx=new(window.AudioContext||window.webkitAudioContext)();playActxRef.current=actx;_restartSourceFn(cursorMsRef.current>=scoreDurationMs?0:cursorMsRef.current);setPlayState("playing");playStateRef.current="playing"; // eslint-disable-next-line react-hooks/exhaustive-deps
  },[scoreDurationMs]);
  const pausePlaybackFn=useCallback(()=>{ if(playStateRef.current!=="playing")return;const at=cursorMsRef.current;try{playSourceRef.current?.stop();}catch(_){}playStartMsRef.current=at;cursorMsRef.current=at;setPlayState("paused");playStateRef.current="paused"; },[]);
  function stopPlaybackFn(){ try{playSourceRef.current?.stop();}catch(_){}playActxRef.current?.close();playActxRef.current=null;cursorMsRef.current=0;setCursorMs(0);setPlayState("stopped");playStateRef.current="stopped"; }
  const stopPlayback=useCallback(stopPlaybackFn,[]);
  const seekTo=useCallback((ms)=>{ const cl=Math.max(0,Math.min(ms,scoreDurationMs));cursorMsRef.current=cl;setCursorMs(cl);if(playStateRef.current==="playing")_restartSourceFn(cl);else playStartMsRef.current=cl;if(showWave&&audioBufRef.current&&waveCvs.current)renderWaveform(waveCvs.current,audioBufRef.current,bpmRef.current,ppbRef.current,cl,false); // eslint-disable-next-line react-hooks/exhaustive-deps
  },[scoreDurationMs,showWave]);
  const togglePlay=useCallback(()=>{ playStateRef.current==="playing"?pausePlaybackFn():startPlaybackFn(); },[startPlaybackFn,pausePlaybackFn]);
  const rewind=()=>seekTo(0);
  useEffect(()=>()=>stopPlayback(),[stopPlayback]);

  // ── ② TAP TEMPO ─────────────────────────────────────────────────────────
  const handleTap = useCallback(() => {
    const now = Date.now();
    const recent = tapTimestampsRef.current.filter(t => now - t < 3000);
    recent.push(now);
    tapTimestampsRef.current = recent;
    if (recent.length >= 2) {
      const intervals = [];
      for (let i = 1; i < recent.length; i++) intervals.push(recent[i] - recent[i-1]);
      const avg = intervals.reduce((a,b)=>a+b,0) / intervals.length;
      setBpm(Math.max(40, Math.min(240, Math.round(60_000 / avg))));
    }
  }, []);

  // ── ⑩ ZOOM TO FIT ────────────────────────────────────────────────────────
  const zoomToFit = useCallback(() => {
    if (!notes.length || !scoreWrap.current) return;
    const maxTs = Math.max(...notes.map(n => n.timestamp));
    const totalMs = maxTs + (60_000/bpm) * 2;
    const totalBeats = totalMs / (60_000/bpm);
    const availW = scoreWrap.current.clientWidth - LEFT_MARGIN - 20;
    setPpb(Math.max(40, Math.min(180, Math.floor(availW / totalBeats))));
  }, [notes, bpm]);

  // ── ④ BAKE QUANTIZATION ────────────────────────────────────────────────
  const bakeQuantization = useCallback(() => {
    pushUndo(notes);
    dispatch({ type:"REPLACE", notes: quantizeNotes(notes, bpm, subdivision) });
    setQMode(false); setShowGrid(false);
  }, [notes, bpm, subdivision, pushUndo]);

  // ── ③ CONFIDENCE CLEANUP ──────────────────────────────────────────────
  const removeByConfidence = useCallback(() => {
    pushUndo(notes);
    dispatch({ type:"REPLACE", notes: notes.filter(n => (n.conf ?? 1) >= confThreshold) });
  }, [notes, confThreshold, pushUndo]);

  // ── ⑤ COPY / PASTE ───────────────────────────────────────────────────
  const copySelected = useCallback(() => {
    const sel = selectedRef.current;
    if (!sel.size) return;
    clipboardRef.current = notesRef.current.filter(n => sel.has(n.id));
  }, []);

  const pasteClipboard = useCallback(() => {
    const clip = clipboardRef.current;
    if (!clip.length) return;
    const minTs = Math.min(...clip.map(n => n.timestamp));
    const offset = cursorMsRef.current - minTs;
    const pasted = clip.map(n => ({ ...n, id: noteIdRef.current++, timestamp: Math.max(0, n.timestamp + offset) }));
    pushUndo(notesRef.current);
    pasted.forEach(n => dispatch({ type:"ADD", note:n }));
    setSelected(new Set(pasted.map(n => n.id)));
  }, [pushUndo]);

  // ── ⑦ IMPORT JSON ────────────────────────────────────────────────────
  const importJSON = useCallback(async (file) => {
    try {
      const text = await file.text();
      const data = JSON.parse(text);
      const raw = data.notes ?? (Array.isArray(data) ? data : null);
      if (!raw) throw new Error("No 'notes' array found");
      const imported = raw
        .filter(n => n.drumType && typeof n.timestamp === "number")
        .map((n, i) => ({ drumType:n.drumType, timestamp:n.timestamp, conf:n.conf??1, id:noteIdRef.current+i }));
      noteIdRef.current += imported.length;
      if (!imported.length) throw new Error("No valid notes in file");
      pushUndo(notesRef.current);
      dispatch({ type:"REPLACE", notes: imported });
      if (data.meta?.bpm) setBpm(data.meta.bpm);
    } catch(e) { alert("Import failed: " + e.message); }
  }, [pushUndo]);

  // ── ⑨ RE-TRANSCRIBE ─────────────────────────────────────────────────
  const retranscribe = useCallback(async () => {
    if (!audioBufRef.current) return;
    stopPlayback(); dispatch({ type:"CLEAR" }); noteIdRef.current=0;
    setFileState("analyzing"); setFileProg(0); cancelRef.current=false;
    await transcribeAudioBuffer({
      audioBuf: audioBufRef.current, bpm, sensitivity: sensRef.current,
      onNote: n => { n.id=noteIdRef.current++; dispatch({type:"ADD",note:n}); },
      onProgress: setFileProg,
      onDone: () => { setFileState("done"); if(showWave&&audioBufRef.current&&waveCvs.current) renderWaveform(waveCvs.current,audioBufRef.current,bpm,ppb,0,false); },
      cancelRef,
    });
  }, [bpm, showWave, stopPlayback]);

  // ── KEYBOARD SHORTCUTS ────────────────────────────────────────────────
  useEffect(()=>{
    const h=(e)=>{
      if(e.target.tagName==="INPUT"||e.target.tagName==="SELECT")return;
      if(e.code==="Space"){e.preventDefault();togglePlay();}
      if(e.code==="Escape"){stopPlayback();setSelected(new Set());setEditMode("select");}
      if(e.code==="Home")rewind();
      if((e.code==="Delete"||e.code==="Backspace")&&selectedRef.current.size>0){pushUndo(notesRef.current);dispatch({type:"REMOVE",ids:selectedRef.current});setSelected(new Set());}
      if((e.metaKey||e.ctrlKey)&&e.code==="KeyZ"&&!e.shiftKey){e.preventDefault();undo(notesRef.current);}
      if((e.metaKey||e.ctrlKey)&&(e.code==="KeyY"||(e.code==="KeyZ"&&e.shiftKey))){e.preventDefault();redo(notesRef.current);}
      if((e.metaKey||e.ctrlKey)&&e.code==="KeyA"){e.preventDefault();setSelected(new Set(notesRef.current.map(n=>n.id)));}
      if((e.metaKey||e.ctrlKey)&&e.code==="KeyD"&&selectedRef.current.size>0){e.preventDefault();const offset=(60_000/bpmRef.current)*4;const dupes=notesRef.current.filter(n=>selectedRef.current.has(n.id)).map(n=>({...n,id:noteIdRef.current++,timestamp:n.timestamp+offset}));pushUndo(notesRef.current);dupes.forEach(n=>dispatch({type:"ADD",note:n}));setSelected(new Set(dupes.map(n=>n.id)));}
      // ⑤ Copy/Paste
      if((e.metaKey||e.ctrlKey)&&e.code==="KeyC"){e.preventDefault();copySelected();}
      if((e.metaKey||e.ctrlKey)&&e.code==="KeyV"){e.preventDefault();pasteClipboard();}
      // ① Draw mode toggle
      if(e.code==="KeyD"&&!(e.metaKey||e.ctrlKey)){setEditMode(m=>m==="draw"?"select":"draw");}
      // ⑩ Zoom to fit
      if(e.code==="KeyF"&&!(e.metaKey||e.ctrlKey)){zoomToFit();}
    };
    window.addEventListener("keydown",h); return()=>window.removeEventListener("keydown",h);
  },[togglePlay,stopPlayback,undo,redo,pushUndo,copySelected,pasteClipboard,zoomToFit]);

  // ── SCRUB BAR ─────────────────────────────────────────────────────────
  const [isScrubbing,setIsScrubbing]=useState(false);
  const scrubSeek=(e)=>{const b=scrubRef.current;if(!b)return;const r=b.getBoundingClientRect();seekTo(Math.max(0,Math.min(1,(e.clientX-r.left)/r.width))*scoreDurationMs);};
  useEffect(()=>{ if(!isScrubbing)return; const mv=e=>scrubSeek(e),up=()=>setIsScrubbing(false); window.addEventListener("mousemove",mv);window.addEventListener("mouseup",up); return()=>{window.removeEventListener("mousemove",mv);window.removeEventListener("mouseup",up);}; },[isScrubbing,seekTo,scoreDurationMs]);

  // ── CANVAS COORDS ─────────────────────────────────────────────────────
  const getCanvasCoords = (e) => {
    const c=scoreCvs.current;if(!c)return null;
    const r=c.getBoundingClientRect();
    return{cx:e.clientX-r.left+(scoreWrap.current?.scrollLeft??0),cy:e.clientY-r.top};
  };
  const hitTest=(cx,cy,noteList)=>{ let closest=null,minD=Infinity; noteList.forEach(n=>{const nx=timestampToX(n.timestamp,bpmRef.current,ppbRef.current);const pos=getNotePosition(n.drumType);if(!pos)return;const d=Math.hypot(cx-nx,cy-pos.y);if(d<HIT_RADIUS&&d<minD){minD=d;closest=n;}});return closest; };

  // ── MOUSE HANDLERS ────────────────────────────────────────────────────
  const handleMouseDown=useCallback((e)=>{
    if(e.button!==0)return;
    const coords=getCanvasCoords(e);if(!coords)return;
    const{cx,cy}=coords;
    const currentNotes=notesRef.current;
    const currentSelected=selectedRef.current;
    const closest=hitTest(cx,cy,currentNotes);

    // ① DRAW MODE: click on empty space = place new note
    if(editModeRef.current==="draw"&&!closest&&cx>LEFT_MARGIN){
      const ts=xToTimestamp(cx,bpmRef.current,ppbRef.current);
      const drumType=yToDrumType(cy);
      const newNote={id:noteIdRef.current++,drumType,timestamp:ts,conf:1};
      pushUndo(currentNotes);
      dispatch({type:"ADD",note:newNote});
      setSelected(new Set([newNote.id]));
      return;
    }

    if(closest){
      if(e.shiftKey){setSelected(prev=>{const s=new Set(prev);s.has(closest.id)?s.delete(closest.id):s.add(closest.id);return s;});return;}
      let dragIds=new Set([closest.id]);
      if(currentSelected.has(closest.id)&&currentSelected.size>1) dragIds=new Set(currentSelected);
      else setSelected(new Set([closest.id]));
      const origMap=new Map();
      currentNotes.forEach(n=>{if(dragIds.has(n.id))origMap.set(n.id,{timestamp:n.timestamp,drumType:n.drumType,conf:n.conf??1});});
      dragRef.current={active:true,noteIds:dragIds,origNotes:origMap,startX:cx,startY:cy,currentX:cx,currentY:cy,mode:"free",modeLockedIn:false,deltaMs:0,newDrumType:null};
      e.preventDefault();
    } else {
      if(!e.shiftKey) setSelected(new Set());
      rubberRef.current={active:true,startX:cx,startY:cy,currentX:cx,currentY:cy};
    }
    setCursorStyle("grabbing");
  },[pushUndo]);

  const handleMouseMove=useCallback((e)=>{
    const coords=getCanvasCoords(e);if(!coords)return;
    const{cx,cy}=coords;
    // Always update mouse position for draw-mode ghost
    mousePosRef.current={cx,cy};

    if(dragRef.current.active){
      dragRef.current.currentX=cx;dragRef.current.currentY=cy;
      const dx=cx-dragRef.current.startX,dy=cy-dragRef.current.startY;
      if(!dragRef.current.modeLockedIn&&(Math.abs(dx)>6||Math.abs(dy)>6)){
        if(Math.abs(dx)>Math.abs(dy)*2) dragRef.current.mode="retime";
        else if(Math.abs(dy)>Math.abs(dx)*2) dragRef.current.mode="repitch";
        else dragRef.current.mode="free";
        dragRef.current.modeLockedIn=true;
      }
      const msPerPx=(60_000/bpmRef.current)/ppbRef.current;
      dragRef.current.deltaMs=dx*msPerPx;
      dragRef.current.newDrumType=yToDrumType(cy);
      setCursorStyle(dragRef.current.mode==="retime"?"ew-resize":dragRef.current.mode==="repitch"?"ns-resize":"grabbing");
      return;
    }
    if(rubberRef.current.active){rubberRef.current.currentX=cx;rubberRef.current.currentY=cy;return;}
    const closest=hitTest(cx,cy,notesRef.current);
    const prevId=hoverRef.current.noteId; hoverRef.current.noteId=closest?.id??null;
    if(hoverRef.current.noteId!==prevId){
      setCursorStyle(editModeRef.current==="draw"?"crosshair":closest?"grab":"crosshair");
    }
  },[]);

  const handleMouseUp=useCallback((e)=>{
    const coords=getCanvasCoords(e);
    const cx=coords?.cx??dragRef.current.currentX,cy=coords?.cy??dragRef.current.currentY;
    if(dragRef.current.active){
      const{mode,noteIds,origNotes,deltaMs,newDrumType,modeLockedIn}=dragRef.current;
      if(modeLockedIn){
        pushUndo(notesRef.current);
        const updated=notesRef.current.map(n=>{
          if(!noteIds.has(n.id))return n;
          const orig=origNotes.get(n.id);
          const newTs=mode==="repitch"?orig.timestamp:Math.max(0,orig.timestamp+deltaMs);
          const newDrum=(mode==="repitch"&&noteIds.size===1)?(newDrumType??orig.drumType):orig.drumType;
          return{...n,timestamp:newTs,drumType:newDrum};
        });
        dispatch({type:"REPLACE",notes:updated});
      } else { setSelected(new Set([...noteIds])); }
      dragRef.current=mkDrag();
    }
    if(rubberRef.current.active){
      const r=rubberRef.current;
      const x1=Math.min(r.startX,r.currentX),x2=Math.max(r.startX,r.currentX);
      const y1=Math.min(r.startY,r.currentY),y2=Math.max(r.startY,r.currentY);
      if(Math.abs(x2-x1)<5&&Math.abs(y2-y1)<5){
        if(editModeRef.current!=="draw") seekTo(xToTimestamp(cx,bpmRef.current,ppbRef.current));
      } else {
        const enclosed=notesRef.current.filter(n=>{const nx=timestampToX(n.timestamp,bpmRef.current,ppbRef.current);const pos=getNotePosition(n.drumType);if(!pos)return false;return nx>=x1&&nx<=x2&&pos.y>=y1&&pos.y<=y2;});
        setSelected(prev=>{const s=e.shiftKey?new Set(prev):new Set();enclosed.forEach(n=>s.add(n.id));return s;});
      }
      rubberRef.current=mkRubber();
    }
    setCursorStyle(hoverRef.current.noteId?"grab":editModeRef.current==="draw"?"crosshair":"crosshair");
  },[pushUndo,seekTo]);

  // Leave canvas: clear draw ghost
  const handleMouseLeave=useCallback(()=>{
    if(!dragRef.current.active) mousePosRef.current=null;
  },[]);

  useEffect(()=>{
    window.addEventListener("mousemove",handleMouseMove);
    window.addEventListener("mouseup",handleMouseUp);
    return()=>{window.removeEventListener("mousemove",handleMouseMove);window.removeEventListener("mouseup",handleMouseUp);};
  },[handleMouseMove,handleMouseUp]);

  // ── RECORDING ─────────────────────────────────────────────────────────
  const recLoop=useCallback(()=>{
    const an=analyserRef.current,ac=audioCtxRef.current;if(!an||!ac)return;
    const sr=ac.sampleRate,fd=freqBufRef.current,wd=waveBufRef.current;
    an.getByteFrequencyData(fd);an.getByteTimeDomainData(wd);
    const now_ms=(ac.currentTime-startTimeRef.current)*1000;
    setRecElapsed(now_ms);recElapsedRef.current=now_ms;
    const s=sensRef.current;
    const thr={low:5+(100-s.low)*.75,mid:5+(100-s.mid)*.75,high:5+(100-s.high)*.75};
    const res=detectorRef.current.analyze(fd,sr,thr,now_ms);
    setVuData({low:bandEnergy(fd,30,250,sr),mid:bandEnergy(fd,250,4000,sr),high:bandEnergy(fd,4000,20000,sr)});
    if(res.fired){const id=noteIdRef.current++;dispatch({type:"ADD",note:{id,drumType:res.drumType,timestamp:now_ms,conf:res.conf??0.8}});setLastHit({drumType:res.drumType,ts:now_ms});setHitFlash(true);setTimeout(()=>setHitFlash(false),140);const m=res.drumType==="bassDrum"||res.drumType==="floorTom"?"low":res.drumType==="snare"||res.drumType==="tom1"||res.drumType==="tom2"?"mid":"high";setVuFire({low:m==="low",mid:m==="mid",high:m==="high"});setTimeout(()=>setVuFire({low:false,mid:false,high:false}),90);if(scoreWrap.current){const tx=timestampToX(now_ms,bpmRef.current,ppbRef.current);scoreWrap.current.scrollLeft=Math.max(0,tx-scoreWrap.current.clientWidth*.6);}}
    const sc=specCvs.current;if(sc)drawSpectrum(sc.getContext("2d"),fd,wd,sc.width,sc.height);
    recRafRef.current=requestAnimationFrame(recLoop);
  },[]);
  const startMic=async()=>{ setMicState("requesting");try{const stream=await navigator.mediaDevices.getUserMedia({audio:{echoCancellation:false,noiseSuppression:false,autoGainControl:false,sampleRate:44100}});streamRef.current=stream;const ac=new(window.AudioContext||window.webkitAudioContext)({sampleRate:44100});audioCtxRef.current=ac;const an=ac.createAnalyser();an.fftSize=FFT_SIZE;an.smoothingTimeConstant=0.55;analyserRef.current=an;freqBufRef.current=new Uint8Array(an.frequencyBinCount);waveBufRef.current=new Uint8Array(an.fftSize);ac.createMediaStreamSource(stream).connect(an);startTimeRef.current=ac.currentTime;detectorRef.current=new OnsetDetector();dispatch({type:"CLEAR"});setRecElapsed(0);setMicState("active");recRafRef.current=requestAnimationFrame(recLoop);}catch(e){setMicState("error");}};
  const stopMic=()=>{ if(recRafRef.current)cancelAnimationFrame(recRafRef.current);streamRef.current?.getTracks().forEach(t=>t.stop());audioCtxRef.current?.close();audioCtxRef.current=null;analyserRef.current=null;setMicState("idle"); };
  useEffect(()=>()=>stopMic(),[]);

  const handleFile=async(file)=>{ if(!file?.type?.startsWith("audio/"))return;stopPlayback();dispatch({type:"CLEAR"});setFileState("analyzing");setFileInfo({name:file.name});setFileProg(0);cancelRef.current=false;noteIdRef.current=0;await loadAndTranscribe({file,bpm,sensitivity:sensRef.current,audioBufRef,onNote:n=>{n.id=noteIdRef.current++;dispatch({type:"ADD",note:n});},onProgress:setFileProg,onDone:()=>{setFileState("done");if(showWave&&audioBufRef.current&&waveCvs.current)renderWaveform(waveCvs.current,audioBufRef.current,bpm,ppb,0,false);},cancelRef}); };

  // ── EDIT TOOLBAR ACTIONS ──────────────────────────────────────────────
  const deleteSelected=()=>{pushUndo(notes);dispatch({type:"REMOVE",ids:selected});setSelected(new Set());};
  const duplicateSelected=()=>{ const offset=(60_000/bpm)*4;const dupes=notes.filter(n=>selected.has(n.id)).map(n=>({...n,id:noteIdRef.current++,timestamp:n.timestamp+offset}));pushUndo(notes);dupes.forEach(n=>dispatch({type:"ADD",note:n}));setSelected(new Set(dupes.map(n=>n.id))); };
  const quantizeSelected=()=>{ pushUndo(notes);const g=(60_000/bpm)/subdivision;dispatch({type:"REPLACE",notes:notes.map(n=>selected.has(n.id)?{...n,timestamp:Math.round(n.timestamp/g)*g}:n)}); };
  const reassignSelected=(drumType)=>{ pushUndo(notes);dispatch({type:"REPLACE",notes:notes.map(n=>selected.has(n.id)?{...n,drumType}:n)}); };

  // ── RENDER ────────────────────────────────────────────────────────────
  const isLive=micState==="active",isReq=micState==="requesting";
  const isPlaying=playState==="playing",isPaused=playState==="paused";
  const hasNotes=notes.length>0,hasSel=selected.size>0;
  const pct=Math.min((cursorMs/scoreDurationMs)*100,100);
  const belowThreshCount = confThreshold>0 ? notes.filter(n=>(n.conf??1)<confThreshold).length : 0;

  const G={dark:"#030804",panel:"#060d06",border:"#0e1e0e",dim:"#1a3a1a",mid:"#2d5a2d",bright:"#4ade80",head:"#86efac",red:"#ef4444",amber:"#f59e0b",blue:"#38bdf8",violet:"#818cf8"};
  const btn=(col=G.bright,bg="transparent",disabled=false,glow=false)=>({padding:"5px 13px",fontSize:10,fontFamily:"monospace",background:bg,border:`1px solid ${disabled?"#112211":col}`,color:disabled?"#1a2e1a":col,borderRadius:2,cursor:disabled?"not-allowed":"pointer",letterSpacing:"0.08em",transition:"all .12s",opacity:disabled?.4:1,boxShadow:glow?`0 0 10px ${col}44`:"none"});
  const tbBtn=(t)=>({padding:"5px 16px",fontSize:10,fontFamily:"monospace",background:"transparent",border:"none",borderBottom:activeTab===t?`2px solid ${G.bright}`:"2px solid transparent",color:activeTab===t?G.bright:G.dim,cursor:"pointer",letterSpacing:"0.1em"});

  return(
    <div style={{fontFamily:"monospace",background:G.dark,minHeight:"100vh",padding:"20px 16px",color:G.bright}}>

      {/* ── ⑥ SESSION RESTORE BANNER ──────────────────────────────────── */}
      {sessionBanner&&(
        <div style={{background:"rgba(34,197,94,0.08)",border:`1px solid rgba(34,197,94,0.3)`,borderRadius:4,padding:"6px 12px",marginBottom:10,display:"flex",alignItems:"center",gap:10,fontSize:10}}>
          <span style={{color:"#22c55e"}}>✓ Session restored — {notes.length} notes from last visit</span>
          <button onClick={()=>{pushUndo(notes);dispatch({type:"CLEAR"});setSessionBanner(false);}} style={{...btn(G.dim),padding:"2px 8px",fontSize:9}}>Start fresh</button>
          <button onClick={()=>setSessionBanner(false)} style={{...btn(G.dim),padding:"2px 6px",fontSize:9,marginLeft:"auto"}}>✕</button>
        </div>
      )}

      {/* ── HEADER ────────────────────────────────────────────────────── */}
      <div style={{display:"flex",alignItems:"baseline",justifyContent:"space-between",flexWrap:"wrap",gap:8,marginBottom:12}}>
        <div>
          <span style={{fontSize:17,fontWeight:700,color:G.head,letterSpacing:"-0.02em"}}>◉ DRUM TRANSCRIPTION STUDIO</span>
          <span style={{fontSize:9,color:G.dim,marginLeft:12,letterSpacing:"0.14em"}}>v7 · COMPLETE</span>
          <div style={{fontSize:9,color:G.dim,marginTop:2}}>
            draw tool · tap tempo · conf filter · bake quant · copy/paste · session save · JSON import · note info · re-transcribe · zoom-fit
          </div>
        </div>
        <div style={{display:"flex",gap:5,alignItems:"center",fontSize:10}}>
          {hasNotes&&<span style={{padding:"2px 7px",border:`1px solid ${G.border}`,borderRadius:2,color:G.mid}}>{notes.length} notes</span>}
          {hasSel&&<span style={{padding:"2px 7px",border:`1px solid ${G.red}44`,borderRadius:2,color:G.red}}>{selected.size} sel</span>}
          {editMode==="draw"&&<span style={{padding:"2px 7px",border:`1px solid #22c55e`,borderRadius:2,color:"#22c55e",animation:"pulse 1s infinite"}}>✏ DRAW</span>}
        </div>
      </div>

      {/* ── GLOBAL CONTROLS ──────────────────────────────────────────── */}
      <div style={{background:G.panel,border:`1px solid ${G.border}`,borderRadius:4,padding:"8px 12px",marginBottom:8,display:"flex",flexWrap:"wrap",alignItems:"center",gap:10}}>
        {/* BPM + ② Tap Tempo */}
        <div style={{display:"flex",alignItems:"center",gap:5}}>
          <span style={{fontSize:9,color:G.dim}}>BPM</span>
          <input type="range" min={40} max={240} value={bpm} onChange={e=>setBpm(+e.target.value)} style={{accentColor:G.bright,width:80}}/>
          <span style={{color:G.bright,fontWeight:700,fontSize:11,minWidth:28}}>{bpm}</span>
          <button onClick={handleTap} style={{...btn("#f97316"),padding:"4px 10px",fontSize:9}} title="Tap to detect BPM (keep tapping)">TAP</button>
        </div>
        {/* Zoom + ⑩ Fit */}
        <div style={{display:"flex",alignItems:"center",gap:5}}>
          <span style={{fontSize:9,color:G.dim}}>ZOOM</span>
          <input type="range" min={40} max={180} value={ppb} onChange={e=>setPpb(+e.target.value)} style={{accentColor:G.bright,width:70}}/>
          <span style={{color:G.bright,fontWeight:700,fontSize:11,minWidth:38}}>{ppb}px</span>
          <button onClick={zoomToFit} disabled={!hasNotes} style={{...btn(G.dim,"transparent",!hasNotes),padding:"4px 8px",fontSize:9}} title="F key">FIT</button>
        </div>
        <div style={{width:1,height:18,background:G.border}}/>
        {/* Quantize */}
        <button onClick={()=>{setQMode(v=>!v);setShowGrid(v=>!v)}} style={btn(quantMode?G.violet:G.dim,quantMode?"rgba(129,140,248,0.08)":"transparent")}>⊞ QUANT {quantMode?"ON":"OFF"}</button>
        {quantMode&&[1,2,4,8].map(s=><button key={s} onClick={()=>setSubdiv(s)} style={btn(s===subdivision?G.violet:G.dim,s===subdivision?"rgba(129,140,248,0.1)":"transparent")}>{["♩","♪","1/16","1/32"][Math.log2(s)]}</button>)}
        {quantMode&&<button onClick={bakeQuantization} disabled={!hasNotes} style={{...btn("#84cc16","rgba(132,204,22,0.08)",!hasNotes),padding:"4px 10px",fontSize:9}} title="Permanently apply quantization">BAKE ✓</button>}
        <div style={{width:1,height:18,background:G.border}}/>
        {/* ① Draw tool */}
        <button onClick={()=>setEditMode(m=>m==="draw"?"select":"draw")} style={{...btn(editMode==="draw"?"#22c55e":G.dim,editMode==="draw"?"rgba(34,197,94,0.1)":"transparent"),boxShadow:editMode==="draw"?"0 0 8px rgba(34,197,94,0.4)":"none"}} title="D key">
          ✏ DRAW {editMode==="draw"?"ON":"OFF"}
        </button>
        {editMode==="draw"&&(
          <select value={drawDrumType} onChange={e=>setDrawDrum(e.target.value)} style={{background:"#0a180a",color:G.bright,border:`1px solid ${G.border}`,padding:"3px 7px",fontSize:10,borderRadius:2,fontFamily:"monospace"}}>
            {DRUM_ORDER.map(d=><option key={d} value={d}>{DRUM_FULL[d]}</option>)}
          </select>
        )}
        <div style={{width:1,height:18,background:G.border}}/>
        <button onClick={()=>setShowWave(v=>!v)} style={btn(showWave?"#78716c":G.dim)}>〜 WAVE</button>
        {/* Exports */}
        <button onClick={()=>exportScorePDF({notes:quantMode?quantizeNotes(notes,bpm,subdivision):notes,bpm,onStart:()=>setPdfExporting(true),onDone:()=>setPdfExporting(false)})} disabled={!hasNotes||pdfExporting} style={btn("#e879f9","rgba(232,121,249,0.06)",!hasNotes||pdfExporting,!pdfExporting&&hasNotes)}>{pdfExporting?"⟳":"⬇"} PDF</button>
        <button onClick={()=>downloadBytes(generateMIDI(quantMode?quantizeNotes(notes,bpm,subdivision):notes,bpm),"drum.mid")} disabled={!hasNotes} style={btn(G.amber,"transparent",!hasNotes)}>⬇ MIDI</button>
        <button onClick={()=>exportMSCZ({notes:quantMode?quantizeNotes(notes,bpm,subdivision):notes,bpm,onStart:()=>setMsczExporting(true),onDone:()=>setMsczExporting(false)})} disabled={!hasNotes||msczExporting} style={btn("#22d3ee","rgba(34,211,238,0.06)",!hasNotes||msczExporting)}>{msczExporting?"⟳":"⬇"} MuseScore</button>
        {/* ⑦ Import JSON */}
        <button onClick={()=>document.getElementById("jsonImport").click()} style={btn(G.dim)} title="Load previously exported JSON">↑ Import JSON</button>
        <input id="jsonImport" type="file" accept=".json,application/json" style={{display:"none"}} onChange={e=>{if(e.target.files[0])importJSON(e.target.files[0]);e.target.value="";}}/>
        <button onClick={()=>{stopPlayback();dispatch({type:"CLEAR"});setCursorMs(0);setSelected(new Set());localStorage.removeItem(SESSION_KEY);}} disabled={!hasNotes} style={btn(G.dim,"transparent",!hasNotes)}>CLEAR</button>
      </div>

      {/* ── ③ CONFIDENCE THRESHOLD ──────────────────────────────────── */}
      <div style={{background:G.panel,border:`1px solid ${G.border}`,borderRadius:4,padding:"7px 12px",marginBottom:8,display:"flex",flexWrap:"wrap",alignItems:"center",gap:10}}>
        <span style={{fontSize:9,color:G.dim,letterSpacing:"0.1em"}}>CONF FILTER</span>
        <input type="range" min={0} max={100} value={Math.round(confThreshold*100)} onChange={e=>setConfThresh(+e.target.value/100)} style={{accentColor:"#84cc16",width:100}}/>
        <span style={{fontSize:11,fontWeight:700,color:"#84cc16",minWidth:30}}>{Math.round(confThreshold*100)}%</span>
        {belowThreshCount>0&&<>
          <span style={{fontSize:10,color:"#64748b"}}>{belowThreshCount} note{belowThreshCount!==1?"s":""} below threshold (shown faded)</span>
          <button onClick={removeByConfidence} style={{...btn(G.red),padding:"4px 10px",fontSize:9}}>✕ Remove {belowThreshCount}</button>
        </>}
        {confThreshold===0&&<span style={{fontSize:9,color:G.dim}}>drag to fade/remove low-confidence detections</span>}
        <div style={{marginLeft:"auto",width:1,height:18,background:G.border}}/>
        {/* Edit ops */}
        <button onClick={()=>undo(notes)} disabled={!canUndo()} style={btn(G.dim,"transparent",!canUndo())} title="Ctrl+Z">↩</button>
        <button onClick={()=>redo(notes)} disabled={!canRedo()} style={btn(G.dim,"transparent",!canRedo())} title="Ctrl+Y">↪</button>
        <button onClick={()=>setSelected(new Set(notes.map(n=>n.id)))} disabled={!hasNotes} style={btn(G.dim,"transparent",!hasNotes)} title="Ctrl+A">ALL</button>
        <button onClick={copySelected} disabled={!hasSel} style={btn(G.dim,"transparent",!hasSel)} title="Ctrl+C">COPY</button>
        <button onClick={pasteClipboard} disabled={!clipboardRef.current.length} style={btn(G.dim,"transparent",!clipboardRef.current.length)} title="Ctrl+V">PASTE</button>
        <button onClick={deleteSelected} disabled={!hasSel} style={btn(G.red,"transparent",!hasSel)} title="Delete">✕ DEL</button>
        <button onClick={duplicateSelected} disabled={!hasSel} style={btn(G.dim,"transparent",!hasSel)} title="Ctrl+D">⧉ DUP</button>
        <button onClick={quantizeSelected} disabled={!hasSel} style={btn(G.dim,"transparent",!hasSel)}>⊞ QUANT SEL</button>
        {hasSel&&(
          <div style={{display:"flex",gap:3,flexWrap:"wrap"}}>
            <span style={{fontSize:9,color:G.dim,alignSelf:"center"}}>→</span>
            {DRUM_ORDER.map(d=>(
              <button key={d} onClick={()=>reassignSelected(d)} style={{padding:"2px 6px",fontSize:9,fontFamily:"monospace",background:"transparent",border:`1px solid ${DRUM_COLOR[d]}55`,color:DRUM_COLOR[d],borderRadius:2,cursor:"pointer"}}>
                {d==="closedHiHat"?"cl.HH":d==="openHiHat"?"op.HH":d==="bassDrum"?"BD":d==="floorTom"?"FT":d==="crash"?"CR":d==="ride"?"RD":DRUM_FULL[d]}
              </button>
            ))}
          </div>
        )}
      </div>

      {/* ── TRANSPORT ─────────────────────────────────────────────────── */}
      <div style={{background:G.panel,border:`1px solid ${G.border}`,borderRadius:4,padding:"8px 12px",marginBottom:8}}>
        <div style={{display:"flex",alignItems:"center",gap:8,marginBottom:8}}>
          <button onClick={rewind} style={{...btn(G.dim),padding:"4px 10px",fontSize:14}}>⏮</button>
          <button onClick={togglePlay} style={{...btn(isPlaying?G.amber:G.bright,isPlaying?"rgba(245,158,11,0.08)":"rgba(74,222,128,0.08)"),padding:"6px 20px",fontSize:16,boxShadow:isPlaying?`0 0 14px ${G.amber}55`:`0 0 10px ${G.bright}33`}}>{isPlaying?"⏸":"▶"}</button>
          <button onClick={stopPlayback} style={{...btn(G.dim),padding:"4px 10px",fontSize:14}}>⏹</button>
          <div style={{width:1,height:20,background:G.border}}/>
          <button onClick={()=>{setLoopMode(v=>!v);if(!loopMode)setLoopPoints(null);}} style={btn(loopMode?G.violet:G.dim,loopMode?"rgba(129,140,248,0.08)":"transparent")}>↻ LOOP {loopMode?"ON":"OFF"}</button>
          {loopMode&&<>
            <button onClick={()=>setSettingLoop("a")} style={btn(settingLoop==="a"?G.violet:G.dim)}>{settingLoop==="a"?"▶ click":"[A]"}</button>
            <button onClick={()=>setSettingLoop("b")} style={btn(settingLoop==="b"?G.violet:G.dim)}>{settingLoop==="b"?"▶ click":"[B]"}</button>
            {loopPoints&&<span style={{fontSize:9,color:G.violet}}>[{fmtMs(loopPoints.a)}→{fmtMs(loopPoints.b)}]</span>}
            {loopPoints&&<button onClick={()=>{setLoopPoints(null);setSettingLoop(null);}} style={{...btn(G.dim),padding:"2px 5px",fontSize:8}}>✕</button>}
          </>}
          <div style={{marginLeft:"auto",fontSize:8,color:G.dim,lineHeight:1.6}}>SPACE·ESC·HOME·D(draw)·F(fit)·Ctrl+C/V/Z/Y/A/D</div>
          <div style={{padding:"4px 12px",borderRadius:3,border:`1px solid ${isPlaying?G.amber:G.border}`,fontVariantNumeric:"tabular-nums",fontSize:14,fontWeight:700,color:isPlaying?G.amber:isPaused?G.bright:G.mid,minWidth:90,textAlign:"center"}}>{fmtMs(cursorMs)}</div>
        </div>
        {/* Scrub */}
        <div style={{position:"relative",height:26,cursor:"pointer"}} ref={scrubRef}
          onMouseDown={e=>{if(loopMode&&settingLoop){const r=scrubRef.current.getBoundingClientRect();const ms=Math.max(0,Math.min(1,(e.clientX-r.left)/r.width))*scoreDurationMs;if(settingLoop==="a"){setLoopPoints(p=>({a:ms,b:p?.b??Math.min(ms+scoreDurationMs*.25,scoreDurationMs)}));setSettingLoop("b");}else{setLoopPoints(p=>({a:p?.a??0,b:Math.max((p?.a??0)+100,ms)}));setSettingLoop(null);}}else{setIsScrubbing(true);scrubSeek(e);}}}>
          <div style={{position:"absolute",top:"50%",left:0,right:0,height:4,marginTop:-2,background:"#0a180a",borderRadius:2}}/>
          {loopMode&&loopPoints&&<div style={{position:"absolute",top:0,height:"100%",left:`${(loopPoints.a/scoreDurationMs)*100}%`,width:`${((loopPoints.b-loopPoints.a)/scoreDurationMs)*100}%`,background:"rgba(129,140,248,0.12)",border:"1px solid rgba(129,140,248,0.3)",borderRadius:2,pointerEvents:"none"}}/>}
          {Array.from({length:Math.min(Math.ceil(scoreDurationMs/(60_000/bpm)),128)},(_,i)=>{const p=(i*(60_000/bpm)/scoreDurationMs)*100,isB=i%4===0;return<div key={i} style={{position:"absolute",top:isB?"28%":"38%",left:`${p}%`,width:isB?1.5:1,height:isB?"44%":"24%",background:isB?"#2d5a2d":"#142014",transform:"translateX(-50%)"}}/>;})}
          <div style={{position:"absolute",top:"50%",left:0,marginTop:-2,height:4,borderRadius:2,width:`${pct}%`,background:isPlaying?`linear-gradient(to right,${G.amber}88,${G.amber})`:isPaused?`linear-gradient(to right,${G.bright}66,${G.bright})`:`linear-gradient(to right,${G.mid},${G.dim})`,transition:isPlaying?"none":"width 0.1s"}}/>
          <div style={{position:"absolute",top:"50%",left:`${pct}%`,transform:"translate(-50%,-50%)",width:12,height:12,borderRadius:"50%",background:isPlaying?G.amber:G.bright,boxShadow:`0 0 8px ${isPlaying?G.amber:G.bright}88`,border:`2px solid ${G.dark}`,transition:isPlaying?"none":"left 0.05s"}}/>
          <div style={{position:"absolute",right:0,top:"50%",transform:"translateY(-50%) translateX(calc(100% + 8px))",fontSize:9,color:G.dim}}>{fmtMs(scoreDurationMs)}</div>
        </div>
      </div>

      {/* ── SOURCE TABS ───────────────────────────────────────────────── */}
      <div style={{display:"flex",borderBottom:`1px solid ${G.border}`}}>
        <button style={tbBtn("record")} onClick={()=>setActiveTab("record")}>LIVE MIC</button>
        <button style={tbBtn("file")} onClick={()=>setActiveTab("file")}>FILE UPLOAD</button>
      </div>

      {activeTab==="record"&&(
        <div style={{background:G.panel,border:`1px solid ${G.border}`,borderTop:"none",padding:"10px 12px"}}>
          <div style={{display:"flex",flexWrap:"wrap",alignItems:"center",gap:10,marginBottom:8}}>
            {!isLive?<button onClick={startMic} disabled={isReq} style={btn("#22c55e","rgba(34,197,94,0.06)",isReq,!isReq)}>{isReq?"…":"▶ MIC"}</button>:<button onClick={stopMic} style={btn(G.red,"rgba(239,68,68,0.06)",false,true)}>■ STOP</button>}
            <span style={{fontSize:10,color:isLive?"#22c55e":isReq?"#d97706":micState==="error"?G.red:G.dim}}>{isLive?"● REC":isReq?"REQUESTING":micState==="error"?"ERR":"STANDBY"}</span>
            <div style={{width:1,height:18,background:G.border}}/>
            {[["LO","#22d3ee","low"],["MD","#a78bfa","mid"],["HI","#f472b6","high"]].map(([l,c,k])=>(<div key={k} style={{display:"flex",alignItems:"center",gap:3}}><span style={{fontSize:8,color:c}}>{l}</span><input type="range" min={0} max={100} defaultValue={sensRef.current[k]} onChange={e=>sensRef.current={...sensRef.current,[k]:+e.target.value}} style={{accentColor:c,width:52}}/></div>))}
            {isLive&&<span style={{marginLeft:"auto",color:"#3b82f6",fontSize:11,fontWeight:700}}>⏺ {fmtMs(recElapsed)}</span>}
          </div>
          <div style={{display:"flex",gap:10}}>
            <canvas ref={specCvs} width={480} height={52} style={{flex:1,height:52,borderRadius:2,border:`1px solid ${G.border}`,display:"block"}}/>
            {[["L","#22d3ee","low"],["M","#a78bfa","mid"],["H","#f472b6","high"]].map(([l,c,k])=>{const p=Math.min(vuData[k]/255,1)*100;return(<div key={k} style={{display:"flex",flexDirection:"column",alignItems:"center",gap:2}}><div style={{width:10,height:48,background:"#0a0f0a",border:`1px solid ${G.border}`,borderRadius:1,position:"relative",overflow:"hidden"}}><div style={{position:"absolute",bottom:0,width:"100%",height:`${p}%`,background:`linear-gradient(to top,${c},${c}44)`,transition:"height 0.04s"}}/></div><div style={{fontSize:7,color:vuFire[k]?c:G.dim}}>{l}</div></div>);})}
            <div style={{padding:"6px 10px",border:`1px solid ${hitFlash?"#4ade80":G.border}`,borderRadius:3,minWidth:80,background:G.dark,transition:"border-color 0.1s"}}><div style={{fontSize:7,color:G.dim,marginBottom:2}}>LAST</div>{lastHit?<><div style={{fontSize:10,fontWeight:700,color:DRUM_COLOR[lastHit.drumType]||G.head}}>{DRUM_FULL[lastHit.drumType]}</div><div style={{fontSize:8,color:G.mid}}>{fmtMs(lastHit.ts)}</div></>:<div style={{fontSize:9,color:G.dim}}>—</div>}</div>
          </div>
        </div>
      )}

      {activeTab==="file"&&(
        <div style={{background:G.panel,border:`1px solid ${G.border}`,borderTop:"none",padding:"12px"}}>
          <div onDragOver={e=>{e.preventDefault();setDragOver(true)}} onDragLeave={()=>setDragOver(false)} onDrop={e=>{e.preventDefault();setDragOver(false);handleFile(e.dataTransfer.files[0])}} onClick={()=>document.getElementById("fi_v7").click()} style={{border:`2px dashed ${dragOver?"#4ade80":fileState==="done"?"#22c55e":G.border}`,borderRadius:4,padding:"14px",textAlign:"center",cursor:"pointer",transition:"all 0.15s"}}>
            <input id="fi_v7" type="file" accept="audio/*" style={{display:"none"}} onChange={e=>handleFile(e.target.files[0])}/>
            <div style={{fontSize:18,color:fileState==="done"?"#22c55e":G.dim,marginBottom:3}}>{fileState==="done"?"✓":fileState==="analyzing"?"⟳":"↑"}</div>
            <div style={{fontSize:11,color:fileState==="done"?"#22c55e":G.bright}}>{fileState==="done"?`${fileInfo?.name} · ${notes.length} hits`:fileState==="analyzing"?"ANALYZING…":"DROP AUDIO OR CLICK"}</div>
          </div>
          {fileState==="analyzing"&&(<div style={{marginTop:8}}><div style={{height:3,background:G.border,borderRadius:2,overflow:"hidden"}}><div style={{height:"100%",width:`${fileProgress*100}%`,background:"linear-gradient(to right,#22c55e,#4ade80)",transition:"width 0.1s"}}/></div><div style={{fontSize:9,color:G.dim,marginTop:3,display:"flex",justifyContent:"space-between"}}><span>{notes.length} hits · {(fileProgress*100).toFixed(0)}%</span><button onClick={()=>{cancelRef.current=true;setFileState("idle");}} style={{...btn(G.red),padding:"1px 6px",fontSize:8}}>CANCEL</button></div></div>)}
          {/* ⑨ Re-transcribe */}
          {fileState==="done"&&audioBufRef.current&&(
            <div style={{marginTop:8,display:"flex",gap:8,alignItems:"center"}}>
              <button onClick={retranscribe} style={{...btn("#f97316"),padding:"4px 12px",fontSize:10}}>⟳ Re-transcribe</button>
              <span style={{fontSize:9,color:G.dim}}>re-runs analysis on loaded audio with current BPM + sensitivity</span>
            </div>
          )}
        </div>
      )}

      {/* ── THREE-LAYER SCORE ─────────────────────────────────────────── */}
      <div style={{marginTop:8}}>
        {quantMode&&<div style={{padding:"4px 12px",background:"rgba(129,140,248,0.05)",border:"1px solid rgba(129,140,248,0.2)",borderBottom:"none",borderRadius:"4px 4px 0 0",fontSize:9,color:G.violet}}>⊞ QUANT — {["♩1/4","♪1/8","1/16","1/32"][Math.log2(subdivision)]} · click BAKE to commit permanently</div>}
        <div ref={scoreWrap} style={{overflowX:"auto",overflowY:"hidden",width:"100%",WebkitOverflowScrolling:"touch",border:`1px solid #d4c894`,borderTop:quantMode?"none":undefined,position:"relative",height:showWave?TOTAL_H:SCORE_H,cursor:cursorStyle,userSelect:"none"}}>
          <canvas ref={scoreCvs} onMouseDown={handleMouseDown} onMouseLeave={handleMouseLeave} style={{display:"block",height:SCORE_H,position:"absolute",top:0,left:0}}/>
          {showWave&&<canvas ref={waveCvs} style={{display:"block",height:WAVE_H,position:"absolute",top:SCORE_H,left:0}}/>}
          <canvas ref={overlayCvs} style={{display:"block",height:showWave?TOTAL_H:SCORE_H,position:"absolute",top:0,left:0,pointerEvents:"none"}}/>
        </div>
        <div style={{display:"flex",justifyContent:"space-between",padding:"3px 10px",background:G.panel,border:`1px solid ${G.border}`,borderTop:"none",borderRadius:"0 0 4px 4px",fontSize:8,color:G.dim,flexWrap:"wrap",gap:4}}>
          <span>✏ DRAW: click to add · SELECT: drag=retime · drag↕=repitch · box=multi-select · shift+click=add · D=toggle draw · F=fit</span>
          <span style={{color:G.mid}}>3 layers: score·wave·overlay(60fps)</span>
          <span>x={LEFT_MARGIN}+ms×{(bpm/60_000*ppb).toFixed(4)}</span>
        </div>
      </div>

      {/* ── ⑧ NOTE INFO PANEL (shows when exactly 1 note is selected) ─── */}
      {selectedNote&&(
        <div style={{marginTop:8,background:G.panel,border:`1px solid ${G.border}`,borderRadius:4,padding:"10px 14px",display:"grid",gridTemplateColumns:"1fr 1fr 1fr 1fr",gap:12}}>
          <div>
            <div style={{fontSize:8,color:G.dim,marginBottom:3,letterSpacing:"0.1em"}}>DRUM TYPE</div>
            <div style={{fontSize:13,fontWeight:700,color:DRUM_COLOR[selectedNote.drumType]||G.head}}>{DRUM_FULL[selectedNote.drumType]}</div>
          </div>
          <div>
            <div style={{fontSize:8,color:G.dim,marginBottom:3,letterSpacing:"0.1em"}}>TIMESTAMP</div>
            <div style={{fontSize:12,color:G.bright,fontVariantNumeric:"tabular-nums"}}>{(selectedNote.timestamp/1000).toFixed(3)}s</div>
            <div style={{fontSize:9,color:G.mid}}>{fmtMs(selectedNote.timestamp)}</div>
          </div>
          <div>
            <div style={{fontSize:8,color:G.dim,marginBottom:3,letterSpacing:"0.1em"}}>MUSICAL POSITION</div>
            <div style={{fontSize:10,color:G.bright,lineHeight:1.6}}>{musicalPos(selectedNote.timestamp,bpm)}</div>
          </div>
          <div>
            <div style={{fontSize:8,color:G.dim,marginBottom:3,letterSpacing:"0.1em"}}>CONFIDENCE</div>
            <div style={{fontSize:12,color: (selectedNote.conf??1)>0.7?"#4ade80":(selectedNote.conf??1)>0.4?"#f59e0b":"#ef4444", fontWeight:700}}>
              {((selectedNote.conf??1)*100).toFixed(0)}%
            </div>
            <div style={{height:3,background:G.border,borderRadius:2,marginTop:4,overflow:"hidden"}}>
              <div style={{height:"100%",width:`${((selectedNote.conf??1)*100).toFixed(0)}%`,background: (selectedNote.conf??1)>0.7?"#4ade80":(selectedNote.conf??1)>0.4?"#f59e0b":"#ef4444"}}/>
            </div>
          </div>
        </div>
      )}

      <div style={{marginTop:12,fontSize:8,color:G.border,textAlign:"right"}}>
        DrumTranscriptionStudio v7 · draw tool · tap tempo · conf filter · bake quant · copy/paste · session save · import JSON · note info · re-transcribe · zoom fit
      </div>
    </div>
  );
}
