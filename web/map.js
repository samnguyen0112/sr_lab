"use strict";
/* Map of what changed: the photo in dark grey, with the changed places lit up. The browser makes it from
   the two pictures it already has, so neither the result nor the saved file is touched. */
const MAP_FROM=6,MAP_FULL=40; // of 255: just noticeable (visible_change in app.py), and where the colour is brightest
const MAP_PIXELS=12e6,MAP_SIDE=1600,MAP_STRIP=256;
const map={on:false,key:"",turn:0,note:""};
const nap=()=>new Promise(r=>setTimeout(r));
async function picture(url){const img=new Image();img.src=url;await img.decode();return img}

// Average change and light per cell, and the share of points that changed enough to be seen.
async function compare(before,after,part,size,shrink,current){
 // An enlarged photo is judged against the original enlarged smoothly, at the size of the result.
 const {w:fullW,h:fullH}=state.source,k=Math.min(1,Math.sqrt(MAP_PIXELS/(size.w*size.h)),shrink?.5:1);
 const W=Math.max(1,Math.round(size.w*k)),H=Math.max(1,Math.round(size.h*k)),cell=Math.ceil(Math.max(W,H)/MAP_SIDE);
 const w=Math.ceil(W/cell),h=Math.ceil(H/cell),step=cell*Math.ceil(MAP_STRIP/cell),change=new Float32Array(w*h),light=new Float32Array(w*h),n=new Uint16Array(w*h);
 const brush=()=>{const c=make("canvas");c.width=W;c.height=Math.min(step,H);const x=c.getContext("2d",{willReadFrequently:true});x.imageSmoothingQuality="high";x.fillStyle="#fff";return x};
 const a=brush(),b=brush(),sx=W/part.w,sy=H/part.h;let seen=0;
 for(let top=0;top<H;top+=step){
  const rows=Math.min(step,H-top);
  for(const x of [a,b])x.fillRect(0,0,W,step);
  a.drawImage(before,-part.x*sx,-part.y*sy-top,fullW*sx,fullH*sy);b.drawImage(after,0,-top,W,H);
  const p=a.getImageData(0,0,W,rows).data,q=b.getImageData(0,0,W,rows).data;
  for(let y=0,i=0;y<rows;y++){
   const line=((top+y)/cell|0)*w;
   for(let x=0;x<W;x++,i+=4){
    const d=Math.max(Math.abs(p[i]-q[i]),Math.abs(p[i+1]-q[i+1]),Math.abs(p[i+2]-q[i+2])),at=line+(x/cell|0);
    change[at]+=d;light[at]+=.3*q[i]+.59*q[i+1]+.11*q[i+2];n[at]++;if(d>=MAP_FROM)seen++;
   }
  }
  await nap();if(!current())return null;
 }
 return {w,h,change,light,n,seen:seen/(W*H)};
}
function paint({w,h,change,light,n}){
 // Dark orange, yellow, nearly white: brighter always means more, also without telling colours apart.
 const c=$("mapCanvas"),x=c.getContext("2d");c.width=w;c.height=h;
 const out=x.createImageData(w,h),stops=[[178,72,20],[255,176,32],[255,248,205]];
 for(let i=0,o=0;i<n.length;i++,o+=4){
  const d=change[i]/n[i],grey=14+.3*light[i]/n[i],t=Math.min(1,Math.max(0,(d-MAP_FROM)/(MAP_FULL-MAP_FROM))),mix=Math.min(1,Math.max(0,(d-MAP_FROM/2)/(MAP_FROM/2)));
  const s=t<.5?0:1,f=2*t-s;
  for(let j=0;j<3;j++)out.data[o+j]=grey+(stops[s][j]+(stops[s+1][j]-stops[s][j])*f-grey)*mix;
  out.data[o+3]=255;
 }
 x.putImageData(out,0,0);
}
async function drawMap(key){
 const turn=++map.turn,active=state.outputs.get(state.active),src=state.source,current=()=>map.on&&map.turn===turn;
 map.key=key;map.note="Đang so với ảnh gốc…";mapShow(false);
 try{
  const found=await compare(await picture(src.url),await picture(active.url),active.cut?{...crop.box}:{x:0,y:0,w:src.w,h:src.h},active,src.shrink,current);
  if(!found||!current())return;
  paint(found);
  map.note=(state.outputs.size>1?methods[state.active][0]+": ":"")+(found.seen<.005?"gần như không chỗ nào đổi đủ thấy":Math.round(100*found.seen)+"% ảnh đổi đủ thấy · càng sáng càng đổi nhiều")+(upscaling()?" · so với phóng thường":"");
  map.note=map.note[0].toUpperCase()+map.note.slice(1);mapShow(true);
 }catch{if(current()){map.note="Không so được hai ảnh này.";mapShow(false)}}
}
function mapShow(ready){
 $("mapCanvas").hidden=!map.on||!ready;$("mapNote").hidden=!map.on;$("mapNote").textContent=map.note;
 $("stage").classList.toggle("mapping",map.on);pressed($("mapOn"),map.on);
}
function mapUpdate(){
 const possible=state.outputs.has(state.active)&&!areaEditing()&&!cropEditing();
 const wait=busy()&&!batch.running;$("mapOn").hidden=!possible||wait&&phone.matches;$("mapOn").disabled=wait; // on a phone the progress stands in its place
 // It stays on from one result to the next, so a list of photos can be looked through.
 const key=possible&&map.on?state.outputs.get(state.active).url:"";
 if(key===map.key)return;
 if(key)drawMap(key);else{map.key="";map.turn++;$("mapCanvas").hidden=$("mapNote").hidden=true;$("stage").classList.remove("mapping")}
}
$("mapOn").onclick=()=>{map.on=!map.on;map.key="";if(!map.on){map.turn++;mapShow(false)}mapUpdate()};
