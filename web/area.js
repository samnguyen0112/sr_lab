"use strict";
/* Marked area at 1×. The mask is a small grey copy of the photo (255 = apply fully);
   the server enlarges it and keeps the result only there. */
const area={on:false,tool:"pick",size:{pick:35,brush:6,erase:6},w:0,h:0,mask:null,colours:null,undo:[],before:null,last:null,file:null,share:0,image:null,loading:null};
const areaLimits={pick:[5,70],brush:[1,25],erase:[1,25]};
const areaHelp={
 pick:"Chạm vào một chỗ để chọn những phần cùng màu quanh đó. Chạm thêm chỗ khác để chọn rộng hơn.",
 brush:"Tô lên phần muốn chỉnh.",
 erase:"Tô lên phần chọn nhầm để bỏ ra."
};
const areaReady=()=>!!state.source&&!upscaling()&&!batch.items.length;
const areaActive=()=>area.on&&areaReady();
const areaEditing=()=>areaActive()&&!state.outputs.size;

function boxBlur(a,w,h,r){
 // Two one-dimensional running means; edge pixels repeat.
 const pass=(src,n,lines,stepIn,stepLine)=>{
  const out=new Float32Array(src.length),k=1/(2*r+1);
  for(let l=0;l<lines;l++){
   const o=l*stepLine,at=i=>src[o+Math.min(n-1,Math.max(0,i))*stepIn];
   let sum=0;for(let i=-r;i<=r;i++)sum+=at(i);
   for(let i=0;i<n;i++){out[o+i*stepIn]=sum*k;sum+=at(i+r+1)-at(i-r)}
  }
  return out;
 };
 return pass(pass(a,w,h,1,w),h,w,w,1);
}
function areaColours(){
 // OKLab, smoothed a little; lightness counts less than hue so shading stays inside a pick.
 const {w,h,image}=area,c=make("canvas"),x=c.getContext("2d",{willReadFrequently:true});
 c.width=w;c.height=h;x.fillStyle="#fff";x.fillRect(0,0,w,h);x.imageSmoothingQuality="high";x.drawImage(image,0,0,w,h);
 const px=x.getImageData(0,0,w,h).data,lin=Float32Array.from({length:256},(_,i)=>(i/=255)<=.04045?i/12.92:((i+.055)/1.055)**2.4);
 const planes=[0,1,2].map(()=>new Float32Array(w*h));
 for(let i=0,p=0;i<w*h;i++,p+=4){
  const r=lin[px[p]],g=lin[px[p+1]],b=lin[px[p+2]];
  const l=Math.cbrt(.4122214708*r+.5363325363*g+.0514459929*b),m=Math.cbrt(.2119034982*r+.6806995451*g+.1073969566*b),s=Math.cbrt(.0883024619*r+.2817188376*g+.6299787005*b);
  planes[0][i]=.6*(.2104542553*l+.793617785*m-.0040720468*s);
  planes[1][i]=2.5*(1.9779984951*l-2.428592205*m+.4505937099*s);
  planes[2][i]=2.5*(.0259040371*l+.7827717662*m-.808675766*s);
 }
 return planes.map(a=>boxBlur(boxBlur(a,w,h,2),w,h,2));
}
const areaSmooth=t=>t<=0?0:t>=1?1:t*t*(3-2*t);
function areaPick(cx,cy,radius){
 // Similar colours around the tapped spot, fading out towards the radius.
 area.colours??=areaColours();
 const {w,h,mask,colours}=area,x0=Math.max(0,Math.floor(cx-radius)),x1=Math.min(w,Math.ceil(cx+radius)),y0=Math.max(0,Math.floor(cy-radius)),y1=Math.min(h,Math.ceil(cy+radius));
 const want=colours.map(a=>{
  const near=[];
  for(let y=Math.max(0,Math.floor(cy)-3);y<=Math.min(h-1,Math.floor(cy)+3);y++)for(let x=Math.max(0,Math.floor(cx)-3);x<=Math.min(w-1,Math.floor(cx)+3);x++)near.push(a[y*w+x]);
  return near.sort((a,b)=>a-b)[near.length>>1];
 });
 const bw=x1-x0,bh=y1-y0;if(bw<1||bh<1)return;
 let found=new Float32Array(bw*bh);
 for(let y=0;y<bh;y++)for(let x=0;x<bw;x++){
  const i=(y+y0)*w+x+x0,near=areaSmooth(2*(1-Math.hypot(x+x0+.5-cx,y+y0+.5-cy)/radius));
  if(near)found[y*bw+x]=255*near*areaSmooth(1.5-Math.hypot(colours[0][i]-want[0],colours[1][i]-want[1],colours[2][i]-want[2])/.14);
 }
 found=boxBlur(boxBlur(found,bw,bh,1),bw,bh,1);
 for(let y=0;y<bh;y++)for(let x=0;x<bw;x++){const i=(y+y0)*w+x+x0;mask[i]=Math.max(mask[i],Math.round(found[y*bw+x]))}
 areaPaint(x0,y0,bw,bh);
}
function areaBrush(ax,ay,bx,by,radius,erase){
 // Soft round brush along a line. Passing twice does not build up within a stroke.
 const {w,h,mask}=area,x0=Math.max(0,Math.floor(Math.min(ax,bx)-radius)),x1=Math.min(w,Math.ceil(Math.max(ax,bx)+radius)),y0=Math.max(0,Math.floor(Math.min(ay,by)-radius)),y1=Math.min(h,Math.ceil(Math.max(ay,by)+radius));
 const dx=bx-ax,dy=by-ay,len=dx*dx+dy*dy;
 for(let y=y0;y<y1;y++)for(let x=x0;x<x1;x++){
  const px=x+.5-ax,py=y+.5-ay,t=len?Math.min(1,Math.max(0,(px*dx+py*dy)/len)):0;
  const v=Math.round(255*areaSmooth(2*(1-Math.hypot(px-t*dx,py-t*dy)/radius))),i=y*w+x;
  mask[i]=erase?Math.min(mask[i],Math.min(area.before[i],255-v)):Math.max(mask[i],v);
 }
 if(x1>x0&&y1>y0)areaPaint(x0,y0,x1-x0,y1-y0);
}
function areaPaint(x0=0,y0=0,bw=area.w,bh=area.h){
 const data=new ImageData(bw,bh),px=data.data,{mask,w}=area;
 for(let y=0,p=0;y<bh;y++)for(let x=0;x<bw;x++,p+=4){px[p]=255;px[p+1]=0;px[p+2]=160;px[p+3]=.6*mask[(y+y0)*w+x+x0]}
 $("areaCanvas").getContext("2d").putImageData(data,x0,y0);
}
function areaChanged(){
 area.file=null;let sum=0;for(const v of area.mask)sum+=v;
 area.share=sum/255/area.mask.length;update();
}
function areaKeep(){area.undo.push(area.mask.slice());if(area.undo.length>30)area.undo.shift()}
function areaClear(){
 // A new photo, or Đặt lại: forget the marks and everything measured from the old photo.
 Object.assign(area,{mask:null,colours:null,image:null,loading:null,undo:[],before:null,last:null,file:null,share:0});
}
async function areaPrepare(){
 const src=state.source;if(area.image||area.loading===src)return;
 area.loading=src;
 const img=new Image();img.src=src.url;
 try{await img.decode()}catch{return}
 if(state.source!==src)return;
 const k=Math.min(1,1024/Math.max(src.w,src.h)),w=Math.max(1,Math.round(src.w*k)),h=Math.max(1,Math.round(src.h*k));
 area.image=img;area.colours=null;
 if(!area.mask||area.w!==w||area.h!==h){
  Object.assign(area,{w,h,mask:new Uint8Array(w*h),undo:[],file:null,share:0});
  $("areaCanvas").width=w;$("areaCanvas").height=h;
 }
 areaPaint();update();
}
function areaFile(){
 return area.file??=new Promise((resolve,reject)=>{
  const {w,h,mask}=area,c=make("canvas"),data=new ImageData(w,h);c.width=w;c.height=h;
  for(let i=0,p=0;i<mask.length;i++,p+=4){data.data[p]=data.data[p+1]=data.data[p+2]=mask[i];data.data[p+3]=255}
  c.getContext("2d").putImageData(data,0,0);
  c.toBlob(b=>b?resolve(b):reject(Error("Không đọc được vùng tô. Hãy tô lại.")),"image/png");
 });
}
function areaView(){
 // Called whenever the picture or its size on screen changes.
 const editing=areaEditing();
 $("areaBar").hidden=$("areaLayer").hidden=!editing;
 $("idle").hidden=editing||!!state.outputs.size;
 $("board").dataset.tool=editing?area.tool:"";
 if(editing)areaPrepare();else $("areaRing").hidden=true;
}
function areaUpdate(){
 const marked=area.share>0,cut=cropActive(),shown=(areaActive()||cut)&&!!state.outputs.size,paused=area.on&&marked&&upscaling()&&!batch.items.length;
 $("areaWrap").hidden=!cropReady();$("areaOn").hidden=upscaling();
 pressed($("areaOff"),!areaActive()&&!cut);pressed($("areaOn"),areaActive());pressed($("cropOn"),cut);
 $("areaStatus").textContent=cut?"Cắt khung":areaActive()?"Tô vùng":"Cả ảnh";
 $("areaNote").hidden=!areaActive()&&!paused&&!cut;$("areaEdit").hidden=!shown;$("areaEdit").textContent=cut?"Sửa khung cắt":"Sửa vùng tô";
 $("areaNote").textContent=cut?"Chỉ lấy phần trong khung: "+dims(crop.box.w,crop.box.h)+" px. Phần ngoài khung bị bỏ khỏi ảnh kết quả, tệp gốc giữ nguyên.":paused?"Khi phóng, cả ảnh được xử lý. Muốn phóng ảnh đã sửa theo vùng: chạy ở Giữ 1×, bấm Chỉnh tiếp, rồi mới chọn mức phóng.":marked?"Đã tô khoảng "+(area.share<.01?"dưới 1":Math.round(100*area.share))+"% ảnh. Phần còn lại giữ nguyên.":"Chưa tô chỗ nào. Hãy chạm hoặc tô lên ảnh.";
 for(const b of all("[data-tool]"))if(b.tagName==="BUTTON")pressed(b,b.dataset.tool===area.tool);
 const [min,max]=areaLimits[area.tool];
 Object.assign($("areaSize"),{min,max});$("areaSize").value=area.size[area.tool];$("areaSizeValue").value=area.size[area.tool]+"%";
 $("areaHelp").textContent=areaHelp[area.tool];
 $("areaUndo").disabled=busy()||!area.undo.length;
 $("areaWipe").disabled=busy()||!marked;$("areaInvert").disabled=busy()||!area.mask;
 // Several edits in a row: use a result as the next starting photo, or go back.
 const done=state.outputs.get(state.active),large=!!done&&(done.w*done.h>16000000||done.size>=64*1024*1024);
 $("goOn").hidden=!done||!!batch.items.length;$("goOn").disabled=busy()||large;
 $("goOn").title=large?"Ảnh này trên 16 MP nên không chỉnh tiếp được trong SR Lab.":"Dùng ảnh này làm ảnh gốc cho bước sau";
 $("goBack").hidden=!state.source?.origin;
 areaView();
}
const areaRadius=()=>area.size[area.tool]/100*Math.max(area.w,area.h);
function areaPoint(e){
 const r=$("areaCanvas").getBoundingClientRect();
 return [(e.clientX-r.left)/r.width*area.w,(e.clientY-r.top)/r.height*area.h];
}
function areaRing(e){
 const show=areaEditing()&&!busy()&&!!area.mask&&e?.pointerType!=="touch"&&!!e;
 $("areaRing").hidden=!show;if(!show)return;
 const [x,y]=areaPoint(e),r=$("areaCanvas").getBoundingClientRect(),d=2*areaRadius()/area.w*r.width;
 Object.assign($("areaRing").style,{width:d+"px",height:d+"px",left:x/area.w*r.width+"px",top:y/area.h*r.height+"px"});
}
let areaDown=null;
$("areaCanvas").onpointerdown=e=>{
 if(e.button!==0||busy()||!area.mask)return;
 areaDown=[e.clientX,e.clientY];
 if(area.tool==="pick")return; // a click marks, a drag still pans the zoomed photo
 e.stopPropagation();e.preventDefault();$("areaCanvas").setPointerCapture(e.pointerId);
 areaKeep();area.before=area.mask.slice();area.last=areaPoint(e);
 areaBrush(...area.last,...area.last,areaRadius(),area.tool==="erase");
};
$("areaCanvas").onpointermove=e=>{
 areaRing(e);if(!area.last)return;
 for(const p of e.getCoalescedEvents?.().length?e.getCoalescedEvents():[e]){const to=areaPoint(p);areaBrush(...area.last,...to,areaRadius(),area.tool==="erase");area.last=to}
};
function areaDrop(){
 // A second finger means a pinch, so the stroke that the first one began is taken back.
 if(!area.last)return;
 area.mask=area.undo.pop();area.last=area.before=null;areaPaint();
}
$("areaCanvas").onlostpointercapture=()=>{if(area.last){area.last=area.before=null;areaChanged()}};
$("areaCanvas").onpointerleave=()=>areaRing();
// Panning captures the pointer, so the click of a tap can arrive at #scroll instead of the canvas.
$("scroll").addEventListener("click",e=>{
 const from=areaDown;areaDown=null;
 if(!from||area.tool!=="pick"||!areaEditing()||busy()||!area.mask||Math.hypot(e.clientX-from[0],e.clientY-from[1])>5)return;
 const [x,y]=areaPoint(e);if(x<0||y<0||x>=area.w||y>=area.h)return;
 areaKeep();areaPick(x,y,areaRadius());areaChanged();
});
function areaUndo(){
 if(busy()||!areaEditing()||!area.undo.length)return;
 area.mask=area.undo.pop();areaPaint();areaChanged();
}
function areaMode(on){
 if(area.on===on||busy())return;
 area.on=on;startOver();
}
$("areaOff").onclick=()=>{cropMode(false);areaMode(false)};
$("areaOn").onclick=()=>{cropMode(false);areaMode(true)};
$("areaEdit").onclick=()=>{startOver();if(!phone.matches)$("stage").scrollIntoView({block:"nearest"})};
for(const b of all("#areaBar [data-tool]"))b.onclick=()=>{area.tool=b.dataset.tool;update()};
$("areaSize").oninput=()=>{area.size[area.tool]=+$("areaSize").value;update()};
$("areaUndo").onclick=areaUndo;
$("areaInvert").onclick=()=>{areaKeep();area.mask=area.mask.map(v=>255-v);areaPaint();areaChanged()};
$("areaWipe").onclick=()=>{areaKeep();area.mask=new Uint8Array(area.mask.length);areaPaint();areaChanged()};
document.addEventListener("keydown",e=>{
 if((e.ctrlKey||e.metaKey)&&!e.shiftKey&&e.key.toLowerCase()==="z"&&tab==="photo"&&areaEditing()&&area.undo.length&&!document.querySelector("dialog[open]")){e.preventDefault();areaUndo()}
});
$("goOn").onclick=async()=>{
 const done=state.outputs.get(state.active);if(busy()||!done)return;
 const src=state.source,origin=src.origin||src.file,steps=(src.steps||0)+1;
 const blob=await (await fetch(done.url)).blob(),file=new File([blob],origin.name,{type:blob.type});
 if(upscaling())setScale(1);
 $("filmAmount").value=0; // it is in the photo already
 await load(file,false,{origin,steps});
};
$("goBack").onclick=()=>{if(state.source?.origin)load(state.source.origin)};
