"use strict";
/* Phones: the photo fills the screen, the settings sit under it as tabs, and the main button stays
   in reach. The same elements serve the desktop layout; here they are only moved. Also the touch
   gestures of both tabs, on any touch screen. The page script decides what counts as a phone. */
const views={
 photo:{
  tab:$("photoTab"),stage:$("stage"),scroll:$("scroll"),board:$("board"),box:$("splitbox"),split:$("split"),what:"ảnh",
  moved:()=>splitMoved(),zoomTo:(z,at)=>zoom(z,at),size:()=>boardSize(),zoomed:()=>state.zoom,
  ready:()=>!!state.source,compared:()=>!!state.outputs.size,sides:()=>[$("before").value,$("after").value],
  // A finger that draws, or moves the frame, is not a pan. Tapping to pick an area is not a zoom either.
  owns:target=>areaEditing()&&area.tool!=="pick"||cropEditing()&&!!target.closest("#cropFrame"),
  picks:()=>areaEditing()&&area.tool==="pick",drop(){areaDrop();cropDrop()},
  panels:[["method","Cách xử lý"],["strength","Độ mạnh"],["size","Cỡ ảnh"],["area","Vùng"],["more","Khác"]],
  values:()=>({
   method:state.multi?"So sánh "+state.chosen.length:(methods[state.chosen[0]]?.[0]||"").replace("Phóng bằng AI","Phóng AI"),
   strength:$("strengthWrap").hidden?"—":$("strength").value+"%",
   size:upscaling()?(state.scale==="4k"?"Vừa 4K":times(state.scale)):"Giữ 1×",
   area:cropActive()?"Cắt vùng":areaActive()?"Vùng chọn":"Cả ảnh",
   more:$("format").value.toUpperCase()+(+$("filmAmount").value?" · hạt":"")}),
  off:()=>({strength:$("strengthWrap").hidden&&$("denoiseWrap").hidden&&$("blurTools").hidden,area:$("areaWrap").hidden}),
  moves:{rail:["advancedMethods"],info:["resultMeta"],strip:["batchAdd"],area:["areaBar","cropBar"],status:["batchMeta","batchNote","frameAlert"],extra:["pair","goOn","goBack","toggleSample"],actions:["run","choose","keep","batchRun","batchKeep"]}
 },
 video:{
  tab:$("videoTab"),stage:$("vStage"),scroll:$("vScroll"),board:$("vBoard"),box:$("vSplitbox"),split:$("vSplit"),what:"video",
  moved:()=>vSplit(),zoomTo:(z,at)=>vZoom(z,at),size:()=>vBoardSize(),zoomed:()=>v.zoom,
  ready:()=>!!v.clip,compared:()=>showing(),sides:()=>[$("vBefore").value,$("vAfter").value],
  owns:()=>false,picks:()=>false,drop(){},
  panels:[["method","Cách phóng"],["part","Đoạn"],["size","Cỡ video"],["light","Nhấp nháy"],["more","Khác"]],
  values:()=>({
   method:v.scale===1?"—":v.multi?"So sánh "+v.chosen.length:(vMethods[v.chosen[0]]?.[0]||"").replace("AI ghép khung","Ghép khung").replace("AI từng khung","Từng khung"),
   part:$("vLengthValue").value||"—",size:v.scale===1?"Giữ 1×":"×"+v.scale,light:steady()?"Khử":"Tắt",more:"MP4"}),
  off:()=>({method:v.scale===1}),
  moves:{info:["vResultMeta"],status:["vAlert"],extra:["vPair","vSpeed","vSample","vSampleLight"],actions:["vChoose","vRun","vDownload"]}
 }
};
const icon=path=>'<svg viewBox="0 0 24 24"><path d="'+path+'"/></svg>';

// --- Layout ---------------------------------------------------------------
for(const view of Object.values(views)){
 const {tab,stage}=view,aside=view.aside=tab.querySelector("aside"),bar=tab.querySelector(".filebar");
 const box=(name,tag="div")=>{const node=make(tag);node.className=name;return node};
 const see=box("see"),dock=view.dock=box("dock","nav"),status=box("notes"),actions=box("actions"),extra=box("others");
 // Beside the name: hold for the original, back to the whole picture, full screen.
 const hold=view.hold=make("button"),fits=view.fits=make("button"),full=make("button"),leave=box("leave","button");
 hold.innerHTML=icon("M2 12s4-7 10-7 10 7 10 7-4 7-10 7S2 12 2 12zm10 3a3 3 0 1 0 0-6 3 3 0 0 0 0 6z");hold.title="Giữ để xem "+view.what+" gốc";
 full.innerHTML=icon("M9 4H4v5m11-5h5v5M9 20H4v-5m11 5h5v-5");full.title="Xem toàn màn hình";
 leave.innerHTML='<svg><use href="#close"/></svg>';leave.title="Thoát toàn màn hình";
 for(const b of [hold,full,leave])b.setAttribute("aria-label",b.title);
 hold.onpointerdown=e=>{hold.setPointerCapture(e.pointerId);peek(view,true)};
 hold.onlostpointercapture=()=>peek(view,false);
 hold.onkeydown=e=>{if(e.key===" "||e.key==="Enter"){e.preventDefault();peek(view,true)}};
 hold.onkeyup=hold.onblur=()=>peek(view,false);
 fits.onclick=()=>view.zoomTo(view.zoomed()?0:closer(view));
 full.onclick=()=>fullView(true);leave.onclick=()=>fullView(false);
 see.append(hold,fits,full);bar.append(see);stage.append(leave);
 const coach=view.coach=box("coach","p");coach.hidden=true;coach.textContent="Kéo để so · Giữ để xem gốc · Chụm để phóng";stage.append(coach);
 dock.setAttribute("aria-label","Thiết lập");
 for(const [key,label] of view.panels){
  const b=make("button");b.dataset.panel=key;b.append(make("b"),make("span",label));
  b.onclick=()=>openPanel(view,aside.dataset.open===key?"":key);dock.append(b);
 }
 extra.dataset.panel="more";aside.append(extra);tab.append(status,dock,actions);
 aside.dataset.open="method";
 view.places={rail:$("rail"),info:bar.querySelector(".info"),strip:$("batch"),area:$("areaWrap"),status,extra,actions};
 for(const ids of Object.values(view.moves))for(const id of ids){const mark=document.createComment(id);$(id).before(mark);$(id).home=mark}
}
for(const id of ["description","vDescription"])$(id).onclick=()=>$(id).classList.toggle("whole"); // two lines unless tapped
function openPanel(view,key){
 view.aside.dataset.open=key;view.aside.scrollTop=0;viewUpdate(view);
 for(const row of [view.aside.querySelector(".rail"),view.tab.querySelector("#chips,#vChips")])row.querySelector("[aria-pressed=true]")?.scrollIntoView({block:"nearest",inline:"center"});
}
function viewUpdate(view){
 // Runs after every change of either tab, also on the desktop, where nothing of this shows.
 const {tab,aside,dock}=view,open=aside.dataset.open,values=view.values(),off=view.off(),photo=view===views.photo;
 for(const b of dock.children){
  const key=b.dataset.panel;b.firstChild.textContent=values[key];b.disabled=!!off[key];
  b.setAttribute("aria-expanded",String(open===key));
 }
 if(off[open])aside.dataset.open="";
 tab.classList.toggle("compared",view.compared());
 tab.classList.toggle("many",(photo?state.outputs.size:showing()?v.outputs.files.size-1:0)>1);
 tab.classList.toggle("demo",photo?isDemo():!!v.sample);
 for(const r of aside.querySelectorAll("input[type=range]"))r.style.setProperty("--fill",100*(r.value-r.min)/Math.max(.001,r.max-r.min)+"%");
 if(photo){tab.classList.toggle("running",batch.running);$("blurTools").dataset.panel=upscaling()?"size":"strength"}
 view.hold.hidden=!view.compared();
 if(view.ready())view.fits.textContent=view.zoomed()?Math.round(100*view.zoomed())+"%":"Vừa";
 view.fits.setAttribute("aria-label",view.zoomed()?"Đang xem "+view.fits.textContent+". Bấm để vừa khung":"Đang vừa khung. Bấm để xem gần");
 if(view.compared()&&!busy()&&!vBusy())coach(view);
}
function place(){
 document.documentElement.classList.toggle("phone",phone.matches);
 for(const view of Object.values(views))for(const [place,ids] of Object.entries(view.moves))for(const id of ids)
  if(phone.matches)view.places[place].append($(id));else $(id).home.after($(id));
 // An iPhone saves a photo to the library only through the share sheet, which can also save a file.
 const byShare=phone.matches&&canShare&&!android;
 document.documentElement.classList.toggle("byshare",byShare);$("shareLabel").textContent=byShare?"Lưu ảnh":"Chia sẻ";
 $("choose").textContent=phone.matches?"Chọn ảnh":"Mở ảnh khác";$("vChoose").textContent=phone.matches?"Chọn video":"Mở video khác";
 for(const o of $("vSpeed").options)o.textContent=(phone.matches?"Phát ":"")+o.value.replace(".",",")+"×";
 if(phone.matches){for(const item of batch.items)thumb(item)}else fullView(false);
 update();vUpdate();
}
phone.addEventListener("change",place);
addEventListener("DOMContentLoaded",place);

// Full screen has its own step in the history, so the phone's Back leaves it and not the page.
const isFull=()=>document.documentElement.classList.contains("full");
function fullView(on){
 if(on===isFull())return;
 if(!on){history.back();return}
 history.pushState({full:true},"");document.documentElement.classList.add("full");
}
addEventListener("popstate",()=>document.documentElement.classList.remove("full"));

// --- Photo list as a strip of thumbnails -----------------------------------
let thumbs=Promise.resolve();
async function drawable(file){
 const img=new Image(),url=URL.createObjectURL(file);img.src=url;
 try{await img.decode();return img}finally{URL.revokeObjectURL(url)}
}
function thumb(item){
 // One after another: reading a 12 MP photo takes tens of MB of memory for a moment.
 if(item.thumb||!phone.matches)return;
 const c=item.thumb=make("canvas");c.width=c.height=168;item.open.prepend(c);
 thumbs=thumbs.then(async()=>{
  const pic=await createImageBitmap(item.file).catch(()=>drawable(item.file)),k=168/Math.min(pic.width,pic.height),w=pic.width*k,h=pic.height*k,x=c.getContext("2d");
  x.imageSmoothingQuality="high";x.drawImage(pic,(168-w)/2,(168-h)/2,w,h);pic.close?.();
 }).catch(()=>{c.hidden=true}); // the row then shows its number
}

// --- Gestures --------------------------------------------------------------
const between=(x,low,high)=>Math.min(high,Math.max(low,x));
const fitted=view=>fitScale(view.scroll,...view.size());
const closer=view=>{const f=fitted(view);return between(1,2.5*f,5*f)}; // 100%, unless that is hardly closer or far too close
function peek(view,on){
 // Holding shows the whole original. Letting go shows the whole result, since a small change is
 // easiest to see when the picture flips in place; the next drag brings the divider back.
 const [a,b]=view.sides(),{stage,split}=view;
 if(!view.compared()||on===!!stage.dataset.peek)return;
 stage.dataset.peek=on?(b==="original"?"right":"left"):"";
 if(!on&&(a==="original"||b==="original")){split.value=a==="original"?0:1000;view.moved()}
}
function touchView(view){
 const {stage,scroll,board,split}=view,fingers=new Map();
 let mode="",from=null,holding,single,last=null,todo=null,glide=0,trail=[];
 // At most one change per drawn frame, always with the newest position.
 const soon=fn=>{if(!todo)requestAnimationFrame(()=>{const f=todo;todo=null;f()});todo=fn};
 const settle=()=>{if(todo){todo();todo=()=>{}}};
 const middle=()=>{const [a,b]=fingers.values();return{x:(a.x+b.x)/2,y:(a.y+b.y)/2,gap:Math.hypot(a.x-b.x,a.y-b.y)||1}};
 function one(p,time,target){
  const box=view.box.getBoundingClientRect();
  from={...p,time,stopped:!!glide,left:scroll.scrollLeft,top:scroll.scrollTop,box,line:box.left+box.width*split.value/1000};
  cancelAnimationFrame(glide);glide=0;trail=[];
  mode=view.owns(target)?"tool":"wait";
  if(mode==="wait"&&view.compared())holding=setTimeout(()=>{mode="hold";peek(view,true)},230);
 }
 function pinch(){
  clearTimeout(holding);if(mode==="hold")peek(view,false);if(mode==="tool")view.drop();
  settle();cancelAnimationFrame(glide);glide=0;
  const m=middle(),p=board.getBoundingClientRect(),room=scroll.getBoundingClientRect(),z=board.offsetWidth/view.size()[0],f=fitted(view);
  mode="pinch";from={gap:m.gap,z,now:z,p,room,u:(m.x-p.left)/p.width,w:(m.y-p.top)/p.height,least:Math.min(f,z),most:Math.max(4,8*f),at:[m.x,m.y]};
 }
 function pinched(m){
  const {p,room,z}=from,now=between(z*m.gap/from.gap,from.least,from.most),k=now/z;
  // The same resting place as after the pinch: centred while it fits, otherwise without an empty edge.
  const side=(at,share,size,start,space)=>{const s=size*k;return s<=space?start+(space-s)/2:between(at-share*s,start+space-s,start)};
  Object.assign(from,{now,at:[m.x,m.y]});
  board.style.transform=`translate(${side(m.x,from.u,p.width,room.left,room.width)-p.left}px,${side(m.y,from.w,p.height,room.top,room.height)-p.top}px) scale(${k})`;
  view.moved();
 }
 function coast(){
  // Keep moving after a flick, slower and slower.
  const end=trail.at(-1),start=trail.find(t=>end.time-t.time<90);
  if(!end||end===start||performance.now()-end.at>60)return;
  let vx=(end.x-start.x)/(end.time-start.time),vy=(end.y-start.y)/(end.time-start.time),x=scroll.scrollLeft,y=scroll.scrollTop,then=performance.now();
  const step=now=>{
   const dt=between(now-then,0,32);then=now;x-=vx*dt;y-=vy*dt;scroll.scrollLeft=x;scroll.scrollTop=y;view.moved();
   vx*=.996**dt;vy*=.996**dt;glide=Math.hypot(vx,vy)>.03?requestAnimationFrame(step):0;
  };
  glide=requestAnimationFrame(step);
 }
 function tapped(p,time){
  if(view.picks()||from.stopped)return;
  if(last&&time-last.time<300&&Math.hypot(p.x-last.x,p.y-last.y)<36){
   clearTimeout(single);last=null;view.zoomTo(view.zoomed()?0:closer(view),[p.x,p.y]);return;
  }
  last={...p,time};if(phone.matches)single=setTimeout(()=>fullView(!isFull()),300);
 }
 const button=e=>e.target.closest("button,a,input")&&!e.target.closest("#cropFrame");
 stage.addEventListener("pointerdown",e=>{
  if(e.pointerType==="mouse"||button(e)||!view.ready())return;
  if(fingers.size===2){e.stopPropagation();return}
  const p={x:e.clientX,y:e.clientY};fingers.set(e.pointerId,p);view.coach.hidden=true;
  if(fingers.size===1)one(p,e.timeStamp,e.target);else{e.stopPropagation();pinch()}
 },true);
 stage.addEventListener("pointermove",e=>{
  if(!fingers.has(e.pointerId))return;
  const p={x:e.clientX,y:e.clientY},dx=p.x-from.x,dy=p.y-from.y;fingers.set(e.pointerId,p);
  if(mode==="pinch"){e.stopPropagation();if(fingers.size===2){const m=middle();soon(()=>pinched(m))}return}
  if((mode==="wait"||mode==="hold")&&Math.hypot(dx,dy)>8){
   clearTimeout(holding);if(mode==="hold")peek(view,false);
   const near=Math.abs(from.x-from.line)<=28,pans=scroll.classList.contains("pannable");
   // Close up, one finger moves the picture unless it starts on the divider.
   mode=view.compared()&&(near||!pans)&&!stage.classList.contains("mapping")?"split":pans?"pan":"none";
   from.grab=near?from.line-from.x:0; // starting on the divider, it does not jump under the finger
  }
  if(mode==="split")soon(()=>{split.value=1000*(p.x+from.grab-from.box.left)/Math.max(1,from.box.width);view.moved()});
  else if(mode==="pan"){
   trail.push({...p,time:e.timeStamp,at:performance.now()});if(trail.length>12)trail.shift();
   soon(()=>{scroll.scrollLeft=from.left-dx;scroll.scrollTop=from.top-dy;view.moved()});
  }
 },true);
 const lift=e=>{
  const p=fingers.get(e.pointerId);if(!fingers.delete(e.pointerId))return;
  clearTimeout(holding);settle();
  if(mode==="pinch"){
   e.stopPropagation();if(fingers.size!==1)return;
   view.zoomTo(from.now<=1.02*fitted(view)?0:from.now,from.at);
   // The finger that stays goes on moving the picture.
   one([...fingers.values()][0],e.timeStamp,stage);clearTimeout(holding);
   mode=scroll.classList.contains("pannable")?"pan":"none";return;
  }
  if(mode==="hold")peek(view,false);
  else if(mode==="pan"&&e.type==="pointerup")coast();
  else if(mode==="wait"&&e.type==="pointerup")tapped(p,e.timeStamp);
  mode="";
 };
 stage.addEventListener("pointerup",lift,true);stage.addEventListener("pointercancel",lift,true);
 stage.addEventListener("contextmenu",e=>e.preventDefault()); // a long press must not open a menu
 // Dragging the divider in from the very edge would otherwise go back a page on an iPhone.
 stage.addEventListener("touchstart",e=>{const x=e.touches[0].clientX;if(view.compared()&&!button(e)&&(x<26||x>innerWidth-26)&&e.cancelable)e.preventDefault()},{passive:false});
}
if(touch)for(const view of Object.values(views))touchView(view);
function coach(view){
 // Once per phone, with the first result.
 try{if(!touch||localStorage.coached)return;localStorage.coached="1"}catch{return}
 view.coach.hidden=false;setTimeout(()=>{view.coach.hidden=true},7000);
}
