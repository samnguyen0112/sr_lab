"use strict";
/* Cut-out: only the part inside the frame is restored or enlarged. The page sends the frame's
   corners in photo pixels, and the server cuts before anything else looks at the photo. */
const cropMin=16; // also MIN_SIDE in crop.py
const crop={on:false,box:null,drag:null}; // box: {x,y,w,h} in whole photo pixels
const cropReady=()=>!!state.source&&!batch.items.length;
const cropActive=()=>crop.on&&!!crop.box&&cropReady();
const cropEditing=()=>cropActive()&&!state.outputs.size;
const cropField=()=>{const {x,y,w,h}=crop.box;return [x,y,x+w,y+h].join()};
const cropClamp=(v,low,high)=>Math.min(high,Math.max(low,Math.round(v)));

function cropStart(){
 // Small enough that ×2 and ×3 also work on a 12 MP photo.
 const {w:W,h:H}=state.source,side=n=>Math.max(Math.min(cropMin,n),Math.round(.6*n)),w=side(W),h=side(H);
 return {x:W-w>>1,y:H-h>>1,w,h};
}
function cropPull(from,edge,dx,dy){
 // The frame with some of its sides (n, s, e, w) moved, or all of it when edge is empty.
 const {w:W,h:H}=state.source,mw=Math.min(cropMin,W),mh=Math.min(cropMin,H);
 let {x,y}=from,x2=x+from.w,y2=y+from.h;
 if(!edge)return {x:cropClamp(x+dx,0,W-from.w),y:cropClamp(y+dy,0,H-from.h),w:from.w,h:from.h};
 if(edge.includes("w"))x=cropClamp(x+dx,0,x2-mw);
 if(edge.includes("e"))x2=cropClamp(x2+dx,x+mw,W);
 if(edge.includes("n"))y=cropClamp(y+dy,0,y2-mh);
 if(edge.includes("s"))y2=cropClamp(y2+dy,y+mh,H);
 return {x,y,w:x2-x,h:y2-y};
}
function cropBetween([ax,ay],[bx,by]){
 // A new frame drawn from one spot to another.
 const line=(a,b,n)=>{const least=Math.min(cropMin,n),from=cropClamp(Math.min(a,b),0,n-least);return [from,cropClamp(Math.max(a,b),from+least,n)-from]};
 const [x,w]=line(ax,bx,state.source.w),[y,h]=line(ay,by,state.source.h);
 return {x,y,w,h};
}
function cropSet(box){
 if(["x","y","w","h"].every(k=>box[k]===crop.box[k]))return;
 crop.box=box;cropForget();update();
}
// Advice about another part of the photo no longer applies.
function cropForget(){state.analysis=state.srAnalysis=null;state.motionNote=""}
function cropClear(){Object.assign(crop,{on:false,box:null,drag:null})}
function cropMode(on){
 if(busy()||crop.on===on||on&&!cropReady())return;
 crop.on=on;if(on){area.on=false;crop.box??=cropStart()}
 cropForget();parameterChange();
}
function cropShow(img,original){
 // Beside a result, the original shows only what was inside the frame.
 const {w:W,h:H}=state.source,b=original&&cropActive()&&state.outputs.size?crop.box:null,part=(a,n)=>100*a/n+"%";
 Object.assign(img.style,b?{position:"absolute",left:part(-b.x,b.w),top:part(-b.y,b.h),width:part(W,b.w),height:part(H,b.h)}:{position:"",left:"",top:"",width:"",height:""});
}
function cropView(){
 const editing=cropEditing();
 $("cropBar").hidden=$("cropLayer").hidden=!editing;$("stage").classList.toggle("cropping",editing);if(!editing)return;
 $("idle").hidden=true;$("cropLayer").inert=busy();
 const {w:W,h:H}=state.source,{x,y,w,h}=crop.box,l=100*x/W+"%",t=100*y/H+"%",r=100*(x+w)/W+"%",b=100*(y+h)/H+"%";
 Object.assign($("cropFrame").style,{left:l,top:t,width:100*w/W+"%",height:100*h/H+"%"});
 $("cropShade").style.clipPath=`polygon(evenodd,0 0,100% 0,100% 100%,0 100%,0 0,${l} ${t},${r} ${t},${r} ${b},${l} ${b},${l} ${t})`;
 $("cropSize").textContent="Vùng cắt: "+dims(w,h)+" px";
}
function cropAt(e){
 const r=$("cropLayer").getBoundingClientRect(),{w,h}=state.source;
 return [(e.clientX-r.left)/r.width*w,(e.clientY-r.top)/r.height*h];
}
for(const [edge,name] of Object.entries({n:"Cạnh trên",s:"Cạnh dưới",w:"Cạnh trái",e:"Cạnh phải",nw:"Góc trên trái",ne:"Góc trên phải",sw:"Góc dưới trái",se:"Góc dưới phải"})){
 const b=make("button");b.dataset.edge=edge;b.setAttribute("aria-label",name+" của khung cắt");$("cropFrame").append(b);
}
$("cropLayer").onpointerdown=e=>{
 if(e.button!==0||busy()||!cropEditing())return;
 const edge=e.target.dataset.edge,fresh=edge==null;
 // Outside the frame, touch scrolls the page and a zoomed photo still pans.
 if(fresh&&(e.pointerType==="touch"||$("scroll").classList.contains("pannable")))return;
 e.stopPropagation();$("cropLayer").setPointerCapture(e.pointerId);
 crop.drag={edge,fresh,from:crop.box,at:cropAt(e),x:e.clientX,y:e.clientY};
};
$("cropLayer").onpointermove=e=>{
 const d=crop.drag;if(!d)return;
 if(d.fresh&&!d.moved&&Math.hypot(e.clientX-d.x,e.clientY-d.y)<6)return; // a stray click keeps the frame
 d.moved=true;const to=cropAt(e);
 cropSet(d.fresh?cropBetween(d.at,to):cropPull(d.from,d.edge,to[0]-d.at[0],to[1]-d.at[1]));
};
$("cropLayer").onlostpointercapture=()=>{crop.drag=null};
function cropDrop(){const from=crop.drag?.from;crop.drag=null;if(from)cropSet(from)} // a second finger: that was a pinch
$("cropLayer").onkeydown=e=>{
 const step={ArrowLeft:[-1,0],ArrowRight:[1,0],ArrowUp:[0,-1],ArrowDown:[0,1]}[e.key],edge=e.target.dataset.edge;
 if(!step||edge==null||busy()||!cropEditing())return;
 e.preventDefault();const k=e.shiftKey?10:1;
 cropSet(cropPull(crop.box,edge,step[0]*k,step[1]*k));
};
$("cropOn").onclick=()=>cropMode(true);
$("cropCancel").onclick=()=>cropMode(false);
$("cropReset").onclick=()=>cropSet(cropStart());
