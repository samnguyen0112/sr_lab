/* What the page shows and which buttons are in reach, on a phone and on the computer.
   phone.test.mjs runs these too. Alone: node --test tests/browser/page.mjs */
import assert from "node:assert/strict";
import {describe} from "node:test";
import {check,wait} from "./setup.mjs";

const A="astronaut-noise.png",B="nasa-astronaut.png",C="v4-anh-nho-tham-chieu.png";
const NOTICE="$('noticeText').textContent",RUN="!!$('run').offsetWidth&&!$('run').disabled";
const DONE="!!state.active&&!state.job";
const listDone=n=>`batch.items.length===${n}&&!busy()&&!batch.fetching&&batch.items.every(i=>i.saved)`;
const runList=method=>`state.chosen=['${method}'];update();void runBatch()`;

describe("The run button",{concurrency:3},()=>{
 check("comes back when a finished list is closed before its photos are saved",async({page})=>{
  await page.choose(A,B);await page.js(runList("photo"));await page.until(listDone(2));
  assert.match(await page.js("$('batchKeep').textContent"),/Lưu 2 ảnh/);
  await page.js("$('batchClose').click()");
  assert.equal(await page.js(RUN),true,"right after Close");
  await page.choose(C);
  assert.equal(await page.js(RUN),true,"with a new photo");
 });
 check("comes back when the last photo of such a list is dropped",async({page})=>{
  await page.choose(A,B);await page.js(runList("photo"));await page.until(listDone(2));
  await page.js("for(const b of [...document.querySelectorAll('#batchList .drop')])b.click()");
  assert.equal(await page.js(RUN),true);
 });
});

describe("The measurement",{concurrency:3},()=>{
 const measure=async(page,scale,method)=>{
  await page.js(`setScale(${scale});state.chosen=['${method}'];update()`);
  for(const kind of await page.js("[...$('degradation').options].map(o=>o.value)")){
   await page.js(`notify();$('degradation').value='${kind}';$('bench').click()`);
   await page.until("!busy()",40);
   assert.equal(await page.js(NOTICE),"",kind);
   assert.ok(await page.js("$('report').open&&$('rows').children.length>1"),kind);
   assert.doesNotMatch(await page.js("$('protocol').textContent"),/undefined|NaN/,kind);
   await page.js("$('report').close()");
  }
 };
 check("opens its table for every simulated fault at 1×",({page})=>measure(page,1,"deblock"),{phone:false});
 check("opens its table for every simulated fault when enlarging",({page})=>measure(page,2,"sr_lanczos"),{phone:false});
});

describe("What went wrong",{concurrency:3},()=>{
 check("a fault of the page itself is not called a lost connection",async({page})=>{
  await page.choose(B);
  await page.js("result=()=>{throw TypeError('page')};state.chosen=['photo'];update();void run(false)");
  await page.until("!busy()&&!$('notice').hidden");
  assert.match(await page.js(NOTICE),/Trang không hiện được kết quả.*tải lại trang/i);
 },{phone:false});
 check("and does not lose a finished video: opening the page again shows it",async({page,proxy})=>{
  await page.js("showTab('video')");await page.until("!!v.clip&&!vBusy()");
  await page.js("dropResults=()=>{throw TypeError('page')};v.chosen=['vsr_bicubic'];$('vLength').value=1;vUpdate();$('vRun').click()");
  await page.until("!$('vNotice').hidden&&!v.job",40);
  assert.match(await page.js("$('vNoticeText').textContent"),/Trang không hiện được kết quả/);
  await wait(300);await page.reload();await page.until("!!v.outputs&&!v.job");
  assert.equal(proxy.count("POST /api/video/run"),1);
 });
 check("a lost connection still is",async({page})=>{
  await page.choose(B);
  await page.js("window.fetch=()=>Promise.reject(new TypeError('Failed to fetch'));state.chosen=['photo'];update();void run(false)");
  await page.until("!busy()&&!$('notice').hidden");
  assert.match(await page.js(NOTICE),/Không kết nối được SR Lab/);
 },{phone:false});
});

describe("The top of the page",()=>{
 check("has room for the percentage of a video",async({page})=>{
  for(const [w,h] of [[393,700],[390,700],[360,640],[320,568],[844,390]])for(const tab of ["photo","video"]){
   await page.resize(w,h);await page.js(`showTab('${tab}');$('vTabNote').textContent=' · 100%'`);
   const [left,right,wide,width,height,name]=await page.js(`(b=>{const r=b.getBoundingClientRect();return [r.left,r.right,document.documentElement.scrollWidth,r.width,r.height,b.getAttribute('aria-label')]})($('${tab==="video"?"vOpen":"open"}'))`),at=`${tab} at ${w} px`;
   assert.ok(left>=0&&right<=w,at+": "+left+" to "+right);
   assert.ok(wide<=w,at+" scrolls sideways");
   assert.ok(width>=44&&height>=44,at+" is too small to tap");
   assert.ok(name,at+" has no name");
  }
 });
});

describe("Notices",{concurrency:3},()=>{
 const KIND="[$('notice').dataset.kind,$('notice').getAttribute('role')]",SHOWN="!$('notice').hidden";
 check("being stopped is news, not an error",async({page})=>{
  await page.choose(B);await page.js("state.chosen=['learned'];update();void run(false)");await wait(500);
  await page.js("$('cancel').click()");await page.until("!busy()&&"+SHOWN);
  assert.match(await page.js(NOTICE),/Đã dừng/);assert.deepEqual(await page.js(KIND),["info","status"]);
 });
 check("so is a photo without a face",async({page})=>{
  await page.choose(B);await page.js("state.chosen=['photo'];update();void run(false)");await page.until(DONE);
  await page.js("state.outputs.get('photo').faces=0;result('photo')");
  assert.match(await page.js(NOTICE),/Không thấy khuôn mặt/);assert.deepEqual(await page.js(KIND),["info","status"]);
 });
 check("a file that cannot be opened is an error, skipped files are a reminder",async({page})=>{
  await page.js("openFiles([new File(['x'],'a.txt',{type:'text/plain'})])");await page.until(SHOWN);
  assert.deepEqual(await page.js(KIND),["error","alert"]);
  await page.js("fetch('/api/sample').then(r=>r.blob()).then(b=>openFiles([new File([b],'a.png',{type:'image/png'}),new File([b],'b.png',{type:'image/png'}),new File(['x'],'a.txt',{type:'text/plain'})]))");
  await page.until("batch.items.length===2&&!busy()&&"+SHOWN);
  assert.match(await page.js(NOTICE),/bỏ qua 1 tệp/);assert.deepEqual(await page.js(KIND),["warn","status"]);
 });
 check("the video tab tells them apart as well",async({page})=>{
  await page.js("vNotify('a','info')");assert.deepEqual(await page.js("[$('vNotice').dataset.kind,$('vNotice').getAttribute('role')]"),["info","status"]);
  await page.js("vNotify('b')");assert.deepEqual(await page.js("[$('vNotice').dataset.kind,$('vNotice').getAttribute('role')]"),["error","alert"]);
 });
});

describe("Only one button at a time is filled",{concurrency:3},()=>{
 // Not counted: buttons over the photo, and the small crosses in the photo list.
 const FILLED=`[...document.querySelectorAll('button,a.btn')].filter(b=>{
  if(!b.offsetWidth||b.closest('#stage,#vStage,dialog,#batchList'))return false;
  const [r,g,b_,a=1]=getComputedStyle(b).backgroundColor.match(/[0-9.]+/g).map(Number);return a===1&&r+g+b_<380;
 }).map(b=>b.id)`;
 const only=async(page,ids,when)=>{await wait(300);assert.deepEqual(await page.js(FILLED),ids,when)}; // colours fade over
 const walk=(save,keep)=>async({page})=>{
  await page.choose(B);await only(page,["run"],"a photo is open");
  await page.js("state.chosen=['photo'];update();void run(false)");await page.until(DONE);
  await only(page,[save],"it is finished");
  await page.choose(A,B);await only(page,["batchRun"],"a list is open");
  await page.js(runList("photo"));await page.until(listDone(2));
  await only(page,[keep],"the list is finished");
 };
 check("on a phone",walk("share","batchKeep"));
 check("on the computer",walk("download","batchRun"),{phone:false});
 check("in the video tab",async({page})=>{
  await page.js("showTab('video')");await page.until("!!v.clip&&!vBusy()");
  await only(page,["vRun"]);
  await page.js("v.chosen=['vsr_bicubic'];$('vLength').value=1;vUpdate();$('vRun').click()");await page.until("!!v.outputs&&!v.job",40);
  await only(page,["vDownload"]);
 },{phone:false});
});

describe("On the computer",{concurrency:3},()=>{
 // Is the middle of this button in the window, with nothing over it?
 const REACHED=id=>`(b=>{const r=b.getBoundingClientRect();return r.width>0&&r.left>=0&&r.top>=0&&r.right<=innerWidth&&r.bottom<=innerHeight&&b.contains(document.elementFromPoint(r.left+r.width/2,r.top+r.height/2))})($('${id}'))`;
 const SCROLLS="[document.documentElement.scrollHeight-innerHeight,document.documentElement.scrollWidth-innerWidth]";
 const unfold="all('.fold>button').forEach(b=>{if(b.getAttribute('aria-expanded')!=='true')b.click()});scrollTo(0,0)";
 check("the run button is in the window without scrolling, whatever is open",async({page})=>{
  await page.choose(B);
  for(const open of [false,true])for(const [tab,run] of [["photo","run"],["video","vRun"]]){
   await page.js(`showTab('${tab}')`);if(tab==="video")await page.until("!!v.clip&&!vBusy()");
   if(open)await page.js(unfold+";state.chosen=['restore'];update()");
   // The window with a normal bar on top, a page enlarged to 125% (low) and to 200% (narrow).
   for(const [w,h] of [[1440,900],[1280,720],[1920,1080],[1024,560],[960,480],[800,900],[720,450]]){
    await page.resize(w,h);await wait(150);const at=`${tab} at ${w} × ${h}`+(open?", all open":"");
    assert.equal(await page.js(REACHED(run)),true,at);
    const [down,across]=await page.js(SCROLLS);
    assert.ok(across<=0,at+" scrolls sideways");
    if(w>=916&&h>=620)assert.ok(down<=0,at+" scrolls down");
   }
  }
 },{phone:false});
 check("the last setting can be scrolled to, and the button does not cover it",async({page})=>{
  await page.choose(B);await page.js(unfold);
  for(const [w,h] of [[1280,720],[1024,560],[800,900]]){
   await page.resize(w,h);await page.js("$('reset').scrollIntoView({block:'end'});scrollTo(0,document.documentElement.scrollHeight)");await wait(150);
   assert.equal(await page.js(REACHED("reset")),true,`${w} × ${h}`);
  }
 },{phone:false});
 check("nine ways to work are in sight, the others are folded up",async({page})=>{
  const seen=box=>page.js(`all('#${box} .method').filter(b=>b.offsetWidth).map(b=>b.dataset.method)`);
  assert.deepEqual(await seen("methods"),["auto","learned","ml_denoise","deblur","jpeg_ai","shadows","letters","tone","portrait"]);
  assert.deepEqual(await seen("advancedMethods"),[]);
  await page.js("$('advanced').firstElementChild.click()");
  assert.deepEqual(await seen("advancedMethods"),["landscape","phone","denoise","deblock","detail","restore","photo","face"]);
  assert.equal(await page.js("$('advanced').firstElementChild.getAttribute('aria-expanded')"),"true");
 },{phone:false});
 check("a folded part tells what is chosen in it",async({page})=>{
  const says=id=>page.js(`$('${id}').textContent`);
  assert.deepEqual([await says("advancedStatus"),await says("areaStatus"),await says("fileStatus")],["8 cách","Cả ảnh","PNG"]);
  await page.js("state.chosen=['restore'];$('format').value='jpg';$('filmAmount').value=20;parameterChange();cropMode(true)");
  assert.deepEqual([await says("advancedStatus"),await says("areaStatus"),await says("fileStatus")],["Phục hồi kết hợp","Cắt vùng","JPG · hạt phim"]);
 },{phone:false});
 check("a result can be saved without scrolling, also in a low or narrow window",async({page})=>{
  await page.choose(B);await page.js("state.chosen=['photo'];update();void run(false)");await page.until(DONE);
  assert.doesNotMatch(await page.js("$('resultMeta').textContent"),/ 0,0 giây/,"it took some time");
  for(const [w,h] of [[1280,720],[1024,560],[960,480],[800,900]]){
   await page.resize(w,h);await wait(150);assert.equal(await page.js(REACHED("download")),true,`${w} × ${h}`);
  }
 },{phone:false});
 check("a long name and a long notice push nothing out of the window",async({page})=>{
  await page.resize(1024,640);
  await page.js("fetch('/api/sample').then(r=>r.blob()).then(b=>openFiles([new File([b],'a'.repeat(200)+' '+'b'.repeat(40)+'.png',{type:'image/png'})]))");
  await page.until("!busy()&&state.source.file.name.length>200");
  await page.js("state.chosen=['photo'];update();void run(false)");await page.until(DONE);
  await page.js("notify('Không mở được thư mục D:\\\\\\\\'+'c'.repeat(300)+'. Hãy thử lại.')");await wait(200);
  for(const id of ["run","download","swap","peek","dismiss"])assert.equal(await page.js(REACHED(id)),true,id);
  assert.ok(await page.js("$('stage').offsetHeight>150"));
  assert.ok((await page.js(SCROLLS)).every(n=>n<=0));
 },{phone:false});
 check("a long photo list leaves room for the photo",async({page})=>{
  await page.js("fetch('/api/sample').then(r=>r.blob()).then(b=>openFiles(Array.from({length:30},(_,n)=>new File([b],n+'.png',{type:'image/png',lastModified:n}))))");
  await page.until("batch.items.length===30&&!busy()");
  for(const [w,h] of [[1440,900],[1000,640]]){
   await page.resize(w,h);await wait(150);
   assert.equal(await page.js(REACHED("batchRun")),true,`${w} × ${h}`);
   assert.equal(await page.js(REACHED("run")),true,`${w} × ${h}`);
   assert.ok(await page.js("$('batch').offsetHeight<=.41*$('photoTab').offsetHeight&&$('stage').offsetHeight>150"),`${w} × ${h}`);
  }
 },{phone:false});
 check("the photo being worked on stays in sight in a long list",async({page})=>{
  await page.js("fetch('/api/sample').then(r=>r.blob()).then(b=>openFiles(Array.from({length:14},(_,n)=>new File([b],n+'.png',{type:'image/png',lastModified:n}))))");
  await page.until("batch.items.length===14&&!busy()");await page.js(runList("photo"));await page.until(listDone(14),60);
  assert.ok(await page.js("(([a,b])=>a.top>=b.top-1&&a.bottom<=b.bottom+1)([batch.items[13].row,$('batchList')].map(n=>n.getBoundingClientRect()))"));
 },{phone:false});
 check("the original can be looked at alone, and swapped with the result",async({page})=>{
  await page.choose(B);await page.js("state.chosen=['photo'];update();void run(false)");await page.until(DONE);
  const seen="[$('stage').dataset.peek||'',$('peek').getAttribute('aria-pressed')]",sides="[$('before').value,$('after').value]";
  await page.js("$('peek').click()");assert.deepEqual(await page.js(seen),["left","true"]);
  await page.js("$('peek').click()");assert.deepEqual(await page.js(seen),["","false"]);
  await page.js("$('swap').click()");assert.deepEqual(await page.js(sides),["photo","original"]);
  await page.js("$('peek').click()");assert.deepEqual(await page.js(seen),["right","true"]);
  await page.js("$('swap').click()");assert.deepEqual(await page.js(seen),["","false"],"a new pair is shown as a pair");
 },{phone:false});
 check("the lists of pictures to compare come with the second result",async({page})=>{
  const seen="['before','swap','after','chips'].map(id=>!!$(id).offsetWidth)";
  await page.choose(B);await page.js("state.chosen=['photo'];update();void run(false)");await page.until(DONE);
  assert.deepEqual(await page.js(seen),[false,true,false,false]);
  await page.js("state.multi=true;state.chosen=['photo','tone'];update();void run(false)");await page.until("state.outputs.size===2&&!state.job");
  assert.deepEqual(await page.js(seen),[true,true,true,true]);
 },{phone:false});
});

describe("The settings on a phone",()=>{
 check("each of the five buttons opens its own settings and nothing else",async({page})=>{
  await page.choose(B);
  const ids=["scales","rail","strengthWrap","areaSeg","formatWrap","filmWrap","multi","measure","reset"];
  for(const [key,want] of [["method",["rail"]],["strength",["strengthWrap"]],["size",["scales"]],["area",["areaSeg"]],["more",["formatWrap","filmWrap","multi","measure","reset"]]]){
   await page.js(`openPanel(views.photo,'${key}')`);await wait(100);
   assert.deepEqual(await page.js(`${JSON.stringify(ids)}.filter(id=>$(id).offsetHeight)`),want,key);
   assert.equal(await page.js("views.photo.aside.scrollTop"),0,key);
  }
  await page.js("openPanel(views.photo,'area')");
  assert.equal(await page.js("getComputedStyle($('areaSeg')).backgroundColor===getComputedStyle($('scales')).backgroundColor"),true);
 });
});

describe("A result stays while the settings change",{concurrency:3},()=>{
 const NOTE="$('staleNote').offsetWidth?$('staleNote').textContent:''",URLS="[...state.outputs.values()].map(o=>o.url).join()";
 const go=(page,method)=>page.js(`state.chosen=['${method}'];update();void run(false)`);
 const set=(id,value)=>`$('${id}').value='${value}';$('${id}').dispatchEvent(new Event('${id==="format"||id==="first"?"change":"input"}'))`;
 const changes=phone=>check(phone?"on a phone":"on the computer",async({page})=>{
  await page.choose(B);await go(page,"photo");await page.until(DONE);
  const url=await page.js(URLS),strength=await page.js("$('strength').value"),format=await page.js("$('format').value");
  assert.equal(await page.js(NOTE),"");
  for(const [change,back] of [[set("strength",20),set("strength",strength)],[set("filmAmount",30),set("filmAmount",0)],[set("format",format==="png"?"jpg":"png"),set("format",format)],["state.chosen=['tone'];update()","state.chosen=['photo'];update()"]]){
   await page.js(change);assert.match(await page.js(NOTE),/Thiết lập đã đổi/,change);assert.equal(await page.js(URLS),url,change);
   assert.ok(await page.js("!!$('download').getAttribute('href')&&$('rightImg').src===state.outputs.get('photo').url"),change);
   await page.js(back);assert.equal(await page.js(NOTE),"",back);
  }
 },{phone});
 changes(true);changes(false);
 check("until the new one is there",async({page})=>{
  await page.choose(B);await go(page,"photo");await page.until(DONE);const url=await page.js(URLS);
  await page.js(set("strength",30));await go(page,"learned");await wait(700);
  assert.deepEqual([await page.js("busy()"),await page.js(URLS)],[true,url],"still working");
  await page.until("!busy()");
  assert.deepEqual(await page.js("[[...state.outputs.keys()].join(),"+NOTE+"]"),["learned",""]);
  assert.notEqual(await page.js(URLS),url);
 },{phone:false});
 check("and after Stop or an error",async({page})=>{
  await page.choose(B);await go(page,"photo");await page.until(DONE);const url=await page.js(URLS);
  await go(page,"learned");await wait(500);await page.js("$('cancel').click()");await page.until("!busy()");
  assert.equal(await page.js(URLS),url,"Stop");assert.match(await page.js(NOTE),/Thiết lập đã đổi/);
  await page.js("window.fetch=()=>Promise.reject(new TypeError('Failed to fetch'))");await go(page,"learned");await page.until("!busy()");
  assert.equal(await page.js(URLS),url,"no connection");
 },{phone:false});
 check("but not when size, part of the photo, or the photo itself changes",async({page})=>{
  for(const [name,change] of [["size","setScale(2)"],["marked part","areaMode(true)"],["frame","cropMode(true)"],["reset","$('reset').click()"]]){
   await page.choose(B);await page.js("$('reset').click()");await go(page,"photo");await page.until(DONE);
   await page.js(change);assert.equal(await page.js("state.outputs.size"),0,name);
   assert.equal(await page.js("!!$('download').offsetWidth"),false,name);
  }
  await page.js("$('reset').click()");await go(page,"photo");await page.until(DONE);await page.choose(A);assert.equal(await page.js("state.outputs.size"),0,"photo");
 },{phone:false});
 check("in a list, whose photos wait again and count again when it is changed back",async({page})=>{
  const states="batch.items.map(i=>i.row.dataset.state).join()";
  await page.choose(A,B);await page.js(runList("photo"));await page.until(listDone(2));
  await page.js("batch.items[0].open.click()");await page.until("!busy()&&state.outputs.size===1");const before=await page.js("$('strength').value");
  await page.js(set("strength",20));
  assert.deepEqual(await page.js("["+states+",state.outputs.size,"+NOTE+"]"),["wait,wait",1,"Thiết lập đã đổi. Kết quả đang xem là của lần chạy trước."]);
  await page.js(set("strength",before));assert.deepEqual(await page.js("["+states+","+NOTE+"]"),["done,done",""]);
 },{phone:false});
 const next=phone=>check("and the filled button is the next step "+(phone?"on a phone":"on the computer"),async({page})=>{
  const save=phone?"share":"download";
  const filled=id=>page.js(`(([r,g,b])=>r+g+b<380)(getComputedStyle($('${id}')).backgroundColor.match(/[0-9.]+/g).map(Number))`);
  await page.choose(B);await go(page,"photo");await page.until(DONE);await wait(300);
  assert.deepEqual([await filled("run"),await filled(save)],[false,true],"just finished");
  await page.js(set("strength",20));await wait(300);
  assert.deepEqual([await filled("run"),await filled(save)],[true,false],"changed");
 },{phone});
 next(true);next(false);
 check("in the video tab too, also after another part is chosen",async({page})=>{
  const NOTE="$('vStaleNote').offsetWidth?$('vStaleNote').textContent:''",shown="[showing(),!!$('vDownload').offsetWidth]";
  await page.js("showTab('video')");await page.until("!!v.clip&&!vBusy()");
  await page.js("v.chosen=['vsr_bicubic'];$('vLength').value=1;vUpdate();$('vRun').click()");await page.until("!!v.outputs&&!v.job",40);
  assert.equal(await page.js(NOTE),"");
  await page.js("v.scale=4;vUpdate()");assert.match(await page.js(NOTE),/Thiết lập đã đổi/);assert.deepEqual(await page.js(shown),[true,true]);
  await page.js("v.scale=2;vUpdate()");assert.equal(await page.js(NOTE),"");
  await page.js("$('vLength').value=2;$('vLength').dispatchEvent(new Event('input'))");await page.until("!showing()");
  assert.ok(await page.js("!!document.querySelector('#vChips button').offsetWidth"),"the way back to it");
  await page.js("document.querySelector('#vChips button').click()");await page.until("showing()");
  assert.match(await page.js(NOTE),/Thiết lập đã đổi/);
 },{phone:false});
});
