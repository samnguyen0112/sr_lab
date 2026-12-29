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
