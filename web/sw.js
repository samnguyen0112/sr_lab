"use strict";
/* Runs on the phone, beside the page. Pages and photos still go straight to the computer. When it cannot
   be reached, this says so instead of leaving a blank screen. Photos picked in Android's share menu wait
   here until the page takes them (sharedFiles in index.html), also while the computer is off. */
const SHARED="sr-lab-shared";
addEventListener("install",()=>skipWaiting());
addEventListener("activate",e=>e.waitUntil(clients.claim()));

const page=(title,steps)=>`<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover"><title>SR Lab</title>
<style>body{margin:0;min-height:100dvh;display:grid;place-items:center;background:#f1f3f0;color:#192723;font:16px/1.5 system-ui,sans-serif}main{max-width:360px;padding:24px}h1{font-size:22px;line-height:1.3;margin:0 0 12px}ul{margin:0 0 20px;padding-left:20px}li{margin:6px 0}a{display:block;padding:14px;border-radius:12px;background:#046453;color:#fff;font-weight:600;text-align:center;text-decoration:none}p{color:#596863;font-size:14px}</style>
<main><h1>${title}</h1><ul>${steps.map(s=>"<li>"+s+"</li>").join("")}</ul><a href="/">Thử lại</a><p>Trang tự mở khi kết nối được.</p></main>
<script>setInterval(()=>{if(!document.hidden)fetch("/manifest.webmanifest").then(r=>{if(r.ok)location.replace("/")}).catch(()=>{})},4000)</script></html>`;
const reply=html=>new Response(html,{status:503,headers:{"Content-Type":"text/html; charset=utf-8","Cache-Control":"no-store"}});
const unreachable=()=>reply(page("Không tới được máy tính",["Máy tính đang bật và không ngủ. Gập máy thường làm máy ngủ.","Tailscale đang bật trên điện thoại này.","Điện thoại đang có mạng."]));
const notRunning=()=>reply(page("SR Lab chưa chạy trên máy tính",["Trên máy tính, mở <b>START-WINDOWS.bat</b> và để cửa sổ đó mở.","Nếu vừa mở, đợi vài giây."]));

async function keepShared(request){
 await caches.delete(SHARED);
 const files=(await request.formData()).getAll("photos").filter(f=>f.size),box=await caches.open(SHARED);
 for(const [i,f] of files.entries())
  await box.put("/share/"+i,new Response(f,{headers:{"Content-Type":f.type||"application/octet-stream","X-Name":encodeURIComponent(f.name)}}));
 return Response.redirect(files.length?"/":"/?share",303);
}

addEventListener("fetch",e=>{
 if(e.request.mode!=="navigate")return;
 if(e.request.method==="POST"&&new URL(e.request.url).pathname==="/share"){
  e.respondWith(keepShared(e.request).catch(async()=>{await caches.delete(SHARED);return Response.redirect("/?share",303)}));
  return;
 }
 // tailscale serve answers 502 when the computer is on but SR Lab is not running.
 e.respondWith(fetch(e.request).then(r=>[502,503,504].includes(r.status)?notRunning():r,unreachable));
});
