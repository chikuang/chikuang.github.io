(() => {
 const slides=[...document.querySelectorAll('section')];
 const marks=document.querySelector('.course-marks');
 slides.forEach(s=>s.addEventListener('scroll',()=>{
   if(!s.hidden) marks.classList.toggle('scrolled',s.scrollTop>8);
 },{passive:true}));
 const viewer=document.createElement("dialog");
 viewer.setAttribute("aria-label","Enlarged figure");
 viewer.innerHTML='<button aria-label="Close enlarged figure">×</button><img alt="">';
 document.body.append(viewer);
 viewer.addEventListener('click',()=>viewer.close());
 document.querySelectorAll('.figure').forEach(img=>{
   img.tabIndex=0;
   img.setAttribute('role','button');
   img.setAttribute('aria-label','Enlarge figure: '+img.alt);
   img.title='Click to enlarge';
   img.onclick=()=>{const focus=viewer.querySelector('img');focus.src=img.src;focus.alt=img.alt;
    viewer.querySelector('.plot-key')?.remove();
    const key=img.closest('.plot-pair')?.querySelector('.plot-key');
    if(key)viewer.append(key.cloneNode(true));
    viewer.showModal();};
   img.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();e.stopPropagation();img.click();}};
 });
 const get=id=>document.getElementById(id);
 const chapter=get('notes').getAttribute('href');
 const help=document.createElement("dialog");
 help.className="reference";
 help.setAttribute("aria-labelledby","reference-heading");
 document.body.append(help);
 function reference(key){
   const id=slides[page-1].dataset[key];
   if(!id)return;
   const src=get(id);
   help.innerHTML='<button aria-label="Close reference" class="dismiss">×</button><h2 id="reference-heading"></h2>';
   help.querySelector('h2').textContent=src.querySelector('h2').textContent;
   const copy=src.querySelector('.body').cloneNode(true);
   const img=copy.querySelector('img');
   if(img){
     img.removeAttribute("tabindex");
     img.removeAttribute("role");
     img.removeAttribute("aria-label");
     img.removeAttribute("title");
   }
   help.append(copy);
   help.querySelector('button').onclick=()=>help.close();
   help.showModal();
   help.scrollTop=0;
 }
 help.addEventListener('click',e=>{if(e.target===help)help.close();});
 get('symbols').onclick=()=>reference('key');
 get('chart').onclick=()=>reference('chart');
 const count=slides.length;
 let page=0;
 function show(){
   const p=Number(location.hash.slice(1));
   page=Number.isInteger(p)&&p>=1&&p<=count?p:1;
   const current=slides[page-1];
   slides.forEach(s=>{s.hidden=s!==current;});
   current.scrollTop=0;
   marks.classList.remove('scrolled');
   if(help.open)help.close();
   get('symbols').hidden=!current.dataset.key;
   get('chart').hidden=!current.dataset.chart;
   get('prev').disabled=page===1;
   get('next').disabled=page===count;
   get('counter').textContent=page+' / '+count;
   get('notes').href=current.dataset.notes||chapter;
   document.querySelector('progress').value=page;
   document.querySelector('.sr').textContent='Slide '+page+' of '+count+'. '+current.querySelector('h1,h2').textContent;
 }
 function move(p){
   if(p===page||p<1||p>count)return;
   history.replaceState(null,'','#'+p);
   show();
 }
 function full(){
   if(document.fullscreenElement)document.exitFullscreen();
   else document.documentElement.requestFullscreen().catch(()=>get('full').hidden=true);
 }
 get('full').hidden=!document.fullscreenEnabled;
 get('prev').onclick=()=>move(page-1);
 get('next').onclick=()=>move(page+1);
 get('full').onclick=full;
 window.addEventListener('hashchange',show);
 window.addEventListener('keydown',e=>{
   if(viewer.open||help.open||e.altKey||e.metaKey||e.ctrlKey||e.target.matches('input,select,textarea'))return;
   if(e.key===' '&&e.target.closest('summary,button,a'))return;
   switch(e.key.toLowerCase()){
    case 'arrowright':case 'pagedown':case ' ':move(page+1);break;
    case 'arrowleft':case 'pageup':move(page-1);break;
    case 'home':move(1);break;
    case 'end':move(count);break;
    case 'o':move(Number(get('outline').hash.slice(1)));break;
    case 'n':reference('key');break;
    case 'g':reference('chart');break;
    case 'f':if(!get('full').hidden)full();break;
    default:return;
   }
   e.preventDefault();
 });
 let touch;
 document.addEventListener('touchstart',e=>{
   touch=e.touches.length===1&&!e.target.closest('input,summary,pre,.equation,button,a')?e.touches[0]:null;
 },{passive:true});
 document.addEventListener('touchend',e=>{
   if(!touch)return;
   const dx=e.changedTouches[0].clientX-touch.clientX,dy=e.changedTouches[0].clientY-touch.clientY;
   if(Math.abs(dx)>60&&Math.abs(dx)>2*Math.abs(dy))move(page-Math.sign(dx));
   touch=null;
 },{passive:true});
 show();
})();
