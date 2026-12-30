(() => {
const blue='#0039a6',red='#bd4936',teal='#157666';
const seq=(n,f)=>Array.from({length:n},(_,i)=>f(i));
function noise(){
 let seed=8310;
 const u=()=>((seed=seed*16807%2147483647)/2147483647);
 return ()=>Math.sqrt(-2*Math.log(u()))*Math.cos(2*Math.PI*u());
}
const z=noise();
// Integer shape 68 gives a sum of 68 independent exponential variables.
const gamma=seq(1000,()=>seq(136,()=>z()**2).reduce((a,b)=>a+b)/90);
let total=0;
const means=gamma.map((g,i)=>(total+=g)/(i+1));
const rnd=seq(600,z);
const demos={
 beta:['Prior shape a = b',1,35,1,1],
 survey:['Share in the top group',.05,.85,.05,.25],
 monte:['Number of draws',10,1000,10,100],
 gibbs:['Correlation',0,.99,.01,.65],
 acf:['Lag-one correlation',0,.98,.01,.6],
 normal:['Correlation',-.95,.95,.05,.5],
 ridge:['Ridge penalty',0,50,1,10],
 kernel:['Length scale',.2,3,.1,1]
};
function update(box,id,a){
 let svg='',xs,ys,status;
 const line=(x1,y1,x2,y2,c,w=1.4)=>'<line x1="'+x1+'" y1="'+y1+'" x2="'+x2+'" y2="'+y2+'" stroke="'+c+'" stroke-width="'+w+'"/>';
 const text=(x,y,s,c='#334966',align='middle')=>'<text x="'+x+'" y="'+y+'" text-anchor="'+align+'" fill="'+c+'" font-size="17">'+s+'</text>';
 function frame(xmin,xmax,ymin,ymax,label,measure){
   xs=x=>61+495*(x-xmin)/(xmax-xmin);
   ys=y=>221-180*(y-ymin)/(ymax-ymin);
   svg+=text(60,22,measure,blue,'start')+text(310,279,label);
   for(const v of [0,.5,1]){
    const x=xmin+v*(xmax-xmin),y=ymin+v*(ymax-ymin);
    svg+=line(61,ys(y),556,ys(y),'#cfdeee')+text(50,ys(y)+6,+y.toFixed(2),undefined,'end')+text(xs(x),246,+x.toFixed(2));
   }
   svg+=line(61,41,61,221,'#7293bd');
 }
 function path(pts,c=blue,w=3){
   svg+='<polyline clip-path="url(#clip-'+id+')" fill="none" stroke="'+c+'" stroke-width="'+w+'" stroke-linejoin="round" points="'+pts.map(([x,y])=>xs(x)+','+ys(y)).join(' ')+'"/>';
 }
 function curve(min,max,f,c){path(seq(301,i=>{const x=min+(max-min)*i/300;return [x,f(x)]}),c)}
 function dot(x,y){svg+='<circle cx="'+xs(x)+'" cy="'+ys(y)+'" fill="'+red+'" r="6"/>'}
 const f=x=>x.toFixed(3);
 if(id==='beta'){
  frame(0,1,0,8,'Success probability','Density');
  function beta(b,c){
   let k=b;for(let i=1;i<c;i++)k*=(b+i)/i;
   return x=>k*x**(b-1)*(1-x)**(c-1);
  }
  curve(0,1,beta(a,a),teal);curve(0,1,beta(a+2,a+8),blue);
  status='Prior mean (green) = 0.500<br>Posterior mean (blue) = '+f((a+2)/(2*a+10))+'<br>Posterior = Beta('+(a+2)+', '+(a+8)+')';
 }else if(id==='survey'){
  const joints=[.11,.19,.31].map(r=>r*(1-a)/3).concat(.53*a);
  const prob=joints.reduce((x,y)=>x+y);
  frame(0,4,0,1,'Income group, lowest to highest','Probability given a degree');
  svg=svg.replace(/<text [^>]*y="246"[^>]*>[^<]*<\/text>/g,'');
  for(let i=0;i<4;i++)svg+=text(xs(i+.5),246,'H'+(i+1));
  joints.forEach((v,i)=>{const y=v/prob;svg+='<rect x="'+xs(i+.2)+'" y="'+ys(y)+'" width="74" height="'+(221-ys(y))+'" rx="4" fill="'+(i===3?blue:'#80afdc')+'"/>'+text(xs(i+.5),ys(y)-5,f(y))});
  status='P(degree) = '+f(prob)+'<br>P(top group ∣ degree) = '+f(joints[3]/prob);
 }else if(id==='monte'){
  const range=Math.max(.04,...means.slice(0,a).map(m=>Math.abs(m-68/45)))*1.1;
  frame(0,a,68/45-range,68/45+range,'Independent draws','Running mean');
  path([[0,68/45],[a,68/45]],red,2);path(means.slice(0,a).map((m,i)=>[i+1,m]),blue,2);
  status='Estimate = '+means[a-1].toFixed(4)+'<br>Exact mean = 1.5111<br>True MCSE = '+(Math.sqrt(68/a)/45).toFixed(4);
 }else if(id==='acf'){
  let x=rnd[0];
  frame(0,200,-4,4,'Iteration','Simulated AR(1) trace');
  path(seq(200,i=>[i+1,x=a*x+Math.sqrt(1-a*a)*rnd[i+1]]),blue,2);
  status='Lag 2 correlation = '+f(a*a)+'<br>Long-run ESS fraction = '+f((1-a)/(1+a));
 }else if(id==='gibbs'){
  let x=0,y=0,s=Math.sqrt(1-a*a),pts=[[x,y]];
  frame(-4,4,-4,4,'First coordinate','Second coordinate');
  path(seq(151,i=>{const t=i*Math.PI/75;return [2*Math.cos(t),2*(a*Math.cos(t)+s*Math.sin(t))]}),teal,2);
  for(let i=0;i<80;i++){x=a*y+s*rnd[2*i];pts.push([x,y]);y=a*x+s*rnd[2*i+1];pts.push([x,y]);}
  path(pts,blue,1.6);dot(x,y);
  status='80 sweeps (blue)<br>Conditional SD = '+f(s)+'<br>Two-SD contour (green)';
 }else if(id==='normal'){
  const m=1.5*a,s=Math.sqrt(1-a*a);
  const pdf=(x,m,s)=>Math.exp(-.5*((x-m)/s)**2)/(s*Math.sqrt(2*Math.PI));
  frame(-4,4,0,1.4,'Second coordinate','Density');
  curve(-4,4,x=>pdf(x,0,1),teal);curve(-4,4,x=>pdf(x,m,s),blue);
  status='Marginal SD (green) = 1<br>Conditional mean = '+f(m)+'<br>Conditional SD (blue) = '+f(s);
 }else if(id==='ridge'){
  frame(0,50,0,2,'Penalty','Fitted coefficient');
  curve(0,50,x=>20/(10+x),blue);dot(a,20/(10+a));
  status='Coefficient = '+f(20/(10+a))+'<br>Fraction retained = '+f(10/(10+a));
 }else if(id==='kernel'){
  const k=d=>Math.exp(-.5*(d/a)**2);
  frame(0,4,0,1,'Input distance','Covariance');
  curve(0,4,k,blue);dot(1,k(1));dot(2,k(2));
  status='At distance 1 = '+f(k(1))+'<br>At distance 2 = '+f(k(2));
 }
 box.querySelector('svg').innerHTML='<defs><clipPath id="clip-'+id+'"><rect x="60" y="38" width="500" height="186"/></clipPath></defs>'+svg;
 box.querySelector('b').textContent=a;
 box.querySelector('output').innerHTML=status;
}
document.querySelectorAll('.demo').forEach(box=>{
 const id=box.dataset.demo,[name,min,max,step,initial]=demos[id];
 box.innerHTML='<svg viewBox="0 0 590 292" role="img" aria-label="'+box.closest('section').querySelector('h2').textContent+'"></svg><div><label>'+name+' &nbsp; <b></b><input type="range" min="'+min+'" max="'+max+'" step="'+step+'" value="'+initial+'"></label><output aria-live="polite"></output></div>';
 const input=box.querySelector('input');
 input.oninput=()=>update(box,id,+input.value);
 input.oninput();
});
})();
