// The browser only selects an SVG rendered by ggplot2 in demos.R.
// Per-demo bundles work from a local file or from GitHub Pages.
document.querySelectorAll('.demo').forEach(box=>{
  const {settings,frames}=window.stat8310Plots[box.dataset.demo];
  const [name,min,max,step,initial]=settings;
  box.innerHTML='<img class="demo-plot" alt=""><div><label>'+name+
    ' &nbsp; <b></b><input type="range" min="'+min+'" max="'+max+
    '" step="'+step+'" value="'+initial+'"></label><output aria-live="polite"></output></div>';
  const input=box.querySelector('input'),plot=box.querySelector('img');
  function update(){
    const frame=frames[Math.round((input.valueAsNumber-min)/step)];
    plot.src='data:image/svg+xml;charset=utf-8,'+encodeURIComponent(frame.svg);
    plot.alt=frame.alt;
    box.querySelector('b').textContent=input.value;
    box.querySelector('output').textContent=frame.output;
  }
  input.addEventListener('input',update);
  update();
});
