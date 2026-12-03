// This file is inlined when the portable report is built.
const geometryOrder = db.kinds;
const notes = {
  peak: 'Largest sampled absolute error against Maple, divided by this slice’s FP64 field peak.',
  ordinary: 'Color and top number show the largest sampled absolute error against Maple as a percentage of the same field’s FP64 peak at z/h = 0.25. The second number uses |Maple| at that same probe.',
  local: 'Largest sampled relative error against a nonzero Maple value. A grazing tail can have a small absolute error here.',
  absolute: 'Largest absolute error at a Maple probe, in the units of the selected field at h = 1.',
  gap: 'Largest FP32–FP64 difference across the entire grid, divided by this slice’s FP64 field peak.',
  sign: 'Share of all grid points with the wrong FP32 sign. Each edge test uses the sign of its own integrand or oriented moment. Face traces are nonnegative. Signed tetrahedral components have no such test.',
  rate: 'Warmed throughput at the full grid batch size, including misses. Each geometry entry computes its components together.',
  ratio: 'FP32 throughput divided by FP64 throughput for the same full grid batch. Each geometry entry computes its components together.'
};
const mapleMetrics = ['absolute','local','peak','ordinary'];
const costMetrics = ['rate','ratio'];
const planeKey = slice => slice.z+'/'+slice.n;

const tetOnly = db.slices.every(s=>solids.includes(s.g));
let selectedCell = tetOnly?'Tetrahedron/22/Wendland6':'Edge/5/Wendland6';
const filterIds = ['matrixGeometry','matrixDevice','matrixMetric','matrixPrecision','matrixPlane','inspectMap','benchBatch'];

function drawThumbnail(){
  if($('overview').hidden || !rasters.length)return;
  const source=$('p'+$('inspectMap').value);
  $('thumb').getContext('2d').drawImage(source,0,0);
}

function saveView(push){
  const view=['overview','fields','limits'].find(id=>!$(id).hidden);
  const state={view,cell:selectedCell, filters:Object.fromEntries(filterIds.map(id=>[id,$(id).value]))};
  if(current) state.field={g:current.g,k:current.k,d:current.d,z:current.z,n:current.n,mode,sample,metric:$('metric').value};
  if(JSON.stringify(history.state)!==JSON.stringify(state))
    history[push?'pushState':'replaceState'](state,'');
}

function navigate(view){
  if(!$(view).hidden)return;
  if(view==='overview')drawOverview();
  tab(view);
  saveView(true);
}

function restoreView(state){
  if(!state?.filters)return;
  selectedCell=state.cell;
  for(const id of filterIds)if(id!=='matrixPlane' && state.filters[id]!=null)$(id).value=state.filters[id];
  listOverviewPlanes(state.filters.matrixPlane);
  const f=state.field;
  if(state.view==='fields' && f){
    const s=db.slices.find(s=>s.g===f.g && s.k===f.k && s.d===f.d && s.z===f.z && s.n===f.n);
    if(s){$('geom').value=s.g;$('metric').value=f.metric;choose(s,f.mode,f.sample);}
  }
  tab(state.view);
}

window.addEventListener('popstate',event=>restoreView(event.state));
$('fields').addEventListener('change',()=>saveView(true));
$('fields').addEventListener('click',event=>{if(event.target.matches('.plot'))saveView(false)});

function initOverview(){
  opts('matrixGeometry',geometryOrder.filter(g=>db.slices.some(s=>s.g===g)).map(g=>[g,g]),tetOnly?'Tetrahedron':'Edge');
  if(tetOnly)$('matrixMetric').value='ordinary';
  $('matrixGeometry').onchange=()=>{listOverviewPlanes();saveView(true)};
  opts('benchBatch',[4096,65536,262144,1048576].map(n=>[n,n.toLocaleString()]),1048576);
  $('benchBatch').onchange=()=>{drawTimings($('matrixDevice').value);saveView(true)};
  const devices = [...new Set(db.slices.map(s=>s.d))].sort().reverse();
  opts('matrixDevice', devices.map(d=>[d,d==='cpu'?'CPU':d.replace('cuda-','CUDA ')]), 'cuda-0');
  $('matrixDevice').onchange = ()=>{listOverviewPlanes();saveView(true)};
  $('inspectMap').onchange=()=>{drawThumbnail();saveView(true)};
  for(const id of ['matrixMetric','matrixPrecision','matrixPlane']) $(id).onchange = ()=>{drawOverview();saveView(true)};
  $('showFirstMoment').onclick=()=>{
    selectedCell='Edge/5/Wendland6';
    $('matrixMetric').value='ordinary';
    $('matrixPrecision').value='FP32';
    selectHeight(0);
    drawOverview();saveView(true);
  };
  $('showGrazing').onclick=()=>{
    selectedCell='Edge/0/Wendland6';
    $('matrixMetric').value='ordinary';
    selectHeight(0.875);
    drawOverview();saveView(true);
  };
  listOverviewPlanes(tetOnly?'all':undefined);
}

function selectHeight(height){
  const choice=Array.from($('matrixPlane').options).find(option=>option.value.startsWith(height+'/'));
  $('matrixPlane').value=choice?.value??'all';
}

function listOverviewPlanes(preferred){
  const slices = db.slices.filter(s=>s.d===$('matrixDevice').value && s.g===$('matrixGeometry').value).sort((a,b)=>a.z-b.z||b.n-a.n);
  const planes = new Map(slices.map(s=>[planeKey(s),'z/h = '+s.z+' · '+s.n+'²']));
  const old = preferred??$('matrixPlane').value;
  opts('matrixPlane',[...planes,['all','All measured planes']],planes.has(old)||old==='all'?old:'all');
  drawOverview();
}

function observation(s, component, metric, precision){
  const f = s.terms[component], p = precision==='FP32'?0:1;
  if(costMetrics.includes(metric)){
    const batch = s.n*s.n, fp32=s.rates[0][batch], fp64=s.rates[1][batch];
    return {value:metric==='rate'?s.rates[p][batch]:fp32/fp64, probe:0};
  }
  if(metric==='gap')return {value:f.peak?100*f.gap/f.peak:null, probe:0};
  if(metric==='sign'){
    const count=s.g==='Edge'?f.wrong_edge_sign:s.g==='Face'?f.negatives:null;
    return {value:count==null?null:100*count/(s.n*s.n), probe:0};
  }
  const ordinary = metric==='ordinary' && db.slices.filter(v=>v.d===s.d && v.g===s.g && v.k===s.k && v.z===.25)
       .sort((a,b)=>b.n-a.n)[0];
  let value=null, probe=0;
  f.samples.forEach((row,i)=>{
    if(row[4]==null)return;
    const abs=mapleError(row,p);
    const denominator=metric==='local'?Math.abs(row[4]):metric==='ordinary'?ordinary?.terms[component].peak:f.peak;
    if(metric!=='absolute' && !denominator)return;
    const error=metric==='absolute'?abs:100*abs/denominator;
    if(value==null || error>value){value=error;probe=i;}
  });
  return {value,probe};
}

function drawOverview(){
  const device=$('matrixDevice').value, metric=$('matrixMetric').value;
  const precision=$('matrixPrecision').value, plane=$('matrixPlane').value;
  const cost=costMetrics.includes(metric), palette=db.pal[cost?'viridis':'magma'];
  $('matrixPrecision').disabled=!mapleMetrics.includes(metric) && metric!=='rate';
  $('matrixNote').textContent=notes[metric]+(plane==='all'?(cost?' Each cell opens the slowest measured plane for this metric.':' Each cell opens the plane with the largest value.'):'');
  const matrix=$('matrix');
  matrix.replaceChildren();
  const head=matrix.createTHead().insertRow();
  function heading(row,label,scope){
    const h=document.createElement('th');h.scope=scope;h.textContent=label;row.append(h);return h;
  }
  heading(head,cost?'Compiled entry':'Field','col');
  for(const kernel of db.kernels)heading(head,kernel.replace('Spline',' spline'),'col');
  const colored=[];
  let firstChoice, preferredChoice;
  const g=$('matrixGeometry').value;
  $('matrixCaption').textContent=g+' fields × kernel';
  $('edgeAccuracy').hidden=g!=='Edge';
  const body=matrix.createTBody();
  const labels=cost?[g]:terms[g].map(t=>t[0].split(' · ')[0]);
  if(!cost)heading(body.insertRow(),g,'rowgroup').colSpan=1+db.kernels.length;
  if(!cost)body.rows[0].className='group';
  labels.forEach((label,component)=>{
    const row=body.insertRow();heading(row,label,'row');
    for(const kernel of db.kernels){
      const cell=row.insertCell();
      let best, zeroReference;
      for(const s of db.slices){
        if(s.d!==device || s.g!==g || s.k!==kernel || (plane!=='all' && planeKey(s)!==plane))continue;
        const {value,probe}=observation(s,component,metric,precision);
        if(!Number.isFinite(value)){
          if((metric==='peak'||metric==='gap') && s.terms[component].peak===0 ||
             metric==='local' && s.terms[component].samples.some(row=>row[4]===0))
            zeroReference??={value:null,probe,s};
          continue;
        }
        if(!best || (cost?value<best.value:value>best.value))best={value,probe,s};
      }
      best??=zeroReference;
      if(!best){cell.textContent='—';continue;}
      const {value,probe,s}=best, button=document.createElement('button');
      const info=g+' · '+label+' · '+kernel+' · z/h = '+s.z+' · '+s.n+'²';
      const displayed=value==null?'÷0':fmt(value,3);
      const flagged=['peak','ordinary','gap'].includes(metric) && value>0.1;
      button.textContent=displayed+(flagged?' ⚑':'');button.title=info;button.setAttribute('aria-label',info+' · '+displayed);
      const p=s.terms[component].samples[probe];
      const absolute=mapleError(p,precision==='FP32'?0:1);
      const local=absolute!=null && p[4]!==0?100*absolute/Math.abs(p[4]):null;
      if(metric==='ordinary'){
        const secondary=document.createElement('small');
        secondary.textContent=local==null?'local —':fmt(local,3)+'% local';
        button.append(secondary);
        button.setAttribute('aria-label',info+' · '+displayed+'% of ordinary-height peak · '+secondary.textContent);
      }
      const key=[g,component,kernel].join('/');
      function inspect(){
        selectedCell=key;
        matrix.querySelector('[aria-pressed="true"]')?.setAttribute('aria-pressed','false');
        button.setAttribute('aria-pressed','true');
        $('geom').value=g;
        $('metric').value=({ordinary:'reference',absolute:'abs',local:'local'})[metric]||'slice';
        choose(s,component,probe);
        $('inspect').hidden=false;
        $('inspectTitle').textContent=g+' · '+terms[g][component][0];
        $('inspectSlice').textContent=kernel+' · '+device+' · z/h = '+s.z+' · '+s.n+'²';
        $('inspectScale').textContent='Difference scale: '+$('metric').selectedOptions[0].textContent;
        const readings=[[$('matrixMetric').selectedOptions[0].textContent,value==null?'Undefined (zero denominator)':fmt(value,6)],
          ['Probe (x/h, y/h)',fmt(p[0],7)+', '+fmt(p[1],7)],['FP32',fmt(p[2],8)],['FP64',fmt(p[3],10)],['Maple',fmt(p[4],10)]];
        if(metric==='ordinary'){
          readings.splice(1,0,['Absolute error vs Maple',fmt(absolute,7)],['% of local |Maple|',fmt(local,6)]);
          if(g==='Edge' && component===1 && value!=null)
            readings.push(['% of ordinary |height × derivative trace|',fmt(Math.abs(s.z)/0.25*value,6)]);
        }
        $('inspectValues').replaceChildren(...readings.flatMap(([label,val])=>{
          const dt=document.createElement('dt'),dd=document.createElement('dd');
          dt.textContent=label;dd.textContent=val;return [dt,dd];
        }));
        $('thumb').getContext('2d').clearRect(0,0,470,405);
      }
      firstChoice??=inspect;
      if(key===selectedCell)preferredChoice=inspect;
      button.onclick=()=>{inspect();saveView(true)};
      cell.append(button);
      if(value!=null)colored.push({cell,value});
    }
  });
  const positive=colored.map(c=>c.value).filter(v=>v>0);
  const low=Math.min(...positive), high=Math.max(...positive);
  for(const {cell,value} of colored){
    if(value===0)continue;
    const t=high===low?.5:(Math.log(value)-Math.log(low))/(Math.log(high)-Math.log(low));
    const rgb=palette[Math.round(254*t)];
    cell.style.background='rgb('+rgb+')';
    cell.style.color=rgb[0]*.2126+rgb[1]*.7152+rgb[2]*.0722>140?'#12232a':'#fff';
  }
  $('scaleLo').textContent=positive.length?fmt(low,3):'';
  $('scaleHi').textContent=positive.length?fmt(high,3):'';
  $('scaleBar').hidden=!positive.length;
  $('scaleBar').style.background='linear-gradient(90deg,'+[0,64,128,192,254].map(i=>'rgb('+palette[i]+')').join(',')+')';
  $('scaleNote').textContent=(positive.length?'Log scale for visible cells · ':'')+'0 measured zero · ÷0 zero denominator · — unavailable · ⚑ above 0.1% of peak';
  drawHardware(device);
  drawTimings(device);
  const showChoice=preferredChoice??firstChoice;
  if(showChoice)showChoice();else $('inspect').hidden=true;
}

function drawHardware(device){
  $('hardwareBox').hidden=device==='cpu';
  if(device==='cpu')return;
  const table=$('hardware');
  table.replaceChildren();
  const head=table.createTHead().insertRow();
  for(const label of ['Entry','Precision','Registers/thread','Local B/thread','Shared B/block¹','Spill load/store B²','Global scratch B','Theoretical occupancy']){
    const th=document.createElement('th');th.scope='col';th.textContent=label;head.append(th);
  }
  const body=table.createTBody();
  const g=$('matrixGeometry').value;
  db.resources[g].forEach((r,i)=>{
    const row=body.insertRow(), spill=r.offline_ptxas;
    const values=[g,i===0?'FP32':'FP64',r.registers_per_thread,r.local_bytes_per_thread,r.static_shared_bytes,
      spill?spill.spill_load_bytes+' / '+spill.spill_store_bytes:null,r.global_scratch_bytes,
      r.theoretical_occupancy_percent==null?null:fmt(r.theoretical_occupancy_percent)+'%'];
    for(const value of values)row.insertCell().textContent=value??'—';
  });
}

function drawTimings(device){
  const kind=$('matrixGeometry').value;
  const edge=kind==='Edge';
  const batches=(edge?db.edgeTimings:db.matrixTimings).filter(d=>d.device.replace(':','-')===device);
  const box=$('edgeBench');
  box.hidden=kind==='Face' || !batches.length;
  if(box.hidden)return;
  box.querySelector('h2').textContent=kind+' batch scaling';
  const counts=[...new Set(batches.flatMap(d=>d.rows.filter(r=>edge || r.geometry===kind.toLowerCase()).map(r=>r.count)))].sort((a,b)=>a-b);
  const selection=Number($('benchBatch').value);
  opts('benchBatch',counts.map(n=>[n,n.toLocaleString()]),counts.includes(selection)?selection:counts.at(-1));
  const count=Number($('benchBatch').value), cuda=device.startsWith('cuda');
  const table=$('benchTable');table.replaceChildren();
  const h=table.createTHead().insertRow();
  const columns=edge?['Kernel','Whole grid FP32 M/s','Intersecting FP32 M/s','Whole grid FP64 M/s','Intersecting FP64 M/s']
       :['Kernel',...['FP32','FP64'].flatMap(p=>cuda?[p+' M query–element/s',p+' event (ms)']:[p+' wall (ms)'])];
  if(edge && cuda)columns.push('Intersecting FP32 event (ms)','Intersecting FP64 event (ms)');
  for(const name of columns){const th=document.createElement('th');th.scope='col';th.textContent=name;h.append(th);}
  const body=table.createTBody();
  for(const kernel of db.kernels){
    const row=body.insertRow();row.insertCell().textContent=kernel;
    const events=[];
    for(const precision of ['float32','float64']){
      const run=batches.find(d=>d.precision===precision);
      if(!edge){
        const r=run?.rows.find(r=>r.geometry===kind.toLowerCase() && r.kernel===kernel && r.count===count);
        row.insertCell().textContent=fmt(cuda?r?.million_query_element_s:r?.wall_ms,5);
        if(cuda)row.insertCell().textContent=fmt(r?.event_ms,5);
        continue;
      }
      for(const workload of ['full grid','intersecting']){
        const r=run?.rows.find(r=>r.kernel===kernel && r.count===count && r.workload===workload);
        row.insertCell().textContent=fmt(r?count/(1000*r.wall_ms):null,5);
        if(workload==='intersecting')events.push(r?.event_ms);
      }
    }
    if(edge && cuda)for(const ms of events)row.insertCell().textContent=fmt(ms,5);
  }
  const run=batches[0];
  const scope=run.rows.find(r=>r.geometry===kind.toLowerCase());
  $('benchScope').textContent='z/h = '+run.height+' · '+(edge
    ?fmt(100*run.intersecting_points/run.grid_points,4)+'% of the original grid intersects the support with nonzero signed offset.'
    :scope.elements_per_query+' element'+(scope.elements_per_query===1?'':'s')+' and '
       +scope.face_visits+' face visit'+(scope.face_visits===1?'':'s')
       +' per query. Each launch writes the joint matrix. Mixed grid includes misses.');
}
