(() => {
  'use strict';

  const $ = id => document.getElementById(id);
  const cases = window.REVIEW_CASES;
  const index = new Map(cases.map(c => [c.review_id,c]));
  const recordsKey = 'lzc-navigation-review-records';
  const statusName = {pending:'待人工审核',approved:'通过',returned:'退回'};
  const parkingSource = {
    graph_first_feasible:'场景图选点，预测首个可行候选',
    graph_candidate_pool:'预测候选集，经官方标注二次筛选',
    official_geometry_assisted:'官方几何辅助生成',
  };
  const normalizedStatus = {
    pending:'pending', '待审':'pending','待人工审核':'pending',
    approved:'approved','通过':'approved', returned:'returned','需修改':'returned','退回':'returned',
  };
  let saved = getStored(recordsKey) || {};
  let active = null;
  let fallback = false;
  const cache = new Map();
  const categories = {
    car:['小汽车','#39678c'],truck:['卡车','#906146'],bus:['公交车','#803e61'],
    pedestrian:['行人','#ab5929'],bicycle:['自行车','#487e71'],motorcycle:['摩托车','#604683'],
    barrier:['隔离设施','#667f84'],'traffic cone':['交通锥','#aa8c26'],
  };
  const views = {
    CAM_FRONT:'前方',CAM_FRONT_RIGHT:'右前方',CAM_FRONT_LEFT:'左前方',
    CAM_BACK:'后方',CAM_BACK_RIGHT:'右后方',CAM_BACK_LEFT:'左后方',
  };
  $('summary').textContent = [cases.filter(c => c.group==='automated').length+' 条已通过轨迹检查',
                            cases.filter(c => c.group==='pending').length+' 条停车候选待审'].join(' · ');
  const labels = new Map(cases.map(c => [c.action,c.action_label]));
  for (const [value,label] of labels) $('action').add(new Option(label,value));

  function element(tag,text,parent,attributes={}) {
    const node = document.createElement(tag);
    node.textContent = text;
    for (const [k,v] of Object.entries(attributes)) node.setAttribute(k,v);
    parent?.append(node);
    return node;
  }
  function getStored(key) {
    try { return JSON.parse(localStorage.getItem(key) || 'null'); } catch {return null;}
  }
  function normalize(data={}) {
    return {status:normalizedStatus[data.status] || 'pending', note:String(data.note || '')};
  }
  function current(c) {
    return saved[c.review_id] || normalize(c.group==='automated' ? getStored(c.task_id) || {} : {});
  }
  function persist() {
    try { localStorage.setItem(recordsKey,JSON.stringify(saved)); }
    catch { fallback = true; }
  }
  function save() {
    if (!active) return;
    const entry = {status:$('reviewStatus').value,note:$('notes').value};
    saved[active.review_id] = entry;
    persist();
    $('saveMessage').textContent = fallback ? '浏览器未启用本地存储，请导出 CSV 保存。' : '已保存在当前浏览器，可导出 CSV 同步至别处。';
  }
  function list() {
    const search = $('query').value.trim().toLowerCase();
    const action = $('action').value;
    const status = $('stateFilter').value;
    const found = cases.filter(c => (!action || c.action===action) &&
      (!status || current(c).status===status) &&
      (!search || [c.instruction,c.scene,c.task_id,c.frame_idx].join(' ').toLowerCase().includes(search)));
    $('caseList').replaceChildren();
    for (const c of found) {
      const node = element('li','',$('caseList'));
      const button = element('button','',node,{type:'button','aria-current':String(c===active)});
      button.className = 'case';
      const status = current(c).status;
      if (status!=='pending' || c.group==='pending') {
        const span = element('span',statusName[status],button);
        span.className = 'tag '+status;
      }
      element('strong',c.action_label,button);
      element('small',c.scene+' · 第 '+c.frame_idx+' 帧',button);
      button.onclick = () => select(c);
    }
    $('shown').textContent = found.length+' 条案例';
    return found;
  }
  function select(c, changeUrl=true) {
    if (active && $('notes').value !== current(active).note) save();
    active = c;
    if (changeUrl) history.replaceState(null,'','#'+encodeURIComponent(c.review_id));
    $('caseHeading').textContent = c.instruction;
    $('meta').textContent = c.scene+' · 第 '+c.frame_idx+' 帧 · '+c.length_m.toFixed(2)+' m';
    if (c.duration_s!=null) $('meta').append(' · '+c.duration_s.toFixed(1)+' s');
    $('meta').append(' · ');
    const label = element('span', c.group!=='pending' ? '自动轨迹检查通过' : '待人工审核', $('meta'));
    label.className = 'tag '+c.group;
    if (c.group==='pending') {
      $('meta').append(' · '+parkingSource[c.input_source]);
      if (c.predicted_feasible_rank!=null) $('meta').append(' · 预测第 '+c.predicted_feasible_rank+' 候选');
      $('meta').append(' · 静态整车扫掠通过');
    }
    if (c.group==='pending') $('saveMessage').textContent = '请核对停靠位置、停车许可和动态交通。此处仅通过当帧静态扫掠检查。';
    else $('saveMessage').textContent = '审核保存在本浏览器，可导出 CSV 备份。';
    const entry = current(c);
    $('reviewStatus').value = entry.status;
    $('notes').value = entry.note;
    $('evidence').replaceChildren();
    element('a','逐条轨迹和审计证据', $('evidence'),{href:c.evidence_path,download:''});
    if (c.figure) element('a','场景出图 PNG', $('evidence'),{href:c.figure,target:'_blank',rel:'noopener'});
    if (c.figure_pdf) element('a','矢量图 PDF', $('evidence'),{href:c.figure_pdf,target:'_blank',rel:'noopener'});
    element('span',c.run,$('evidence'),{class:'muted'});
    clearGraph();
    if (cache.has(c.review_id)) renderCase(cache.get(c.review_id));
    else {
      const script = document.createElement('script');
      script.src = c.asset;
      script.onerror = () => { if (active===c) $('nodeCount').textContent='此案例的图形数据未能载入'; };
      document.head.append(script);
    }
    list();
  }
  function clearGraph() {
    for (const id of ['overview','local','cameras','legend']) $(id).replaceChildren();
    $('nodeCount').textContent = '加载中';
  }
  window.receiveCase = (id, asset) => {
    cache.set(id, asset);
    if (active?.review_id===id) renderCase(asset);
  };
  const path = (d,w,color,parent,opts={}) => svgTag('path',{d,'stroke-width':w,stroke:color,
                        fill:'none','stroke-linecap':'round','stroke-linejoin':'round',...opts},parent);
  function svgTag(tag,attributes,parent) {
    const node = document.createElementNS('http://www.w3.org/2000/svg',tag);
    for (const [key,val] of Object.entries(attributes)) node.setAttribute(key,val);
    parent.append(node);
    return node;
  }
  function renderCase(g) {
    $('nodeCount').textContent = '· '+g.nodes.length+' 个当帧观测节点';
    draw('overview',g,false);
    draw('local',g,true);
    $('legend').replaceChildren();
    const legends = [['#a9b8bf','有向车道线'],['#086eab','最终规划'],['#70549d','倒车规划'],
                     ['#4c7867','自车历史'],['#bb612c','当前关键参照']];
    for (const cat of new Set(g.nodes.map(n => n[1]))) legends.push([categories[cat]?.[1]||'#536773',categories[cat]?.[0]||cat]);
    for (const [color,label] of legends) {
      const s = element('span','',$('legend'));
      element('i','',s,{style:'background:'+color,'aria-hidden':'true'});s.append(label);
    }
    $('cameras').replaceChildren();
    for (const [key,img] of g.images) {
      const f = element('figure','',$('cameras'));
      const a = element('a','',f,{href:img,target:'_blank',rel:'noopener'});
      element('img','',a,{src:img,alt:'同帧'+views[key]+'相机',loading:'lazy'});
      element('figcaption',views[key],f);
    }
  }
  function draw(id,g,isLocal) {
    const svg = $(id); svg.replaceChildren();
    const width=570, height=450;
    svg.setAttribute('viewBox',[0,0,width,height].join(' '));
    const trackPoints = g.recorded_ego.map(p=>p.slice(1));
    const referencePoints = g.references.flatMap(r=>[r.center,...r.footprint]);
    const routePoints = g.path.flatMap(([,p])=>p);
    const points = [...routePoints,...trackPoints,...referencePoints,...(isLocal ? [] : g.nodes.map(n=>n.slice(2)))];
    const xs=points.map(p=>p[0]),ys=points.map(p=>p[1]), pad=isLocal ? 4 : 6;
    const lo=[Math.min(...xs)-pad,Math.min(...ys)-pad], hi=[Math.max(...xs)+pad,Math.max(...ys)+pad];
    const scale=Math.min((width-36)/(hi[0]-lo[0]),(height-62)/(hi[1]-lo[1]));
    const tx=width/2-scale*(lo[0]+hi[0])/2, ty=(height-38)/2+scale*(lo[1]+hi[1])/2;
    const pp = p => [tx+scale*p[0],ty-scale*p[1]];
    const fmt = p => pp(p).map(x=>x.toFixed(2)).join(',');
    const d = pts => pts.length ? 'M'+pts.map(fmt).join(' L') : '';
    const circle = (p,r,fill,group,stroke='#fff') => {
      const [cx,cy]=pp(p);
      return svgTag('circle',{cx,cy,r,fill,stroke,'stroke-width':1},group);
    };
    const title = (str,el) => { const node=svgTag('title',{},el);node.textContent=str; };
    const label = (p,txt,color,group,dx,dy) => {
      const [cx,cy]=pp(p);
      const node=svgTag('text',{x:cx+dx,y:cy+dy,fill:color,'font-size':12,'font-weight':650,
        stroke:'white','stroke-width':3,'paint-order':'stroke','stroke-linejoin':'round'},group);
      node.textContent=txt;
    };
    const a = svgTag('g',{},svg);
    const defs = svgTag('defs',{},svg);
    const idClip = id+'-plot';
    const clip = svgTag('clipPath',{id:idClip},defs);
    svgTag('rect',{x:6,y:6,width:width-12,height:height-49},clip);
    for (const [suffix,color] of [['lane','#a9b8bf'],['lane-active','#688c9e']]) {
      const marker = svgTag('marker',{id:id+'-'+suffix,viewBox:'0 0 8 8',refX:7,refY:4,markerWidth:6,markerHeight:6,
                                   orient:'auto-start-reverse'},defs);
      svgTag('path',{d:'M0 0 L8 4 L0 8 Z',fill:color},marker);
    }
    a.setAttribute('clip-path','url(#'+idClip+')');
    for (const [selected,pts] of g.lanes) {
      const color = selected ? '#688c9e' : '#a9b8bf';
      path(d(pts),selected ? 1.65:.9,color,a);
      let traveled=0, next=5;
      for (let i=1;i<pts.length;i++) {
        const A=pts[i-1],B=pts[i],dx=B[0]-A[0],dy=B[1]-A[1],seg=Math.hypot(dx,dy);
        while (next <= traveled+seg && seg>0) {
          const at=(next-traveled)/seg, end=[A[0]+at*dx,A[1]+at*dy], prev=[end[0]-dx/seg*.75,end[1]-dy/seg*.75];
          path(d([prev,end]),1,color,a,{'marker-end':'url(#'+id+(selected?'-lane-active':'-lane')+')'});
          next+=12;
        }
        traveled+=seg;
      }
    }
    const referenceNodes=new Set(g.references.map(r=>r.node_id));
    for (const [node,cat,x,y] of g.nodes) {
      const style = categories[cat] || [cat,'#536773'];
      const dot = circle([x,y],referenceNodes.has(node) ? 4.9 : 3,style[1],a);
      dot.dataset.observedNode = node;
      title(style[0]+' · '+node,dot);
    }
    if (g.recorded_ego.length) {
      path(d([...trackPoints,[0,0]]),2.3,'#4c7867',a,{'stroke-dasharray':'2 4','data-ego-history':''});
      for (const [t,x,y] of g.recorded_ego)
        title('自车历史 t='+t.toFixed(2)+' s',circle([x,y],2.5,'#4c7867',a));
    }
    for (const [gear,pts] of g.path) {
      path(d(pts),5.3,'white',a);
      path(d(pts),3.2,gear>0?'#086eab':'#70549d',a,{'data-plan':''});
    }
    for (const ref of g.references) {
      if (ref.footprint.length) {
        title(ref.role+' · 当前帧',path(d(ref.footprint)+' Z',1.8,'#a94e1d',a,{'data-current-reference':ref.node_id}));
      } else {
        const marker = circle(ref.center,5,'#a94e1d',a);
        marker.dataset.currentReference = ref.node_id;
        title(ref.role+' · 当前帧',marker);
      }
      if (isLocal) label(ref.center,ref.role,'#a94e1d',a,7,-5);
    }
    function footprint(p, angle,stroke, fill){
      const c=Math.cos(angle),s=Math.sin(angle), local=[[-.925,-.9],[-.925,3.7],[.925,3.7],[.925,-.9],[-.925,-.9]];
      const points=local.map(([x,y])=>[p[0]+c*x-s*y,p[1]+s*x+c*y]);
      path(d(points)+' Z',1.7,stroke,a,{fill});
    }
    const last=routePoints.at(-1);
    footprint([0,0],0,'#17364e','#fff');
    circle([0,0],4.7,'#17364e',a);
    label([0,0],'自车 t=0','#17364e',a,8,15);
    footprint(last,g.end_heading_relative_rad,'#ae561f','none');
    circle(last,4.6,'#ae561f',a);
    label(last,'规划终点','#97501f',a,8,-8);
    svgTag('line',{x1:8,y1:height-37,x2:width-8,y2:height-37,stroke:'#dbe5eb'},svg);
    const length = 5*scale, barX = width-length-25, barY = height-16;
    const scalePath='M'+barX+','+(barY-4)+' v8 m0,-4 h'+length+' m0,-4 v8';
    path(scalePath,1.4,'#17364e',svg);
    const text = svgTag('text',{x:barX-8,y:barY+4,'text-anchor':'end','font-size':11,fill:'#17364e'},svg);
    text.textContent='5 m';
  }
  function parseCsv(text) {
    const rows = [];
    let row=[], value='', quoted=false;
    for (let i=0;i<text.length;i++) {
      const char=text[i];
      if (char==='"') {
        if (quoted && text[i+1]==='"') { value+='"';i++; }
        else quoted=!quoted;
      } else if (!quoted && (char===',' || char==='\n' || char==='\r')) {
        row.push(value);value='';
        if (char!==',') {
          if (char==='\r' && text[i+1]==='\n') i++;
          rows.push(row);row=[];
        }
      } else value+=char;
    }
    if (quoted) throw new Error('CSV 引号尚未闭合');
    if (row.length||value) rows.push([...row,value]);
    return rows;
  }
  function saveCsv() {
    const header=['review_id','task_id','scene','frame','instruction','status','note','input_source','predicted_feasible_rank'];
    const currentRows=cases.map(c=>[c.review_id,c.task_id,c.scene,c.frame_idx,c.instruction,
                                  current(c).status,current(c).note,c.input_source??'',c.predicted_feasible_rank??'']);
    const known=new Set(cases.map(c=>c.review_id));
    const historicalRows=Object.entries(saved).filter(([key])=>!known.has(key)).map(([key,v])=>[key,'','','','',v.status,v.note,'','']);
    const csv=[header,...currentRows,...historicalRows].map(row=>row.map(v=>'"'+String(v).replaceAll('"','""')+'"').join(',')).join('\r\n');
    const url=URL.createObjectURL(new Blob(['\ufeff'+csv],{type:'text/csv;charset=utf-8'}));
    const a=element('a','',document.body,{href:url,download:'导航审核记录.csv'}); a.click(); a.remove();
    setTimeout(()=>URL.revokeObjectURL(url),1500);
  }
  async function importCsv(file) {
    const [header,...rows] = parseCsv((await file.text()).replace(/^\ufeff/,''));
    if (!header.includes('task_id') || (!header.includes('status')&&!header.includes('review'))) {
      throw new Error('文件缺少 task_id 或 status/review 字段');
    }
    let imported=0, skipped=0;
    const oldIDs = new Map(cases.filter(c=>c.group==='automated').map(c=>[c.task_id,c.review_id]));
    for (const row of rows) {
      const value = Object.fromEntries(header.map((name,i)=>[name,row[i]||'']));
      if (!(value.review_id||value.task_id) || (!(value.status||value.review) && !value.note)) continue;
      const data = normalize({status:value.status||value.review,note:value.note});
      if (data.status==='pending'&&!data.note) continue;
      const key = value.review_id || oldIDs.get(value.task_id) || value.task_id;
      const local = saved[key];
      if (local && (local.status!=='pending' || local.note)) {skipped++;continue;}
      saved[key]=data;
      imported++;
    }
    persist();
    if (active) {
      const entry=current(active);$('reviewStatus').value=entry.status;$('notes').value=entry.note;
    }
    $('saveMessage').textContent='已导入 '+imported+' 条，保留 '+skipped+' 条本地记录。';
    list();
  }
  function hashCase() {
    try {return index.get(decodeURIComponent(location.hash.slice(1)));} catch {return undefined;}
  }
  $('notes').oninput=save;
  $('reviewStatus').onchange=()=>{save();list();};
  $('export').onclick=saveCsv;
  $('import').onclick=()=>$('importFile').click();
  $('importFile').onchange=async event=>{
    const file=event.target.files[0];
    if (file) {
      try {await importCsv(file);} catch (err) {$('saveMessage').textContent='不能导入：'+err.message;}
    }
    event.target.value='';
  };
  for (const id of ['action','stateFilter','query']) $(id).oninput=()=>list();
  window.addEventListener('hashchange',()=>{const match=hashCase();if(match&&match!==active)select(match,false);});
  select(hashCase() || cases[0],false);
})();
