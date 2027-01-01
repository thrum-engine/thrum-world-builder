// Builds the settings panel from plain descriptions, the page's own and those the features return.

const make=(tag,props={},...kids)=>{const e=Object.assign(document.createElement(tag),props);e.append(...kids);return e}
// Studies were written side by side, so a handler under a likely other name is accepted too.
const act=(c,names)=>{for(const n of names)if(typeof c[n]==='function')return (...a)=>{try{c[n](...a)}catch(e){console.error(`control “${c.name}”`,e)}};return ()=>{}}
const setter=c=>act(c,['set','onChange','onInput','change','input','apply','on'])
const presser=c=>act(c,['press','run','action','click','onClick','onPress','set','apply'])
const now=c=>typeof c.value==='function'?c.value():typeof c.get==='function'?c.get():c.value

export function build(c){
  const tip=c.hint?{title:c.hint}:{}
  if(c.kind==='button'){const b=make('button',{type:'button',textContent:c.name,...tip});b.addEventListener('click',()=>presser(c)());return b}
  if(c.kind==='switch'){
    const i=make('input',{type:'checkbox',checked:!!now(c)});i.setAttribute('role','switch')
    i.addEventListener('change',()=>{c.value=typeof c.value==='function'?c.value:i.checked;setter(c)(i.checked)})
    return make('label',{className:'line one',...tip},make('span',{textContent:c.name}),i)
  }
  if(c.kind==='range'){
    const i=make('input',{type:'range',min:c.min??0,max:c.max??1,step:c.step??.01})
    i.value=now(c)??c.min??0
    i.addEventListener('input',()=>{const v=+i.value;if(typeof c.value!=='function')c.value=v;setter(c)(v)})
    return make('label',{className:'line',...tip},make('span',{textContent:c.name}),i)
  }
  if(c.kind==='choice'){
    const i=make('select');for(const o of c.options??[])i.append(make('option',{value:o.value??o,textContent:o.label??o}))
    i.value=now(c)??''
    i.addEventListener('change',()=>{c.value=i.value;setter(c)(i.value)})
    return make('label',{className:'line',...tip},make('span',{textContent:c.name}),i)
  }
  if(c.kind==='text'){
    const i=make('input',{type:'text',value:now(c)??'',placeholder:c.placeholder??''})
    i.addEventListener('change',()=>{c.value=i.value;setter(c)(i.value)})
    return make('label',{className:'line',...tip},make('span',{textContent:c.name}),i)
  }
  if(c.kind==='pick'||c.kind==='chips'){
    const row=make('div',{className:'row'})
    for(const o of c.options){
      const id=o.id??o,b=make('button',{type:'button',textContent:o.label??o})
      b.setAttribute('aria-pressed',c.kind==='pick'?id===c.value:!!o.on)
      b.addEventListener('click',()=>(c.set??c.toggle)(id))
      row.append(b)
    }
    return row
  }
  if(c.kind==='fold')return make('details',{open:!!c.open},make('summary',{textContent:c.label}),...c.items.map(build))
  return make('p',{className:'note',textContent:c.text??`${c.name??'A control'} has a kind this page does not know: ${c.kind}`})
}

const TITLES={skin:'Skin detail',eyes:'Eyes',mouth:'Mouth',softbody:'Soft body',clothing:'Clothes',hair:'Hair',speech:'Voice',motion:'Movement',presence:'Presence',living:'Living skin',expressions:'Expressions',faults:'Faults, for testing'}
export const title=t=>TITLES[t]??t
// What a visitor reaches for first comes first.
const ORDER=['faults','motion','presence','expressions','speech','clothing','hair','living','skin','softbody','mouth','eyes']

export class Controls{
  constructor(root){this.root=root;this.sections=[];this.open=new Set();this.waiting=0}
  show(sections){this.sections=sections;this.draw()}
  // Several changes in one frame make one redraw, and a slider being dragged is left alone.
  draw(){if(!this.waiting)this.waiting=requestAnimationFrame(()=>{this.waiting=0;this.paint()})}
  paint(){
    if(this.root.contains(document.activeElement)&&document.activeElement.matches('input:active,input[type=text]')){setTimeout(()=>this.draw(),300);return}
    const y=this.root.scrollTop,focus=document.activeElement?.closest?.('#panel')?.contains(document.activeElement)?this.path(document.activeElement):null
    this.root.replaceChildren(...this.sections.flatMap(s=>s.features?this.features(s.features):this.section(s)))
    this.root.querySelectorAll('details').forEach(d=>{const k=d.dataset.key;d.open=this.open.has(k);d.addEventListener('toggle',()=>d.open?this.open.add(k):this.open.delete(k))})
    this.root.scrollTop=y
    if(focus)this.find(focus)?.focus({preventScroll:true})
  }
  path(e){const s=e.closest('section');return s&&{key:s.dataset.key,n:[...s.querySelectorAll('button,input,select,summary')].indexOf(e)}}
  find({key,n}){return this.root.querySelector(`section[data-key="${key}"]`)?.querySelectorAll('button,input,select,summary')[n]}
  section({title:t,items}){
    const kids=items()
    if(!kids.length)return []
    const s=make('section',{},make('h2',{textContent:t}),...kids.map(build))
    s.dataset.key=t
    s.querySelectorAll('details').forEach((d,i)=>{d.dataset.key=t+i})
    return [s]
  }
  features(all){
    const out=[],missing=[]
    const rank=f=>ORDER.indexOf(f.topic)-(f.state==='broken'?100:0) // what is wrong comes first
    for(const f of [...all.list.values()].sort((a,b)=>rank(a)-rank(b))){
      if(f.state==='missing'){missing.push(title(f.topic));continue}
      const head=make('h2',{textContent:title(f.topic)}),s=make('section',{},head)
      s.dataset.key='feature-'+f.topic
      if(f.state==='waiting'||f.state==='loading')head.append(make('small',{textContent:'loading'}))
      else{
        const i=make('input',{type:'checkbox',checked:f.state==='on'});i.setAttribute('role','switch');i.setAttribute('aria-label',title(f.topic))
        i.addEventListener('change',()=>i.checked?all.attach(f.topic):all.detach(f.topic))
        head.append(i)
      }
      if(f.note)s.append(make('p',{className:'note'+(f.state==='broken'?' bad':''),textContent:f.state==='broken'?`Not working: ${f.note}`:f.note}))
      if(f.state==='on'){
        const c=(f.part.controls??[]).filter(Boolean),main=c.some(x=>x.main)?c.filter(x=>x.main):c.slice(0,3),rest=c.filter(x=>!main.includes(x))
        s.append(...main.map(build))
        if(rest.length){const d=build({kind:'fold',label:'More',items:rest});d.dataset.key='feature-'+f.topic;s.append(d)}
      }
      out.push(s)
    }
    if(missing.length){const s=make('section',{},make('h2',{textContent:'Not here yet'}),make('p',{className:'note',textContent:missing.join(', ')}));s.dataset.key='missing';out.push(s)}
    return out
  }
}
