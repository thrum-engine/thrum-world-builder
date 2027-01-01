// What a frame costs and who spends it, and the picture size that keeps the rate steady.

import {title} from './panel.js'

const make=(tag,props={},...kids)=>{const e=Object.assign(document.createElement(tag),props);e.append(...kids);return e}
const ms=v=>v==null?'–':v<.05?'0':v.toFixed(v<10?1:0)

export class Cost{
  constructor(root,renderer,features){
    Object.assign(this,{root,renderer,features,bytes:0,opened:0,gap:16.7,gpu:null,script:0,since:0,scale:1,effort:1,good:0,poor:0,patience:5000,rose:1e9})
    const gl=this.gl=renderer.getContext()
    this.timer=gl.getExtension('EXT_disjoint_timer_query_webgl2')
    this.waiting=[]
    this.most=renderer.getPixelRatio()
    this.log=[] // recent frame gaps, for the measured report
    document.addEventListener('visibilitychange',()=>{this.skip=3})
  }

  fitSize(w,h){this.w=w;this.h=h;this.apply()}
  apply(){this.renderer.setPixelRatio(this.most*this.scale);this.renderer.setSize(this.w,this.h,false)}

  begin(gap){
    this.started=performance.now()
    if(this.skip>0){this.skip--;return}
    // Browsers stop the clock of a page nobody looks at, or let it run in bursts. A long wait that our own work does not explain is one of those,
    // and no reason to draw less.
    if(gap>250&&Math.max(this.script,this.gpu??0)<gap/2){this.skip=2;this.poor=0;return}
    if(gap>0&&gap<400){this.gap+=(gap-this.gap)*.05;this.log.push(gap);if(this.log.length>1200)this.log.shift();this.steady(gap)}
  }

  // Less when frames run late, more again when there is plenty of room. Sixty a second is the aim. When more turns out to be too much, the next
  // try waits twice as long, so that the picture does not keep changing between sharp and soft. Fewer pixels help only when the graphics card
  // is what is late; effort is for the features, which draw and work out less as it falls, and that helps either way.
  steady(gap){
    if(this.hold)return
    const late=this.gap>18.8,easy=this.gap<17.4&&(this.gpu===null||this.gpu<8.5)
    this.poor=late?this.poor+gap:0
    this.good=easy?this.good+gap:0
    this.rose+=gap
    const soften=this.scale>.5&&(this.gpu===null||this.gpu>7||this.gpu>this.script),less=this.scale<1
    if(this.poor>900&&(soften||this.effort>.5)){
      if(this.rose<4000)this.patience=Math.min(160000,this.patience*2)
      this.effort=Math.max(.5,this.effort*.86);this.poor=this.good=0;this.rose=1e9
      if(soften){this.scale=Math.max(.5,this.scale*.86);this.apply()}
    }else if(this.good>this.patience&&(less||this.effort<1)){
      this.effort=Math.min(1,this.effort*1.1);this.good=this.rose=0
      if(less){this.scale=Math.min(1,this.scale*1.1);this.apply()}
    }
  }

  // The graphics card's time is taken around the whole frame, because features draw pictures of their own before the last one.
  open(){const {gl,timer}=this;if(timer&&this.waiting.length<4){this.q=gl.createQuery();gl.beginQuery(timer.TIME_ELAPSED_EXT,this.q)}}
  close(stage){
    const {gl,timer,q}=this
    if(q){gl.endQuery(timer.TIME_ELAPSED_EXT);this.waiting.push(q);this.q=null}
    while(this.waiting.length&&gl.getQueryParameter(this.waiting[0],gl.QUERY_RESULT_AVAILABLE)){
      const o=this.waiting.shift(),bad=gl.getParameter(timer.GPU_DISJOINT_EXT),t=gl.getQueryParameter(o,gl.QUERY_RESULT)/1e6
      gl.deleteQuery(o)
      if(!bad&&t<200)this.gpu=this.gpu===null?t:this.gpu+(t-this.gpu)*.08
    }
    this.script+=(performance.now()-this.started-this.script)*.06
    if(!this.root.hidden&&performance.now()-this.since>500){this.since=performance.now();this.paint(stage)}
  }

  show(on){this.root.hidden=!on}

  // Switch each running feature off and on again and compare what the graphics card spends. Takes a few seconds each.
  async measure(){
    if(!this.timer||this.busy)return
    this.busy=true
    const kept=this.scale,settle=async()=>{await new Promise(r=>setTimeout(r,900));this.gpu=null;await new Promise(r=>setTimeout(r,1100));return this.gpu}
    this.hold=true
    for(const f of [...this.features.list.values()].filter(f=>f.state==='on')){
      const on=await settle()
      this.features.detach(f.topic)
      const off=await settle()
      await this.features.attach(f.topic)
      f.gpu=on-off
    }
    this.hold=false;this.scale=kept;this.busy=false
  }

  // Middle and worst of the last frames, in milliseconds.
  report(){const l=[...this.log].sort((a,b)=>a-b),q=p=>l[Math.min(l.length-1,Math.floor(p*l.length))]??0;return {frames:l.length,fps:l.length?1000*l.length/l.reduce((s,v)=>s+v,0):0,median:q(.5),p95:q(.95),p99:q(.99),worst:l.at(-1)??0,gpu:this.gpu,script:this.script,pixels:[this.renderer.domElement.width,this.renderer.domElement.height],scale:this.scale}}

  paint(stage){
    if(!stage)return
    const row=(...c)=>make('tr',{},...c.map((t,i)=>make(i?'td':'th',{textContent:t}))),info=this.renderer.info
    const table=make('table',{},make('tr',{},...['','script ms','graphics ms','load s'].map(t=>make('th',{textContent:t}))))
    table.append(row('Whole frame',ms(this.script),ms(this.gpu),(this.opened/1000).toFixed(1)))
    for(const [k,n] of [['flesh','Flesh, today’s'],['touch','Touch'],['wind','Air'],['water','Water']])table.append(row(n,ms(stage.cost[k]),'',''))
    for(const f of this.features.list.values())if(f.state!=='missing')table.append(row(title(f.topic),f.state==='on'?ms(f.step):f.state,ms(f.gpu),f.load?(f.load/1000).toFixed(1):''))
    const b=make('button',{type:'button',textContent:this.busy?'Measuring…':'Measure each on the graphics card',disabled:!!this.busy||!this.timer});b.addEventListener('click',()=>this.measure())
    const some=[...this.features.list.values()].some(f=>f.state==='on')
    this.root.replaceChildren(table,make('p',{textContent:`${Math.round(1000/this.gap)} frames a second at ${this.renderer.domElement.width} × ${this.renderer.domElement.height}. ${(info.render.triangles/1e3).toFixed(0)}k triangles, ${info.render.calls} draws, ${(this.bytes/1e6).toFixed(1)} MB loaded.`}),...(some?[make('div',{className:'row'},b)]:[]))
  }
}
