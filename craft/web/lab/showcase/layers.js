import {animationRoot} from '../animation.js'
// What lies under what one sees. Most of it the parts of her can show themselves (softbody.js, living.js); clay, relief and colour are three more ways to end the skin's
// own shader, and the guide hairs are drawn from the same numbers that bend the hair. Whatever is on her as clothing stays as it is in every one of them.
// A layer stands beside the finished picture, with a line between them that one can move: the same moment is drawn twice into one picture, left of the line as the layer,
// right of it as she is.

import * as T from 'three'

const KINDS={clay:1,relief:2,colour:3},BALD=['clay','relief','colour'],HALVES=[...BALD,'blood','guides'],clamp=(x,a,b)=>Math.min(b,Math.max(a,x)),thousands=n=>`${Math.round(n/1000)},000`

export class Layers{
  // line: the button that divides the picture; page(): what the words of the page take away at each side, in pixels
  constructor(p,line,page){
    Object.assign(this,{p,line,page,now:'skin',list:[],undo:null,lines:null,split:0,to:0,u:{layerIs:{value:0},layerWhite:{value:1}}})
    let grip=null
    line.addEventListener('pointerdown',e=>{if(e.button)return;grip={x:e.clientX,split:this.split};line.setPointerCapture(e.pointerId);line.focus({preventScroll:true})})
    line.addEventListener('pointermove',e=>{if(grip)this.set(grip.split+(e.clientX-grip.x)/innerWidth)})
    for(const k of ['pointerup','pointercancel','lostpointercapture'])line.addEventListener(k,()=>{grip=null})
    line.addEventListener('keydown',e=>{const step={ArrowLeft:-.02,ArrowDown:-.02,ArrowRight:.02,ArrowUp:.02,PageDown:-.1,PageUp:.1,Home:-2,End:2}[e.key];if(step){e.preventDefault();e.stopPropagation();this.set(this.split+step)}})
  }
  // Where the line stands, as a share of the window; at once, or by itself in the next second.
  set(split,glide=false){
    const {left,right,bottom}=this.page(),w=innerWidth,low=(left+24)/w,high=(w-right-24)/w,to=clamp(split,low,high)
    this.to=to;if(!glide)this.split=to
    this.span=[low,high]
    this.line.style.height=innerHeight-bottom+'px'
    this.lay()
  }
  lay(){const [low,high]=this.span;this.line.style.left=this.split*100+'%';this.line.setAttribute('aria-valuenow',Math.round(100*(this.split-low)/(high-low)))}
  step(dt){if(this.halved&&Math.abs(this.to-this.split)>1e-4){this.split+=(this.to-this.split)*(1-Math.exp(-dt*5));this.lay()}}
  get halved(){return HALVES.includes(this.now)}

  // Once her parts are there and before anybody sees her, because a new line in a shader takes the graphics card a moment.
  ready(){
    const {p}=this,{stage}=p,on=t=>!!p.part(t),{u}=this
    if(on('skin'))this.undo=stage.patch(stage.body,'layers',s=>{
      if(!s.fragmentShader.includes('skinN1'))return // the skin's other pictures, of light and of place, stay as they are
      Object.assign(s.uniforms,u)
      s.fragmentShader=s.fragmentShader.replace('#include <common>','#include <common>\nuniform float layerIs,layerWhite;float layerWorn=0.;bool layerClay(){return layerIs>.5&&layerIs<2.5;}')
        .replace('#include <color_fragment>',`layerWorn=cloth;
if(layerClay()){cloth=1.;diffuseColor.rgb=mix(vec3(.50,.475,.45),diffuseColor.rgb,layerWorn);}
#include <color_fragment>`)
        .replace('#include <metalnessmap_fragment>',`if(layerClay())roughnessFactor=mix(.58,roughnessFactor,layerWorn);
#include <metalnessmap_fragment>`)
        .replace('#include <clearcoat_normal_fragment_begin>',`if(layerClay())normal=normalize(mix(layerIs>1.5?skinN1-skinG-skinP:skinN1,nonPerturbedNormal,layerWorn));
#include <clearcoat_normal_fragment_begin>`)
        .replace('#include <opaque_fragment>',`if(layerIs>2.5&&layerIs<3.5)outgoingLight=mix(skinAlbedo*layerWhite,outgoingLight,layerWorn);
#include <opaque_fragment>`)
    })
    this.halves()
    const points=stage.surface.count,scalp=p.part('hair')?.data?.scalp
    this.list=[
      on('skin')&&{id:'clay',name:'The sculpt',shot:'face',say:`${thousands(points)} points, moved until they lay where her photographs show them. Here in plain clay.`},
      on('skin')&&{id:'relief',name:'Relief',shot:'cheek',say:'The same clay with pores, fine lines and creases, read from close photographs.'},
      on('skin')&&{id:'colour',name:'Colour',shot:'face',say:'What is left when all light is taken away: pigment, freckles and the blood under the skin.'},
      on('living')&&{id:'blood',name:'Blood',shot:'face',say:'Red where blood gathers, blue where it drains, here while she blushes.'},
      on('softbody')&&{id:'flesh',name:'Soft tissue',shot:'whole',say:'Soft tissue follows the skeleton with a slight delay. The colours show how far the skin is stretched.'},
      scalp&&{id:'guides',name:'Guide hairs',shot:'hair',say:`${p.part('hair').guides.count} hairs react to their own weight, the wind and the shoulders. The other ${thousands(p.part('hair').long?.own?.note.grown??scalp.strands)} go with them.`},
      on('clothing')&&{id:'pattern',name:'Sewing pattern',shot:'whole',say:'The flat pieces the outfit was cut from, to one scale. The edges are sewn together, and the cloth does the rest.',more:()=>this.pattern()}
    ].filter(Boolean)
  }

  show(id){
    const {p}=this,was=this.now,to=id??'skin'
    if(was===to)return
    this.now=to
    if(to==='blood')p.body('Blushing');else if(was==='blood')p.body('Calm')
    const soft=p.part('softbody');if(to==='flesh'){soft?.set({view:1});p.move('Hops')}else if(was==='flesh'){soft?.set({view:0});p.move('Idle')}
    if(to==='guides')this.lines??=this.draw()
    this.line.classList.toggle('here',this.halved);this.line.tabIndex=this.halved?0:-1
    if(this.halved){
      this.line.firstElementChild.textContent=this.list.find(l=>l.id===to).name
      const {left,right}=this.page(),middle=(left+(innerWidth-left-right)/2)/innerWidth
      if(!HALVES.includes(was)){this.set(0);this.set(middle,true)}
    }
  }

  // Puts her into the state of the layer and gives back what brings her out of it again.
  layered(){
    const {p,u,now}=this,{stage}=p,hair=p.part('hair'),long=hair?.long,kept=[],put=(o,k,v)=>{if(o&&o[k]!==v){kept.push([o,k,o[k]]);o[k]=v}},light=stage.light.now
    put(u.layerIs,'value',KINDS[now]??0);u.layerWhite.value=(light?.ref??3)/Math.PI
    if(BALD.includes(now)||now==='guides'){
      for(const m of long?[...long.parts,...long.parts.map(m=>m.rim),long.loose,long.wisps,long.mark,long.caster]:[])put(m,'visible',false)
      put(long?.uniforms.hairOn,'value',0)
    }
    if(BALD.includes(now))for(const m of Object.values(hair?.short.meshes??{}))put(m,'visible',false)
    const dial=p.part('living')?.uniforms?.livingDial;if(dial&&now==='blood')put(dial.value,'w',1)
    if(this.lines)put(this.lines,'visible',now==='guides')
    return ()=>{for(const [o,k,v] of kept.reverse())o[k]=v}
  }
  // Just before the picture is drawn, the layer is drawn into its part of it. Then the rest goes on as always, on the other side of the line; her light and shadows are
  // worked out last for her finished self, because the next picture's skin looks at them.
  halves(){
    const {p:{stage}}=this,{scene,lens,renderer:r}=stage,whole=to=>to===(lens.on?lens.full:null)
    const only=(to,from,end)=>{ // from and end: shares of the picture's width
      if(to){const {width:w,height:h}=to,x=Math.round(from*w);to.scissor.set(x,0,Math.round(end*w)-x,h);to.scissorTest=true;r.setRenderTarget(to)}
      else{const w=innerWidth,x=from*w;r.setScissor(x,0,end*w-x,innerHeight);r.setScissorTest(true)}
    }
    const all=to=>{if(to){to.scissorTest=false;to.scissor.set(0,0,to.width,to.height)}else r.setScissorTest(false)}
    let busy=false
    scene.onBeforeRender=(_,s,camera,to)=>{
      if(busy||!this.halved||!whole(to))return
      busy=true
      const back=this.layered()
      try{only(to,0,this.split);r.render(scene,camera)}finally{back();busy=false;only(to,this.split,1)}
    }
    scene.onAfterRender=()=>{if(!busy&&this.halved&&whole(r.getRenderTarget()))all(r.getRenderTarget())}
    // The loose single hairs come last, over the finished picture.
    const loose=this.p.part('hair')?.stray?.scene
    if(loose){
      loose.onBeforeRender=(_,s,camera,to)=>{if(!to&&this.halved&&this.now!=='blood')only(null,this.split,1)}
      loose.onAfterRender=()=>{if(!r.getRenderTarget())all(null)}
    }
  }

  // The pieces as the clothes study cut them, each by itself, so that they fit the column.
  async pattern(){
    const worn=this.p.part('clothing'),set=worn?.sets.find(s=>s.id===worn.wears),own=worn?.head?.garments?.map(g=>g.name)??[]
    const files=set?[...(own.length?own:[set.file]),...(set.under&&set.under!=='under'?[set.under]:[])]:[],box=document.createElement('div'),W='http://www.w3.org/2000/svg' // underwear is not shown
    box.className='pieces'
    for(const f of files){
      const text=await fetch(`${animationRoot(this.p.stage.id)}/lab/clothing/${this.p.stage.id}/${f}.svg`).then(r=>r.ok?r.text():'').catch(()=>'')
      for(const [,d] of text.matchAll(/<path d="([^"]+)" class="panel/g)){
        const [xs,ys]=[...d.matchAll(/(-?[\d.]+),(-?[\d.]+)/g)].reduce((a,m)=>(a[0].push(+m[1]),a[1].push(+m[2]),a),[[],[]]),x=Math.min(...xs),y=Math.min(...ys),w=Math.max(...xs)-x,h=Math.max(...ys)-y
        const svg=document.createElementNS(W,'svg'),path=document.createElementNS(W,'path')
        svg.setAttribute('viewBox',`${x-6} ${y-6} ${w+12} ${h+12}`);svg.style.width=`${(w+12)*.1}px`;path.setAttribute('d',d);svg.append(path);box.append(svg)
      }
    }
    return box
  }

  // Each guide hair as a band that always faces the camera and is as wide as a pencil line, however near one is.
  draw(){
    const {place}=this.p.part('hair').guides,{width:points,height:count}=place.image,n=count*(points-1),at=new Float32Array(n*6*3),g=new T.BufferGeometry()
    let o=0
    for(let h=0;h<count;h++)for(let i=0;i<points-1;i++)for(const [k,s] of [[0,-1],[1,-1],[1,1],[0,-1],[1,1],[0,1]]){at[o++]=i+k;at[o++]=h;at[o++]=s}
    g.setAttribute('position',new T.BufferAttribute(at,3))
    const m=new T.ShaderMaterial({side:T.DoubleSide,uniforms:{place:{value:place},px:{value:new T.Vector2()},last:{value:points-1}},
      vertexShader:`uniform highp sampler2D place;uniform vec2 px;uniform float last;varying vec2 vAt;
vec4 seen(float i){return projectionMatrix*viewMatrix*vec4(texelFetch(place,ivec2(int(clamp(i,0.,last)),int(position.y)),0).xyz,1.);}
void main(){vec4 a=seen(position.x-1.),b=seen(position.x+1.),p=seen(position.x);vec2 d=normalize((b.xy/b.w-a.xy/a.w)*px+1e-5);
p.xy+=vec2(-d.y,d.x)*position.z*mix(1.5,.7,position.x/last)*2./px*p.w;p.z-=.002*p.w;gl_Position=p;vAt=vec2(position.x/last,fract(position.y*.618));}`,
      fragmentShader:`varying vec2 vAt;void main(){gl_FragColor=vec4(mix(mix(vec3(.36,.075,.018),vec3(.60,.17,.04),vAt.y),vec3(.72,.27,.08),vAt.x*.6),1.);
#include <tonemapping_fragment>
#include <colorspace_fragment>
}`})
    const mesh=new T.Mesh(g,m);mesh.frustumCulled=false;mesh.userData.stage=true;mesh.visible=false // but where its own half is drawn
    mesh.onBeforeRender=r=>r.getDrawingBufferSize(m.uniforms.px.value)
    this.p.stage.scene.add(mesh)
    return mesh
  }
}
