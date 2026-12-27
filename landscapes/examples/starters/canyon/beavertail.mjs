// A colony of beavertail cactus grows as a branching stack of fleshy
// segments. All dimensions below are metres. The three pad surfaces and
// the petal fabric share one opaque atlas, including at the last LOD.
export const atlasGroups={
  cuticle:{
    source:{file:'world/art/beavertail.png',sha256:'a61ccaa0ad024364ccd84c947ce9c18592b3d1bb1c7505f6205f59bbe6c4c531'},
    material:'beavertail',side:1024,cutout:false
  }
}

export const spec={
  id:'beavertail',label:'Beavertail cactus',scientific:'Opuntia basilaris',biome:'arid',
  archetype:'succulent',layer:'ground',variants:[0,1,2,3],
  atlas:['cuticle'],foliageMat:'beavertail',ranges:[3.1,8.7,30],
  pitch:1.04,crownRadius:.35,stemRadius:0,soilDepth:.08,
  niche:{dy:[.58,32],slope:[0,.75],moisture:[-.14,.54],sun:[.34,1.08],shade:[-.17,.48],trail:.41},
  wind:{stem:0,branch:0,flutter:.054,gust:.12,touchRadius:0},
  transmission:null,roughness:{foliage:.73},estMeshKiB:4608,
  forms:[
    {fans:6,heart:3,size:.96,spread:1,heading:.52,flowers:2,buds:2,young:.37},
    {fans:8,heart:2,size:.86,spread:1.55,heading:1.17,flowers:0,buds:1,young:.17},
    {fans:4,heart:4,size:1.02,spread:.73,heading:4.5,flowers:1,buds:1,young:.48},
    {fans:3,heart:1,size:.73,spread:1.23,heading:2.1,flowers:0,buds:0,young:.8}
  ]
}

const tau=2*Math.PI
const still=[0,0,0,0]

// A single closed surface follows a succession of convex cross sections.
// The point at either end has a single vertex. Parameterise over the
// front and back faces so a thin lip does not inherit half the texture.
function solid(mesh,math,rows,sides,sample){
  const {point}=math
  const p=[],a=[],uv=[],ids=[],normals=[],start=mesh.count
  function add(t,c,s){
    const {at,u,v,rgb,wind=still}=sample(t,c,s)
    const index=p.length
    p.push(at);uv.push([u,v]);normals.push(point())
    mesh.vertex(at,point(),u,v,rgb,wind)
    return index
  }
  function triangle(i,j,k){
    const n=p[j].clone().sub(p[i]).cross(p[k].clone().sub(p[i])).normalize()
    normals[i].add(n);normals[j].add(n);normals[k].add(n)
    ids.push(i,j,k)
    mesh.i.push(start+i,start+j,start+k)
  }
  const first=add(0,0,0)
  for(let row=1;row<rows;row++){
    const t=.5-.5*Math.cos(Math.PI*row/rows),ring=[]
    for(let i=0;i<sides;i++){
      const angle=tau*i/sides
      ring.push(add(t,Math.cos(angle),Math.sin(angle)))
    }
    for(let i=0;i<sides;i++){
      const j=(i+1)%sides
      if(row===1)triangle(first,ring[j],ring[i])
      else {
        triangle(a[i],a[j],ring[i])
        triangle(a[j],ring[j],ring[i])
      }
    }
    for(let i=0;i<sides;i++)a[i]=ring[i]
  }
  const last=add(1,0,0)
  for(let i=0;i<sides;i++)triangle(a[i],a[(i+1)%sides],last)
  normals.forEach((n,i)=>n.normalize().toArray(mesh.n,3*(start+i)))
  return {p,uv,ids,normals}
}

// Anchor a tiny bristle in the triangle under its areole in the generated texture.
// The front and back have the same UV chart with opposite facing.
function anchor(surface,u,v,face){
  const {ids,uv,p,normals}=surface
  for(let i=0;i<ids.length;i+=3){
    const a=ids[i],b=ids[i+1],c=ids[i+2]
    const [x,y]=uv[a],dx=uv[b][0]-x,dy=uv[b][1]-y,ex=uv[c][0]-x,ey=uv[c][1]-y
    const det=dx*ey-dy*ex
    if(det*face<=0)continue
    const s=((u-x)*ey-(v-y)*ex)/det,t=((v-y)*dx-(u-x)*dy)/det
    if(s<0||t<0||s+t>1)continue
    const at=q=>q[a].clone().multiplyScalar(1-s-t).addScaledVector(q[b],s).addScaledVector(q[c],t)
    return {p:at(p),n:at(normals).normalize()}
  }
}

// Surveyed centres in each of the three source quadrants, in pixels.
const areoles=[
  [[165,22],[473,24],[316,72],[70,169],[214,170],[391,169],[536,177],[148,308],[301,294],[477,316],[221,433],[375,440],[540,454],[126,556],[301,563],[449,549]],
  [[162,42],[456,47],[310,91],[76,197],[207,180],[401,176],[548,186],[140,319],[298,295],[454,321],[224,431],[378,436],[534,454],[128,565],[303,559],[474,560]],
  [[183,33],[471,41],[328,87],[71,183],[219,175],[397,189],[549,181],[149,302],[319,305],[487,319],[224,429],[380,436],[541,454],[136,569],[308,562],[465,557]]
]

// Set an orthonormal frame around an axis using a preferred width vector.
function frame(axis,width){
  const out=axis.clone().cross(width).normalize()
  return {axis,side:out.clone().cross(axis).normalize(),out}
}

export function grow(species,variant,lod,env,{Model,math}){
  const {point,plus,polar,UP,mix,blend,scale,random,ramp}=math
  const form=species.forms[variant]
  const model=new Model([species.id,variant,lod].join('-')),mesh=model.part(species.foliageMat)
  const shape=(rows,sides,fn)=>solid(mesh,math,rows,sides,fn)
  const rng=(...keys)=>random(species.id,variant,...keys)
  const inspect=[]
  const camera=(name,p,dir,width)=>inspect.push({name,point:p.toArray(),eye:plus(p,dir,width*1.52).toArray(),width})
  const budWind=(strength,t)=>[0,0,strength*t,.28]
  // Rounded involucral scales, texture-bearing reproductive organs
  // and the small stem collar use the same tapered shell.
  const organ=(start,axis,side,length,radius,depth,slot,rgb,steps=4,sides=8,wind=0)=>{
    const f=frame(axis,side)
    return shape(steps,sides,(t,c,s)=>{
      const w=2*Math.sqrt(t*(1-t))
      const at=plus(start,f.axis,t*length).addScaledVector(f.side,w*c*radius).addScaledVector(f.out,w*s*depth)
      const [u,v,span]=slot
      return {at,u:u+w*c*span,v:v+(1-2*t)*span,rgb:scale(rgb,.75+.25*t),wind:budWind(wind,t)}
    })
  }
  const straw=[.81,.382,.018],light=[.195,.556,.006]
  const flowers=[],fruit=[]
  function hairs(surface,patch,f,index){
    const r=rng('hair',index)
    for(const [a,b] of areoles[patch])for(const face of [-1,1]){
      const root=anchor(surface,(a+(patch===1?627:0))/1254,(b+(patch===2?627:0))/1254,face)
      if(!root)continue
      const {p,n}=root
      if(p.y<.024)continue
      const angle=r(0,tau),lean=r(.26,.65)
      for(let j=0;j<4;j++){
        const turn=angle+j*2.39
        const axis=n.clone().addScaledVector(f.side,lean*Math.cos(turn)).addScaledVector(f.axis,.43+lean*Math.sin(turn)).normalize()
        const len=r(.002,.0039)
        const tint=blend([.46,.18,.052],[1,.77,.39],r(.12,1))
        organ(plus(p,n,-.00059),axis,f.side,len,.00028,.00022,straw,tint,2,4)
      }
    }
  }

  const pads=[]
  function pad(key,root,f,length,width,depth,patch){
    const r=rng('pad',key)
    const sweep=r(-.084,.116),bow=r(-.092,.074),asym=r(-.17,.19),tilt=r(-.19,.19)
    const bend=r(-.06,.06),shoulder=r(.31,.69),sun=r(.85,1.03)
    const dx=r(-.017,.017),dy=r(-.012,.012)
    const tag=pads.length
    const uvX=patch===1?.75:.25,uvY=patch===2?.75:.25
    const tint=patch===0?[.83,.96,1]:patch===1?[.744,.927,.786]:[.91,.944,.935]
    function local(t,c=0,s=0){
      const cross=2*Math.sqrt(t*(1-t))
      const edge=math.noise(4.2*t+tag,c+1.91,111+variant)-.5
      const w=c*cross*(1+shoulder*(t-.5))*(1+asym*c*(.16+.84*t)+.104*edge)
      const h=t+(.039*asym*c+.024*bend*s+.018*edge)*cross
      const profile=s*cross*(1.14-.36*t)
      const u=Math.tanh(w*.995)*1.107,v=2*t-1
      const at=plus(root,f.axis,h*length)
        .addScaledVector(f.side,width*(.5*w+sweep*t*t))
        .addScaledVector(f.out,.5*depth*profile+width*(bow*t*t+bend*w*w+tilt*w*t*.51))
      const tone=sun*(.62+.38*ramp(.04,.71,t))*(1-.09*Math.abs(w))
      return {at,u:uvX+.229*u+dx,v:uvY-.228*v+dy,rgb:scale(tint,tone)}
    }
    const surface=shape([14,6,4][lod],[22,10,6][lod],local)
    if(!lod)hairs(surface,patch,f,tag)
    const p={f,local,top:local(1).at}
    pads.push(p)
    return p
  }

  // A swollen ovary connects each flower to the pad margin. The outer
  // tepals spread out first, the pale inner whorl curls around the style.
  function bloom(pad,uid,closed){
    const r=rng('bloom',uid)
    const {f,top}=pad
    const axis=UP.clone().multiplyScalar(.64).addScaledVector(f.axis,.5)
      .addScaledVector(f.side,r(-.23,.23)).addScaledVector(f.out,r(-.17,.23)).normalize()
    const flower=frame(axis,f.side)
    const size=r(.87,1.18)*form.size
    const base=plus(top,f.axis,-.009),ovary=.033*size
    const height=plus(base,axis,ovary*.77)
    const n=closed?[7,4,0][lod]:[22,9,0][lod]
    const spot=[.79,.245,.125]
    organ(base,axis,flower.side,ovary,.009*size,.0086*size,spot,[.83,.56,.67],[7,4,3][lod],[12,8,4][lod])
    const direction=a=>flower.side.clone().multiplyScalar(Math.cos(a)).addScaledVector(flower.out,Math.sin(a))
    if(!lod)for(let i=0;i<9;i++){
      const directionAt=direction(2.4*i),t=.23+.054*i
      const scaleAxis=plus(axis,directionAt,.4-.34*t).normalize()
      const start=plus(base,axis,t*ovary).addScaledVector(directionAt,.0056*size)
      organ(start,scaleAxis,axis.clone().cross(directionAt).normalize(),size*.011,.0029*size,.0018*size,
        [.863,.117,.071],blend([.73,.61,.41],[.7,.32,.41],t),5,6)
    }
    if(lod===2){
      const small=closed?.011:.032
      organ(height,axis,flower.side,size*(closed?.021:.033),small*size,small*size,
        [.767,.68,.131],closed?[.87,.31,.52]:[.97,.56,.89],3,6,.05)
    }
    for(let i=0;i<n;i++){
      const rd=rng('perianth',uid,i),row=i/n
      const angle=i*2.399963+rd(-.17,.17)
      const spread=(closed?.22:mix(1.34,.71,row))*rd(.88,1.12)
      const length=(closed?.018:.034)*size*rd(.91,1.09)
      const width=(closed?.0048:.009)*size*rd(.86,1.22)
      const pinch=rd(.46,.79),twist=rd(-.31,.31)*[1,.57,.21][lod]
      const lane=.55+rd(0,.39),deep=rd(.03,.11)
      const root=plus(height,axis,(row-.44)*.0053)
      const radial=direction(angle),side=axis.clone().cross(radial).normalize()
      const pigment=closed?[.87,.52,.56]:blend([.93,.36,.83],[1,.93,1],row)
      const rows=[7,4,3][lod],sides=[8,6,4][lod]
      shape(rows,sides,(t,c,s)=>{
        const pitch=spread*(.83+[.47,.36,.19][lod]*(t-.5))
        const roll=direction(angle+twist*t*t)
        const normal=axis.clone().multiplyScalar(Math.sin(pitch)).addScaledVector(roll,-Math.cos(pitch))
        const tissue=2*Math.sqrt(t*(1-t))
        const x=c*tissue*(1+pinch*(t-.5))
        const at=plus(root,axis,.91*length*t*Math.cos(pitch*.86)).addScaledVector(roll,
          .0045*size+length*t*Math.sin(pitch*.84))
          .addScaledVector(side,width*x)
          .addScaledVector(normal,[.17,.085,.044][lod]*width*x*x+[.00053,.00092,.00142][lod]*size*s*tissue)
        const colour=scale(pigment,mix(.58,1.01,ramp(.08,.89,t))*(1-.18*x*x))
        return {at,u:lane+.036*x,v:.978-.426*t+deep*t,rgb:colour,wind:budWind(.132,t*t)}
      })
    }
    const centre=plus(height,axis,.017*size)
    if(closed){fruit.push(centre);return}
    flowers.push({centre,axis})
    const count=[54,8,0][lod]
    for(let i=0;i<count;i++){
      const vector=direction(i*2.4+r(-.08,.08))
      const inner=i/count
      const start=plus(height,vector,r(.002,.005)).addScaledVector(axis,-.003)
      const stem=axis.clone().addScaledVector(vector,.61*r(.66,1.24)*mix(1,.44,inner)).normalize()
      const span=size*r(.0188,.0234)
      const tip=plus(start,stem,span-.001)
      organ(start,stem,flower.side,span,.00058,.00047,[.834,.571,.024],[.93,.57,.52],3,4,.02)
      organ(tip,stem,vector,.0025*size,.00093,.00126,straw,[1,.682,.066],3,4,.012)
    }
    const style=plus(height,axis,-.004)
    organ(style,axis,flower.side,.028*size,.0018,.0016,light,[1,.93,.91],4,lod?4:8)
    if(!lod)for(let i=0;i<6;i++){
      const branch=axis.clone().addScaledVector(direction(tau*i/6),.84).normalize()
      organ(plus(style,axis,.026*size),branch,flower.side,.005,.00091,.00088,light,[.99,.95,.8],3,4)
    }
  }

  // Woody crown below the soil and the first lateral roots. Widen
  // towards the branching pads, taper below the dry surface layer.
  const crown=point(0,-.11,0),root=frame(UP,polar(form.heading))
  shape([8,5,3][lod],[14,8,6][lod],(t,c,s)=>{
    const grain=math.noise(2*c+.9*t,2*s-.56*t,7)-.5
    const radius=2*Math.sqrt(t*(1-t))*(.006+.066*t*t)*(1+.245*grain)
    const at=plus(crown,UP,.128*t).addScaledVector(root.side,c*radius+.013*(1-t))
      .addScaledVector(root.out,s*radius+.008*(1-t))
    return {at,u:.172+.093*c,v:.864-.251*t,rgb:[.51,.378,.21]}
  })
  for(let i=0;i<5;i++){
    const r=rng('root',i),a=form.heading+i*2.39
    const axis=polar(a,.65,-r(.32,.68)).normalize()
    const foot=polar(a,.011,-r(.013,.029))
    const {side,out}=frame(axis,polar(a+Math.PI*.5))
    const length=r(.081,.153),swerve=r(-.023,.019),fall=r(-.023,.002)
    function along(t){
      return plus(foot,axis,length*t).addScaledVector(side,swerve*t*t).addScaledVector(out,fall*t)
    }
    shape([8,5,3][lod],[8,6,4][lod],(t,c,s)=>{
      const w=.0096*2*Math.sqrt(t*(1-t))*(1.12-.973*t)
      const at=along(t).addScaledVector(side,w*c).addScaledVector(out,w*s)
      return {at,u:.15+.039*c,v:.846-.274*t,rgb:[.51,.375,.235]}
    })
    if(!lod)for(const t of [.43,.71]){
      const root=along(t)
      const dir=plus(axis,side,r()>.5?.79:-.79).normalize()
      organ(root,dir,out,r(.024,.058),.00186,.0016,[.183,.797,.084],[.6,.41,.26],4,6)
    }
  }
  const tips=[]
  for(let i=0;i<form.fans;i++){
    const r=rng('fan',i)
    const a=form.heading+tau*i/form.fans+r(-.21,.21)
    const turn=r(-.93,.78),splay=r(.51,1.62)*form.spread
    const radial=polar(a),side=polar(a+Math.PI*.5+turn)
    const axis=plus(UP,radial,splay).normalize()
    const f=frame(axis,side)
    const len=form.size*r(.136,.212),width=len*r(.62,.78)
    const parent=pad(i,polar(a,r(.008,.018),r(-.036,-.018)),f,len,width,len*r(.17,.22),i%3===0?2:0)
    const shoots=r()<.44?1:2
    for(let j=0;j<shoots;j++){
      const r2=rng('child',i,j)
      const split=shoots===1?r2(-.26,.24):j===0?r2(-.73,-.56):r2(.52,.7)
      const join=parent.local(1-.055-.22*split*split,split,0).at
      const lean=plus(UP,radial,r2(.14,.92)*form.spread).addScaledVector(f.side,split*r2(1.29,1.59)).normalize()
      const face=frame(lean,plus(f.side,f.out,r2(-1.22,1.32)))
      const ratio=r2(.7,1.05),size=form.size*ratio
      const child=pad([i,j],join,face,size*r2(.134,.187),size*r2(.089,.136),size*r2(.021,.034),r2()<form.young?1:0)
      tips.push(child)
    }
  }
  // A younger, upright fan emerges from the sheltered core.
  for(let i=0;i<form.heart;i++){
    const r=rng('heart',i),a=form.heading+2.18*i+.51
    const f=frame(plus(UP,polar(a),r(.09,.49)).normalize(),polar(a+r(.77,1.88)))
    const size=form.size*r(.79,1.18)
    const p=pad(['heart',i],polar(a,.018,-.022),f,.153*size,.107*size,.031*size,i?0:2)
    if(i+1===form.heart&&form.heart>1)continue
    const up=plus(f.axis,f.side,r(-.23,.29)).normalize()
    const joint=p.local(.917,r(-.31,.38),0).at
    tips.push(pad(['heart-tip',i],joint,frame(up,plus(f.side,f.out,-.73)),.133*size,.086*size,.023*size,i?1:0))
  }
  tips.sort((a,b)=>b.top.y-a.top.y)
  const heads=form.flowers+form.buds?[tips[0]]:[]
  while(heads.length<form.flowers+form.buds){
    const gap=q=>Math.min(...heads.map(other=>other.top.distanceTo(q.top)))
    const score=q=>gap(q)+q.top.y*.5
    heads.push(tips.filter(q=>!heads.includes(q)).sort((a,b)=>score(b)-score(a))[0])
  }
  heads.forEach((head,i)=>bloom(head,i,i>=form.flowers))
  if(flowers.length){
    const {centre,axis}=flowers[0]
    camera('Open flower',centre,axis.clone().addScaledVector(heads[0].f.out,.58).normalize(),.092*form.size)
  }else{
    const p=tips.at(-1)
    camera('Rim',p.local(.77,0,1).at,plus(p.f.out,UP,.6).normalize(),.121*form.size)
  }
  const study=tips[0]
  camera('Pad and areoles',study.local(.62,0,1).at,plus(study.f.out,UP,.18).normalize(),.158)
  if(fruit.length)camera('New growth',fruit[0],plus(UP,heads[form.flowers].f.out,1.61).normalize(),.097*form.size)
  else camera('Old and new',pads[1].top,plus(pads[1].f.out,UP,.67).normalize(),.171*form.size)
  model.tags={closed:true,species:species.id,archetype:species.archetype,variant,lod,inspect,
    animation:{wind:species.wind,touchRadius:0,height:.44,reach:.37}}
  return model
}
