import {petiole} from './petiole.mjs'
// Vine maple. A spreading, often multi-stemmed small tree. The shade forms
// lean out under conifers, while warmer crowns form on the light side of
// gaps. Every tier starts from the same forks and opposing pairs of leaves.
import sharp from 'sharp'
import {join} from 'node:path'
import {Model,limb} from './mesh.mjs'
import {growStem,junctionStats} from './shoot-junction.mjs'
import {LeafSpace} from './leaf-space.mjs'
import {fitBlade,inkBands} from './leaf-fit.mjs'
import {settle} from './posture.mjs'
import {polar,scale,blend,plus,point,UP,random,arr,walkPath,clamp,ramp} from './math.mjs'
import {bleed,rawImage} from './materials.mjs'
import {sources} from './files.mjs'
import {caneMap} from './willow.mjs'
import {vista} from './atlas.mjs'

const forms=[
  {height:1.19,reach:.48,canes:3,nodes:3,early:.15,role:'seedling'},
  {height:2.13,reach:1.21,canes:4,nodes:4,early:.095,role:'shade'},
  {height:2.93,reach:1.16,canes:5,nodes:4,early:.39,role:'opening'},
  {height:3.64,reach:1.48,canes:5,nodes:5,early:.25,role:'margin'}
]
const joint=.658
const mapleReach=[.285,.318,.376,.428,.52,.63]
const red=[.362,.077,.049]
const season=[
  [.51,.79,.72],[.796,.953,.812],[1.13,.862,.58],[1.35,.588,.62]
]
export async function mapleAtlas(dir){
  const n=512,width=n*2
  const pixels=await sharp(join(sources,'maple.png')).ensureAlpha().resize(n,n).raw().toBuffer()
  const rgb=Buffer.alloc(width*width*4)
  for(const [index,balance] of season.entries()){
    for(let i=0;i<n;i++)for(let j=0;j<n;j++){
      const src=(i+j*n)*4
      const dest=(i+index%2*n+(j+(index>>1)*n)*width)*4
      const u=(i+.5)/n,v=(j+.5)/n
      // Remove only the thin photographed stalk. The three-dimensional
      // petiole ends at the intersection of the radial veins.
      if(v>joint+.003&&Math.abs(u-.5)<.013+.31*Math.max(0,v-.684))continue
      const shift=1.+.037*Math.sin(32*u+19*v)+.031*Math.sin(u*11-v*38)
      for(let k=0;k<3;k++)rgb[dest+k]=Math.round(clamp(pixels[src+k]*balance[k]*shift,0,255))
      rgb[dest+3]=pixels[src+3]
    }
  }
  await rawImage(bleed(rgb,width),width,4).png().toFile(join(dir,'maple.cutout.png'))
}

// The blade is folded along the main vein. Additional rows preserve the
// lobes behind the petiole and a slight roll through the oldest leaf tips.
const ridges=[[.861,joint,.41,.162,.018],[.861,joint,.018],[.861,.018]]
export function maplePattern(alpha){
  const bands=inkBands(alpha,2,2,6)
  return ridges.map(rows=>fitBlade(bands,rows,{left:.017,right:.983}).map(([v,l,r])=>[v,Math.min(l,.446),Math.max(r,.554)]))
}
function blade(m,base,fwd,side,face,width,colour,bend,twist,motion,tile,lod,pattern,fallen=false){
  // A dry leaf can fill the frame from the ground, edge on. Preserve its
  // transverse folds independently of how the living canopy is reduced.
  const cols=lod===0&&fallen?4:lod<2?2:1
  const rows=lod===0&&fallen?[.861,joint,.41,.018]:ridges[lod]
  for(let j=0;j<rows.length;j++){
    const v=rows[j],t=joint-v
    const spine=plus(base,fwd,width*t).addScaledVector(face,lod===2?0:width*t*t*bend)
    const out=side.clone().applyAxisAngle(fwd,lod===2?0:twist*t)
    const n=face.clone().applyAxisAngle(fwd,lod===2?0:twist*t)
    for(let i=0;i<=cols;i++){
      const [left,right]=pattern?[pattern[lod][j][1],pattern[lod][j][2]]:[.017,.983]
      const u=cols===4?.017+.966*i/cols:i===0?left:i===cols?right:.5,x=u-.5
      const curl=lod===2?0:.27*x*x
      const p=plus(spine,out,width*x).addScaledVector(n,curl*width)
      const N=plus(n,out,-.54*x).addScaledVector(fwd,-2*t*bend).normalize()
      const light=.84+.183*ramp(-.1,.4,t)+.12*x
      const w=[motion[0],motion[1],.294*Math.hypot(x,t),motion[3]]
      m.vertex(p,N,(u+(tile&1))*.5,(v+(tile>>1))*.5,scale(colour,light),w)
      const index=m.count-1
      if(i&&j)m.quad(index-cols-2,index-cols-1,index,index-1)
    }
  }
}

// A seedling has one leader. On older stools a few basal trunks carry
// several crowns. Each rising side branch starts inside its actual parent,
// inherits its wind phase and turns outward before seeking light.
// https://landscapeplants.oregonstate.edu/plants/acer-circinatum
export function mapleFrame(id){
  const {height:H,reach:R,canes}=forms[id]
  const stems=[],roots=[1,2,3,2][id]
  for(let i=0;i<canes;i++){
    const r=random('vine maple',id,i),f=random('vine fork',id,i)
    const crown=(i===0?1:r(.57,.98))*H,reach=(i===0?r(.21,.5):r(.55,.96))*R
    const a=2.4*i+r(-.55,.55),phase=r(),kink=r(-.41,.4)
    const trunk=i<roots,parent=trunk?null:(i-roots)%roots
    const main=stems[parent]
    const birth=trunk?0:(i<roots*2?f(.115,.286):f(.341,.47))
    const root=trunk?polar(a,.054*i,-.107):walkPath(main.stem,birth)
    const push=[.04,.47,.12,-.22][id]*H, crook=r(-.137,.212)
    const height=Math.max(.22*H,crown*.83-.107-root.y)
    const flank=polar(a+1.57),sweep=f(-.19,.25)*R,twist=f(.103,.263)
    const bend=f(.84,1.31)*(id===1?.43:trunk?.179:.293)
    const stem=arr(13,j=>{
      const t=j/12,arc=Math.sin(Math.PI*t)
      const step=.89*t+bend*arc-.048*Math.sin(t*5.87)
      const p=plus(root,polar(a+twist*t,reach*step,height*(t+(trunk?.059:-.072)*arc)))
      p.x+=push*(t*(1.71-.9*t)+.18*arc)*(1-birth)+crook*Math.sin(t*7)*t
      p.z+=.13*t*H*Math.cos(i*2.9+t*2.7)
      return p.addScaledVector(flank,sweep*arc+reach*(kink*t*t+.115*Math.sin(8*t+i)*t))
    })
    const radius=trunk?(.012+.0069*H)*r(.87,1.12)*(i?.88:1.28):main.radius*(1-.88*birth)*f(.59,.83)
    const radii=stem.map((_,j)=>radius*(1-.88*j/12)*(j?j===1?1.09:1:trunk?1.69:1.22))
    stems.push({stem,phase:main?.phase??phase,radius,radii,a,parent,birth})
  }
  return stems
}

export function maple(id,lod,pattern){
  const {height:H,reach:R,nodes,early,role}=forms[id]
  const tree=new Model('maple-'+id+'-'+lod)
  const wood=tree.part('cane'),leaves=tree.part('maple')
  const near=lod===0
  let best=-Infinity,feature
  const forks=[]
  const ink=[.22,.177,.155],shoot=[.139,.165,.086]
  const space=new LeafSpace(),buds=[]
  let dormant=0
  const frame=mapleFrame(id),axes=[],joints=junctionStats()
  for(const [i,{a,stem,radius,radii,phase,parent,birth}] of frame.entries()){
    if(parent!=null&&i===frame.length-1){
      const o=stem[0],j=stem[1]
      const side=point().crossVectors(j.clone().sub(o),UP).normalize()
      forks.push({name:'second-leader',point:o.toArray(),width:radius*23,
        eye:plus(o,side,radius*21).addScaledVector(UP,-radius*9).toArray(),requires:['cane'],tolerance:radius*2,search:true})
    }
    const drift=p=>{const y=clamp(p.y/H);return [.215*y*y,.31*y,0,phase]}
    for(let k=1;k<stem.length;k++)space.path([stem[k-1],stem[k]],radii[k-1])
    const host=growStem(wood,stem,radii,[8,5,4][lod],
      {color:t=>blend(ink,shoot,birth+(1-birth)*t*t*t),wind:(t,p)=>drift(p),cap:'both',tile:.213,u:phase,
       flute:(t,dir,angle)=>1+.102*Math.cos(3*angle+t*3.1+phase)*(1-.83*t),
       shade:(q,dir,t)=>.71+.28*ramp(0,.35,t)+.128*dir.z},
      {parent:axes[parent],support:true,detail:lod===0,report:joints})
    axes.push(host)
    for(let k=0;k<nodes;k++)for(let side of [-1,1]){
      const seed=[id,i,k,side],randomArm=random(...seed,'fork')
      if(side===-1&&k!==nodes-1&&randomArm()<.164)continue
      const start=parent==null?.28:.187
      const t=k===nodes-1?1:start+(.947-start)*k/(nodes-1)+randomArm(-.063,.043)
      // The last pair emerges just below the cap. A start on the
      // cap would put half of each open ring outside its parent.
      const below=.83*radii.at(-1)/(stem.at(-1).distanceTo(stem.at(-2))*(stem.length-1))
      // Move only the insertion. Keep the centreline, buds and silhouette
      // beyond the first internode fixed on the original scaffold.
      const centre=walkPath(stem,t)
      const origin=t>1-below?walkPath(stem,1-below):centre
      const az=a+1.47*side+randomArm(-.83,.71)+.24*(k%2)
      const run=R*(.78-.27*t)*randomArm(.63,1.24)
      const lift=H*randomArm(.12,.25)*(1.08-.74*t)
      const shift=randomArm(-.53,.39)
      const branch=arr(6,j=>{
        const s=j*.2
        return j===0?origin:plus(centre,polar(az+shift*s,run*s,lift*s+run*(.05*s+.16*s*s)))
      })
      const thick=Math.max(.0053,radius*(.54-.25*t))
      for(let j=1;j<branch.length;j++)space.path([branch[j-1],branch[j]],thick*(1-.78*(j-1)/5))
      const taper=branch.map((_,j)=>thick*(1-.78*j/5))
      if(i===1&&k===1&&side===1)forks.push({name:'fork',point:origin.toArray(),width:thick*17,
        eye:plus(origin,polar(az+.93,thick*19,-thick*4)).toArray(),requires:['cane'],tolerance:thick*2.7,search:true})
      const sprigs=id===0?3:5
      for(let j=0;j<sprigs;j++){
        const f=random(...seed,j,'lateral'),terminal=j===sprigs-1
        const base=walkPath(branch,terminal?1:.32+.51*(j>>1))
        const dir=az+shift+(terminal?0:(j%2?1:-1)*f(.77,1.54))+f(-.28,.28)
        const length=(.145+R*.073)*f(.74,1.21)
        const rise=f(.04,.256)*Math.sqrt(H)
        const tip=arr(5,n=>{
          const u=n*.25
          return plus(base,polar(dir+u*.14,length*u,rise*(.45*u+.55*u*u)))
        })
        const twig=lod===2?[tip[0],tip[2],tip[4]]:tip
        const radii=twig.map((_,idx)=>.0036-.00226*idx/(twig.length-1))
        if(terminal){
          // A leader continues through the last node. Sweep one surface
          // across that node, with one bend, ring and wind weight.
          const axis=[...branch,...twig.slice(1)]
          const widths=[...taper,...radii.slice(1)]
          widths[5]=Math.min(taper[4],Math.max(taper[5],radii[0]))
          growStem(wood,axis,widths,near?4:3,{color:(v,p,n)=>blend(ink,shoot,Math.min(1,n/5)),
            tile:.094,u:phase,wind:(v,p)=>drift(p)},
            {parent:host,detail:lod===0,report:joints})
        }else limb(wood,twig,radii,near?4:3,{color:shoot,tile:.027,wind:(q,p)=>drift(p)})
        const flush=f()<early*ramp(.19,.62,base.y/H)
        space.path(tip,.0036)
        buds.push({dir,tip,twig,seed,j,drift,flush})
      }
    }
  }
  // Grow pairs only after every branch is known. A later branch may
  // otherwise pass through a blade that was clear when it opened.
  for(const {tip,twig,dir,seed,j,drift,flush} of buds){
    for(let l=0;l<4;l++){
      const at=walkPath(tip,.197+l*.266)
      for(const polarity of [-1,1]){
        const choice=random(...seed,j,l,polarity,'cane')
        if(choice()<.107&&l<3)continue
        const heading=dir+polarity*(l===3?.64:1.28)+choice(-.33,.33)+.45*(l%2)
        const fwd=polar(heading,1,choice(-.55,.56)+.16*l/3).normalize()
        const across=point().crossVectors(fwd,UP).normalize().applyAxisAngle(fwd,choice(-.91,.854))
        const face=point().crossVectors(across,fwd).normalize()
        const size=choice(.098,.154)*(l===3?.88:1)
        const reach=space.petiole(at,fwd,across,face,size,{steps:mapleReach,pad:.204*size,rest:true})
        if(reach==null){dormant++;continue}
        const end=plus(at,fwd,size*reach)
        space.path([at,end],.0011)
        if(lod===2&&l!==1&&l!==3)continue
        const start=lod===2?walkPath(twig,.197+l*.266):end
        const width=size*(lod===2?1.39:1)
        const w=drift(at)
        // At middle distance the 2 mm stalk projects well below a
        // pixel. Taper it to one vertex at the actual vein junction.
        if(lod<2)limb(wood,[at,start],lod?[.00158,.00008]:[.00107,.00072],3,
          {color:red,tile:.009,wind:()=>w,pointed:lod===1})
        const roll=choice(-.61,.043),twist=choice(-.47,.5)
        const tile=flush?(choice()<.24?3:2):choice()<.64?0:1
        const tone=(.46+.56*ramp(.02,.84,start.y/H))*choice(.74,1.15)
        blade(leaves,start,fwd,across,face,width,scale([.933,.93,.87],tone),roll,twist,w,tile,lod,pattern)
        const cost=start.x*.35+start.y-.87*start.z
        if(cost>best&&width>.095&&lod<2){
          best=cost
          const centre=plus(start,fwd,width*.19)
          feature=[
            {name:'veins',point:centre.toArray(),eye:plus(centre,face,width*1.14).toArray(),width:width*1.34,
              requires:['maple'],tolerance:width*.156,search:true},
            {name:'leaf-base',point:start.toArray(),eye:plus(plus(start,face,-width*.351),across,width*.274).toArray(),width:width*.46,
              requires:['cane','maple'],tolerance:width*.092,search:true}
          ]
        }
      }
    }
  }
  tree.tags={growth:'vine maple',junctions:joints,dormant,role,variant:id,level:lod,inspect:[
    {name:'root',point:[0,.018,0],width:.49,yaw:26,pitch:9,requires:['cane']},
    ...forks,...(feature||[]),{name:'canopy',point:[0,H*.69,0],width:R*2.36,yaw:107,pitch:71,requires:['maple']}
  ]}
  return tree
}

export async function mapleStand(dir,ids){
  await mapleAtlas(dir)
  await caneMap(dir)
  const alpha=await sharp(join(dir,'maple.cutout.png')).extractChannel(3).raw().toBuffer({resolveWithObject:true})
  const pattern=maplePattern(alpha)
  const family=ids.map(id=>[0,1,2].map(level=>maple(id,level,pattern)))
  await settle(dir,family,'maple')
  const far=await vista(dir,family.map(a=>a[0]),1024,'maplefall',3)
  return family.map((tiers,i)=>[...tiers,far[i]])
}


// Separate the fallen form from the living wind field. The central vein
// stays in contact with the soil while the edges dry and curl upward.
export function fallenMaple(id,lod){
  const tree=new Model('litter-'+id+'-'+lod)
  const lamina=tree.part('maple'),stem=tree.part('blade')
  const joints=[]
  // One contact per placement. A pile is made of separately fitted blades,
  // so its uphill side cannot hang in space when it crosses a bank.
  {
    const r=random('maple drifts',id,0)
    const a=r(0,Math.PI*2),wide=r(.143,.208)
    const base=point(0,.0013,0)
    const fwd=polar(a,1,r(.014,.089)).normalize()
    const side=point().crossVectors(fwd,UP).normalize()
    const face=point().crossVectors(side,fwd).normalize()
    const root=plus(base,fwd,-wide*.34).addScaledVector(side,r(-.012,.012))
    root.y=.003
    const mid=root.clone().lerp(base,.57).addScaledVector(side,.006)
    const colour=scale(id===11?[.666,.514,.571]:[1,.74,.637],r(.64,.97))
    const curl=r(.127,.392),twist=r(-.38,.26),tile=id===9?3:2
    blade(lamina,base,fwd,side,face,wide,colour,curl,twist,[0,0,0,0],tile,lod,undefined,true)
    petiole(stem,[root,mid,base],[.0014,.0011,.001],[.27,.086,.038],lod)
    joints.push(base.toArray())
  }
  lamina.wind.fill(0)
  tree.tags={growth:'shed leaves',joints,variant:id,level:lod,inspect:[
    {name:'vein',point:joints[0],width:.142,yaw:25,pitch:56,requires:['maple','blade']},
    {name:'roll',point:joints[0],width:.277,yaw:173,pitch:-11,requires:['maple']}]}
  return tree
}
