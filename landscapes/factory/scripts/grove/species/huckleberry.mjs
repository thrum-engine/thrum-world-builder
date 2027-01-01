// Vaccinium parvifolium. The green angled twigs carry single leaves
// and axillary flowers or berries, never a hanging bunch.
import {growCanes} from '../canes.mjs'
import {familyForm} from '../branch-family.mjs'
import {cell,leafyChart} from '../sclerophyll-atlas.mjs'
import {heathCup} from '../heath.mjs'
import {axisFrame,emitOvoid,emitFilament} from '../organ-mesh.mjs'
import {clamp,noise,point,plus,TAU,UP} from '../math.mjs'

const oval=(width,lean)=>t=>({
  half:width*(.026+.974*Math.sin(Math.PI*t**1.19)**.67),bend:lean*Math.sin(t*Math.PI)
})
function cuticle(i,j,span){
  // Periodic around the equator. Fade the tiny spots at the poles
  // where several longitudes share a single vertex.
  const x=i/(span-1),y=j/(span-1)
  const q=Math.sin(Math.PI*y)
  const pattern=scale=>noise(scale*x,scale*y*.58,71)*(1-x)+noise(scale*(x-1),scale*y*.58,71)*x
  const bloom=pattern(17)*.48+pattern(53)*.39+pattern(124)*.13
  const fleck=Math.max(0,pattern(78)-.8)*136
  const v=Math.round(clamp(235+q*((bloom-.5)*53+fleck),192,255))
  return [v,v-5,v-12,255]
}
export const atlasGroups={
  'huckleberry-leaves':leafyChart('huckleberry',[
    {source:'salal',gain:[.87,1.34,.9],form:oval(.266,.018),midrib:[171,192,87],vein:.47},
    {source:'flush',gain:[1.04,1.44,.78],form:oval(.237,-.019),midrib:[195,194,81],vein:.54},
    {source:'patina',gain:[.88,1.3,1.06],form:oval(.294,.009),midrib:[157,168,88],vein:.39},
    {source:'notch',gain:[.9,1.38,1.12],form:oval(.254,-.021),midrib:[173,196,88],vein:.41}
  ],{stem:[82,133,43],flush:.18,tissue:cuticle})
}
const stock=[
  {role:'bell',height:.89,reach:.46,radius:.042,canes:5,forks:5,arch:.29,blossom:.74,berry:0},
  {role:'ripe',height:1.28,reach:.71,radius:.066,canes:7,forks:6,arch:.36,blossom:0,berry:.85},
  {role:'tall',height:1.68,reach:.91,radius:.086,canes:8,forks:6,arch:.34,blossom:0,berry:.54}
]
export const spec={
  id:'huckleberry',label:'Red huckleberry',scientific:'Vaccinium parvifolium',biome:'temperate',
  archetype:'shrub',layer:'shrub',variants:[0,1,2],
  atlas:['huckleberry-leaves','pnw-bark'],foliageMat:'huckleberry',woodMat:'pnwbark',
  barkStrip:3,
  ranges:[3.5,10,38],pitch:1.45,crownRadius:.68,stemRadius:.035,soilDepth:.16,
  niche:{dy:[.45,35],slope:[0,1.02],moisture:[.35,1],sun:[.08,.75],shade:[.22,1],trail:.62,affinity:'nurse-wood'},
  wind:{stem:.54,branch:.077,flutter:.34,gust:.82,touchRadius:.45},
  transmission:[.48,.82,.96,.36],roughness:{foliage:.72,wood:.78},
  forms:stock.map(v=>({...v})),family:{},
  generators:['branch-family','blade-atlas','sclerophyll-atlas','thin-sprays','canes','fine-shoot','organ-mesh','heath'],
  estMeshKiB:1400,libraryMeshKiB:2290
}

const cream=cell(15),stem=[.42,.84,.16]
function flower(surface,ped,axis,h,wind,r,detail){
  const first=surface.count
  heathCup(surface,ped,axis,h,wind,{chart:cream,pink:1,globose:true,throat:.263,compact:!detail})
  const blush=r()**3
  const tint=[.62+.38*blush,1-.21*blush,.36+.25*blush]
  for(let i=first;i<surface.count;i++)for(let j=0;j<3;j++)
    surface.c[4*i+j]=Math.round((surface.c[4*i+j]*.59+104)*tint[j])
  if(!detail)return
  const {u,v}=axisFrame(axis)
  const tip=plus(ped,axis,h*1.08)
  emitFilament(surface,plus(ped,axis,-h*.04),tip,h*.05,h*.025,cream,stem,wind)
  emitOvoid(surface,tip,axis,.00024,.00015,5,3,cream,[.86,1,.29],wind)
  for(let k=0;k<8;k++){
    const a=TAU*k/8
    const out=plus(u.clone().multiplyScalar(Math.cos(a)),v,Math.sin(a))
    const end=plus(ped,axis,h*r(.82,.9)).addScaledVector(out,h*.123)
    emitFilament(surface,plus(ped,axis,h*.13),end,.000081,.00005,cream,[1,.91,.35],wind)
    emitOvoid(surface,end,axis,.00013,.00032,4,3,cream,[1,.59,.041],wind)
  }
}

function globe(surface,ped,axis,h,wind,r,detail,lod){
  const radius=h*.5
  const center=plus(ped,axis,radius*.92)
  const tint=[r(.65,.97),r(.014,.034),r(.011,.018)]
  const first=surface.count
  emitOvoid(surface,center,axis,radius,radius*.96,detail?16:lod?4:7,detail?11:lod?2:5,cream,tint,wind)
  // The surface deepens from the paler stem towards the cheek.
  for(let i=first;i<surface.count;i++){
    const t=point().fromArray(surface.p,3*i).sub(center).dot(axis)/radius
    const cap=Math.max(0,-t)**4
    const hollow=detail?clamp((t-.89)/.07):0
    if(hollow){
      const p=point().fromArray(surface.p,3*i)
      p.addScaledVector(axis,-radius*.094*hollow*hollow).toArray(surface.p,3*i)
      const radial=p.sub(center).addScaledVector(axis,-p.dot(axis)).multiplyScalar(1/radius)
      const normal=point().fromArray(surface.n,3*i).addScaledVector(radial,-1.62*hollow)
      normal.normalize().toArray(surface.n,3*i)
    }
    surface.c[4*i]=Math.min(255,Math.round(surface.c[4*i]*(1-t*.26-.3*hollow)))
    surface.c[4*i+1]+=Math.round(20*cap)
  }
  if(lod)return
  const eye=plus(center,axis,radius*(detail?.856:.94))
  const aged=[.114,.035,.01]
  emitOvoid(surface,eye,axis,radius*.18,radius*.059,detail?10:5,2,cream,aged,wind)
  if(!detail)return
  const {u,v}=axisFrame(axis)
  for(let k=0;k<5;k++){
    const a=TAU*k/5
    const out=plus(u.clone().multiplyScalar(Math.cos(a)),v,Math.sin(a))
    const p=plus(eye,out,radius*.18).addScaledVector(axis,radius*.052)
    emitOvoid(surface,p,plus(out,axis,.43),radius*.057,radius*.098,5,3,cream,[.29,.073,.02],wind)
  }
}

// Bend under the fruit. The pedicel is an extension of the wind-painted
// node. Its lowest point intersects the small cap of the bell or fruit.
function crop(s){
  const {axils,form,model,sp,lod}=s
  const ripe=form.berry>0,load=ripe?form.berry:form.blossom
  if(!load||lod===2)return
  const surface=model.part(sp.foliageMat)
  const sites=axils.filter(({shoot,i})=>shoot.lateral&&i>1)
    .sort((a,b)=>b.p.lengthSq()-a.p.lengthSq())
  let n=0
  for(const {shoot,i,p,root,main} of sites){
    const r=form.stream('crop',shoot.key,i)
    if(n&&r()>.23*load)continue
    const wind=shoot.stem[i],side=root.clone().sub(p).setY(0).normalize()
    const out=side.applyAxisAngle(UP,r(-.65,.65))
    const down=plus(UP.clone().negate(),out,r(.086,.38)).normalize()
    const h=ripe?r(.0066,.00945):r(.0043,.00565)
    const knee=plus(p,out,r(.0026,.0048)).addScaledVector(UP,-.0018)
    const ped=plus(knee,down,r(.0035,.0067))
    const seat=plus(ped,down,h*.091)
    const path=lod?[p,seat]:[p,p.clone().lerp(knee,.76),knee.clone().lerp(seat,.22),seat]
    const radii=lod?[.00039,.00028]:[.00037,.00025,.00023,.00031]
    s.helpers.barkTube(s.wood,path,radii,lod?3:5,sp.barkStrip,{color:stem,wind:()=>wind})
    const first=surface.i.length/3,detail=!lod&&n<2
    if(ripe)globe(surface,ped,down,h,wind,r,detail,lod)
    else flower(surface,ped,down,h,wind,r,detail)
    if(!n){
      const subject={material:surface.material,first,count:surface.i.length/3-first}
      const center=plus(ped,down,h*.5)
      const aim=ripe?plus(out,down,.79):plus(down,out,.17)
      s.inspect.push({...s.focus(ripe?'berry-calyx':'bell',center,aim,h*2.35),subject})
      const side=point().crossVectors(UP,out)
      s.inspect.push({...s.focus(ripe?'berry-and-leaf':'bell-and-leaf',
        plus(p,main.along,.22),plus(side,down,.37),h*3+main.along.length()),subject})
    }
    n++
  }
  s.organs=ripe?{berries:n}:{bells:n}
}

export function grow(sp,variant,lod,env,helpers){
  const form=familyForm(sp,variant,stock,{blade:.023,gauge:.0048,sprig:.145,retention:.94},{
    height:[.53,2.4],reach:[.31,1.23],radius:[.031,.15],canes:[3,8,true],forks:[4,7,true],
    arch:[.18,.59],blossom:[0,1],berry:[0,1],blade:[.013,.029],gauge:[.003,.009],
    sprig:[.064,.154],retention:[.39,1]
  })
  return growCanes(sp,variant,lod,env,helpers,{...form,cell,stool:form.radius,airy:true,
    internodes:5,rows:3,bud:.005,woodTint:[.52,.46,.24],flush:[.47,1,.19],
    fineTint:[.51,1,.22],cork:.15,petiole:.109,stalkTint:stem,
    leafTint:[.94,.97,.86],width:1.03},crop)
}
