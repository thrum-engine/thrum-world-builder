// Original game-side import fixture for the two-biome layout study.
// The offset overhang, thin bevels, open windows and narrow entrance
// exercise bearing, UVs, per-primitive materials and jamb clearance.
// Only the test game knows this building. No generator recognises it.
import {join} from 'node:path'
import {mkdirSync} from 'node:fs'
import {Vector3,Matrix3,CylinderGeometry} from 'three'
import {RoundedBoxGeometry} from 'three/addons/geometries/RoundedBoxGeometry.js'
import sharp from 'sharp'
import {workshop} from '../props/workshop.mjs'
import {makeTimberMaps} from '../props/stock.mjs'
import {save as saveJSON} from '../files.mjs'

// The board textures and their seed belong to the game. A narrow
// bevel catches the sun, with four nearly flush dogs over the stringers.
export function makeWalkwayTimbers(root){
  for(const [i,tone] of ['timber','heart','pale','timber','pale'].entries()){
    const {box,add,save,r}=workshop(root,[tone,'iron'],17413*(i+1))
    box(tone,0,.043,0,.32,.086,1.76,.006+r()*.004)
    for(const z of [-.64,.64])for(const x of [-.082,.082]){
      const g=new CylinderGeometry(.009,.013,.014,7)
      add('iron',g,[x+r()*.006,.0795,z+r()*.01],null,1)
    }
    save('board-'+i)
  }
  const {box,save}=workshop(root,['structural'])
  box('structural',0,1.6,0,.164,3.2,.164,.006)
  save('pile')
}

export async function makeShelter(root,kit){
  mkdirSync(root,{recursive:true})
  await makeTimberMaps(root)
  for(const [id,res] of [['gneiss',384],['gneiss.orm',128]])
    await sharp(join(kit,id+'.jpg')).resize(res,res).png().toFile(join(root,id+'.png'))
  const {box,nail,r,wood,save}=workshop(root)
  function course(side,a,b,sign,window=false){
    const front=side==='z'
    function block(mat,u,y,h,w,d,offset=0,bevel=.007){
      const c=sign*((front?1.856:2.556)+offset)
      box(mat,front?u:c,y,front?c:u,front?w:d,h,front?d:w,bevel)
    }
    const span=b-a,mid=(b+a)/2
    block('eaves',mid,.172,.34,span,.194)
    for(let j=0;j<2;j++){
      const n=Math.ceil(span/.62)
      for(let i=0;i<n;i++){
        const lo=a+span*Math.max(0,i-(j?.4:0))/n,hi=a+span*(i+1===n?1:(i+1-(j?.4:0))/n)
        block('masonry',(lo+hi)/2,.087+j*.168,.174,hi-lo-.007,.258,r()*.008,.019)
      }
    }
    block('coping',mid,.367,.09,span+.016,.282,0,.012)
    block('structural',mid,.469,.121,span,.208)
    const n=Math.round(span/.17)
    const low=window?1.054:2.383
    block('eaves',mid,(low+.518)/2,low-.518,span,.047,-.034)
    for(let i=0;i<n;i++){
      const u=a+(i+.5)*span/n
      block(wood(),u,(low+.518)/2,low-.518,span/n-.003,.089,.031+r()*.006)
      for(const y of [.57,low-.063])nail(front?u:sign*2.636,y,front?sign*1.936:u,sign,side,.011)
    }
    if(window){
      block('structural',mid,1.076,.103,span,.238)
      block('oxide',mid,1.136,.032,span,.259)
      for(const u of [a+.044,b-.044])block('structural',u,1.74,1.25,.086,.165)
      if(span>2.2)block('heart',mid,1.74,1.25,.111,.156)
    }else{
      block('heart',mid,.638,.065,span,.059,.086)
      block('heart',mid,2.214,.065,span,.059,.086)
    }
    block('structural',mid,2.378,.189,span+.035,.228)
  }
  for(const s of [-1,1]){
    for(const z of [-1.858,1.858]){
      box('masonry',s*2.559,.207,z,.28,.414,.28,.016)
      box('structural',s*2.559,1.437,z,.24,2.16,.24)
      for(const y of [.454,2.238]){
        box('iron',s*2.559,y,z,.259,.097,.259,.004)
        nail(s*2.559,y,z+Math.sign(z)*.13,Math.sign(z),'z',.021,'brass')
      }
    }
    course('z',s<0?-2.45:.985,s<0?-.985:2.45,-1)
    course('z',s<0?-2.45:.093,s<0?-.093:2.45,1,true)
    course('x',-1.752,1.752,s,true)
    box('structural',.956*s,1.244,-1.859,.209,2.488,.247)
    box('iron',.956*s,.143,-1.859,.228,.286,.26)
    box('oxide',1.045*s,1.321,-1.989,.042,2.33,.034,.003)
    for(const y of [.23,.52,2.15,2.32])nail(.951*s,y,-1.987,-1,'z',.021,'brass')
    box('heart',2.564*s,2.516,0,.229,.141,5.08)
  }
  box('structural',0,1.251,1.854,.21,2.502,.235)
  box('structural',0,2.374,-1.86,2.137,.209,.266)
  for(const s of [-1,1]){
    for(let k=-15;k<=15;k++){
      const x=k*.16,h=.965-Math.abs(x)*.37
      // Small rebate between courses keeps neighbouring plank edges
      // distinct and leaves no daylight through the gable.
      box(wood(),x,2.468+h/2,s*(1.858+(k%2?.003:0)),.162,h,.109,.004)
    }
    // Keep the ends under the soffit, including the uphill corner of
    // the painted flashing. The roof falls 373 mm per metre of run.
    box('eaves',0,2.479,s*1.858,5.48,.129,.277)
    box('structural',0,2.508,s*2.33,5.29,.137,.188)
    box('oxide',0,2.582,s*2.429,5.10,.047,.036,.004)
    for(const d of [-1,1]){
      box('structural',d*.761,2.792,s*2.34,1.484,.087,.12,.005,d*.364)
      box('timber',d*2.194,2.128,s*2.019,1.064,.132,.138,.008,d*-.698)
      for(const t of [-1,1])nail(d*(2.194+t*.327),2.128-t*.274,s*2.097,s,'z',.021,'brass')
    }
  }
  box('structural',0,3.319,0,.18,.221,5.385)
  for(const s of [-1,1]){
    const tilt=-s*Math.atan(.373),slope=Math.hypot(3.117,1.163)
    for(let i=-5;i<=5;i++)
      box('structural',s*1.518,2.852,i*.501,slope,.147,.117,.009,tilt)
    box('eaves',s*1.558,2.95,0,slope,.106,5.353,.005,tilt)
    box('roof',s*1.558,3.02,0,slope+.013,.055,5.414,.004,tilt)
    for(let i=-7;i<=7;i++)
      box('seam',s*1.56,3.066,i*.38,slope+.033,.055,.024,.004,tilt)
    box('seam',s*3.13,2.414,0,.041,.125,5.426,.005)
    for(const z of [-2.661,2.661]){
      box('structural',s*1.548,2.875,z,slope+.043,.16,.135,.009,tilt)
      box('oxide',s*1.54,2.853,z+Math.sign(z)*.071,slope+.033,.057,.024,.004,tilt)
    }
  }
  box('seam',0,3.629,0,.153,.102,5.487,.02)
  // diamond trail marker with inset enamel ridge
  box('brass',0,2.828,-2.445,.458,.458,.044,.008,Math.PI/4)
  box('oxide',0,2.828,-2.471,.408,.408,.028,.009,Math.PI/4)
  for(const s of [-1,1])box('brass',s*.074,2.83,-2.49,.222,.031,.023,.003,-s*.85)
  box('brass',0,2.784,-2.49,.024,.15,.022,.004)
  saveJSON(join(root,'shelter.json'),{label:'Ridge shelter',front:'-z',closed:true,inspect:[
    {name:'Door jamb',point:[.95,.36,-1.89],eye:[.35,.61,-3.45],width:1.04},
    {name:'Enamel marker',point:[0,2.833,-2.445],eye:[.49,2.649,-3.38],width:.86},
    {name:'Eave joinery',point:[2.21,2.2,-2.036],eye:[2.75,1.42,-3.16],width:1.31}
  ]})
  return save('shelter','refuge')
}

// Use the same wood, finish, grain direction and wayfinding mark as the
// shelter. The study puts the same three files beside both terrain recipes.
export function makeRails(root){
  const post=workshop(root,['timber','iron','brass','oxide'])
  post.box('timber',0,.675,0,.171,1.35,.17,.011)
  post.box('iron',0,1.332,0,.192,.053,.192,.006)
  post.box('oxide',0,1.303,0,.177,.024,.177,.003)
  post.box('iron',0,.183,0,.181,.085,.181,.004)
  for(const z of [-1,1])post.nail(0,1.209,z*.084,z,'z',.016,'brass')
  post.save('post')

  const rail=workshop(root,['heart','iron'])
  rail.box('heart',0,.062,0,2,.124,.082,.009)
  for(const s of [-1,1]){
    rail.box('iron',s*.851,.062,0,.049,.131,.091,.004)
    for(const z of [-1,1])rail.nail(s*.851,.062,z*.044,z,'z',.012)
  }
  rail.save('rail')

  const marker=workshop(root,['structural','oxide','brass','iron'])
  marker.box('structural',0,.93,0,.163,1.86,.152,.012)
  marker.box('iron',0,1.853,0,.185,.054,.179,.006)
  for(const s of [-1,1]){
    marker.box('brass',0,1.516,s*.094,.387,.387,.051,.011,Math.PI/4)
    marker.box('oxide',0,1.516,s*.126,.353,.353,.028,.007,Math.PI/4)
    for(const a of [-1,1])marker.box('brass',a*.063,1.529,s*.146,.19,.031,.023,.004,-a*.85)
    marker.box('brass',0,1.487,s*.145,.023,.134,.021,.004)
    for(const y of [1.328,1.705])marker.nail(0,y,s*.14,s,'z',.011,'iron')
  }
  marker.save('marker')
}

// Two game-side modules share the shelter's stone. The generator only
// sees their GLBs. Lay the blocks in staggered courses with individual
// dressed edges, a recessed core and projecting coping stones.
export async function makeWalls(root,kit,count=10){
  await sharp(join(kit,'gneiss.normal.jpg')).resize(256,256).png().toFile(join(root,'gneiss.normal.png'))
  for(const [name,seed] of [['panel',58],['returns',106],['bond',311],['pier',9],['gatepost',58]]){
    const pier=name==='pier'||name==='gatepost'
    const palette=['grout','schist','shale','silt','granite','slate']
    const {box,add,paint,r,save}=workshop(root,palette,seed)
    const tones=[[.19,.175,.162],[.45,.441,.397],[.38,.418,.412],[.56,.482,.398],[.56,.574,.547],[.32,.365,.36]]
    for(let i=0;i<tones.length;i++)paint(palette[i],'gneiss',tones[i])
    const w=pier?.44:2.2,step=.27,h=step*count
    box('grout',0,h/2,0,w,h,pier?.44:.26,0)
    function stone(mat,x,y,w,height,d,b){
      const g=new RoundedBoxGeometry(w,height,d,1,b)
      const {position:p,normal:n}=g.attributes
      const gradient=new Matrix3(),direction=new Vector3()
      const shift=r()*6.28
      for(let i=0;i<p.count;i++){
        const u=p.getX(i),v=p.getY(i),z=p.getZ(i)
        const a=v*13+z*9+shift,b=u*11+z*7+shift,c=u*6+v*11-shift
        p.setXYZ(i,u+.011*Math.sin(a),v+.009*Math.sin(b),z+.012*Math.sin(c))
        // The inverse transpose follows the cut without splitting the
        // bevel into flat triangles or smoothing over the UV seams.
        const dx=.011*Math.cos(a),dy=.009*Math.cos(b),dz=.012*Math.cos(c)
        gradient.set(1,13*dx,9*dx,11*dy,1,7*dy,6*dz,11*dz,1).invert().transpose()
        direction.fromBufferAttribute(n,i).applyNormalMatrix(gradient)
        n.setXYZ(i,direction.x,direction.y,direction.z)
      }
      add(mat,g,[x,y,0],null,0)
    }
    for(let j=0;j<count;j++){
      const n=pier?1:3+((j+seed)%3)
      let a=-w/2
      for(let i=0;i<n;i++){
        const b=i===n-1?w/2:w*((i+1)/n-.5)+(r()-.5)*.24
        const mat=palette[1+Math.floor(r()*5)]
        // Keep the entire first course above the level bearing face.
        stone(mat,(a+b)/2,(j+.51)*step+(j===0?.004:0),b-a-.012,step-.011,pier?.472:.31+.05*r(),.021+.019*r())
        a=b
      }
    }
    const n=pier?1:name==='bond'?4:3
    for(let i=0;i<n;i++)box(i===1?'schist':'granite',w*((i+.5)/n-.5),h+.078,0,
      pier?.548:w/n-.011,.17,pier?.548:.407,.017)
    save(name)
  }
}
