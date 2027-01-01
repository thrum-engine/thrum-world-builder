// Direct crank capstan. One bearing axis controls the drum, handgrip
// and ratchet. The deck mount stays static in its own local frame.
import {LatheGeometry,Vector2} from 'three'
import {arr,TAU} from '../math.mjs'
import {assembly,both} from './assembly.mjs'

const bearing=.56,crank=.24,cableRadius=.147,teeth=36
const axis=[1,0,0],pivot=[0,bearing,0],grip=[.537,0,crank]

function mount({box,bar,rod,ring,add},lod){
  function bush(name,a,b,r){
    const [u,v]=[a,b].sort((a,b)=>a-b)
    const path=[[.046,u],[r,u],[r,v],[.046,v],[.046,u]].map(p=>new Vector2(...p))
    add(name,new LatheGeometry(path,lod?16:28),[0,bearing,0],[0,0,-Math.PI/2])
  }
  for(const s of both){
    const x=s*.299
    // Paired mounting rails and cast cheek plates with an open centre.
    box('iron',[0,.023,s*.255],[.92,.046,.13],.005)
    box('enamel',[x,.073,0],[.111,.077,.589],.012)
    box('enamel',[x,.231,0],[.066,.054,.352],.015)
    for(const d of both){
      rod('iron',[s*.407,.04,d*.255],[s*.407,.068,d*.255],.029,6)
      rod('steel',[s*.407,.062,d*.255],[s*.407,.077,d*.255],.016,6)
      bar('enamel',[x,.074,d*.229],[x,bearing-.074,d*.07],.072,.106,.017)
      bar('enamel',[s*.327,.074,d*.199],[s*.327,bearing-.075,d*.041],.031,.055,.009)
      if(lod<2){
        rod('brass',[x,.219,d*.143],[x+s*.051,.219,d*.143],.018,6)
        rod('steel',[x,.083,d*.25],[x,.13,d*.25],.019,8)
      }
    }
    bush('enamel',s*.25,s*.346,.115)
    bush('brass',s*.334,s*.361,.079)
    ring('iron',[s*.34,bearing,0],.105,.011,[0,Math.PI/2,0],lod?16:24)
    // Oil cups on each stationary bearing block.
    rod('brass',[x,bearing+.105,0],[x,bearing+.153,0],.012,8)
    rod('brass',[x,bearing+.136,0],[x,bearing+.17,0],.021,12,.028)
    rod('iron',[x,bearing+.165,0],[x,bearing+.177,0],.03,12)
  }
  rod('steel',[-.327,.153,.187],[.327,.153,.187],.02)
  rod('iron',[-.193,.153,.187],[.193,.153,.187],.041)
  // Pawl is latched open, clear of the teeth during the travel probe.
  rod('iron',[-.412,.231,-.158],[-.302,.231,-.158],.033,12)
  bar('red',[-.39,.19,-.261],[-.39,.268,-.048],.043,.034,.008)
  rod('brass',[-.423,.231,-.158],[-.406,.231,-.158],.022,8)
}

function moving({box,rod,ring,bar,bulb,rope},lod){
  const n=lod?20:36
  rod('steel',[-.449,0,0],[.446,0,0],.043,n)
  rod('iron',[-.222,0,0],[.222,0,0],.134,n)
  for(const s of both){
    rod('iron',[s*.213,0,0],[s*.236,0,0],.206,n)
    ring('enamel',[s*.222,0,0],.204,.014,[0,Math.PI/2,0],n)
    rod('brass',[s*.219,0,0],[s*.245,0,0],.095,n,.077)
  }
  // A continuous lay with both ends tucked inside the drum.
  const turns=11,count=turns*(lod?12:20)
  const line=arr(count+1,i=>{
    const u=i/count,t=turns*TAU*u
    return [.401*(u-.5),cableRadius*Math.sin(t),cableRadius*Math.cos(t)]
  })
  if(lod===2)rod('tow',[-.218,0,0],[.218,0,0],.16,n)
  else rope('tow',[[-.208,-.06,.104],...line,[.208,.06,.104]],.017,count+2,lod?5:7)
  // Open spokes behind a broad ratchet wheel. Keep the tooth count
  // independent of tessellation for matching angular registration.
  const x=-.391
  rod('enamel',[-.37,0,0],[-.417,0,0],.079,n)
  rod('brass',[-.412,0,0],[-.438,0,0],.058,8)
  ring('iron',[x,0,0],.227,.021,[0,Math.PI/2,0],teeth)
  for(let i=0;i<teeth;i++){
    const t=i*TAU/teeth,y=Math.cos(t),z=Math.sin(t)
    if(!(i%6))bar('enamel',[x,y*.062,z*.062],[x,y*.229,z*.229],.031,.032)
    box('steel',[x,.253*y,.253*z],[.037,.033,.024],0,[t+.16,0,0])
  }
  // A long polished wooden handgrip sits proud of the bearing housing.
  bar('iron',[.403,0,-.076],[.403,0,crank+.021],.049,.057,.011)
  rod('enamel',[.381,0,0],[.426,0,0],.065,n)
  rod('brass',[.424,0,0],[.452,0,0],.053,6)
  rod('steel',[.366,0,crank],[.636,0,crank],.022)
  bulb('oak',grip,[.178,.067,.067],null,lod?10:20)
  for(const u of [.458,.62])rod('brass',[u-.009,0,crank],[u+.009,0,crank],.03)
}

export function dockWinch(root,options){
  const id='dock-winch',stand=assembly(root,options),rotor=assembly(root,options)
  const sockets={drum:pivot,'bearing-left':[-.299,bearing,0],'bearing-right':[.299,bearing,0],
    handle:[grip[0],bearing,crank],fairlead:[0,.194,.187]}
  mount(stand,options.lod)
  stand.save(id,sockets)
  moving(rotor,options.lod)
  rotor.save('rotor',{bearing:[0,0,0],handle:grip})
  const joint={id:'crank',type:'revolute',socket:'drum',axis,limits:null,handle:grip,maxSpeed:2.8}
  return {id,label:'Quay hand winch',kind:'mechanism',
    semantics:{type:'winch',body:id+'.glb',forward:'-Z',sockets,
      parts:[{model:'rotor.glb',socket:'drum',rotation:[0,0,0,1],axis,joint:'crank'}],joints:[joint],
      footprint:[[-.46,-.32],[-.46,.32],[.46,.32],[.46,-.32]],
      physics:{mount:'fixed',massKg:93,gearRatio:1,crankRadius:crank,drumRadius:cableRadius,teeth}},
    views:[
      [[1.63,1.065,1.837],[.081,.373,.006],1.449],[[-1.72,.884,1.44],[.055,.415,0],1.538],
      [[.485,2.139,-.722],[.066,.411,0],1.574],[[-1.35,.67,-.148],[-.38,.527,0],.712],
      [[1.026,.948,.64],[.383,.519,.16],.555],[[.091,1.197,.76],[0,.567,.013],.673]]}
}
