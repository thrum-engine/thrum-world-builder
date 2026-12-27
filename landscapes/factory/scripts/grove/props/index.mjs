// Game-independent plans. These camera points are in the placement frame,
// in metres. Loading the catalogue never imports a game's generators.
const board=(label,tone,seed)=>({
  label,tone,seed,tags:['tread','walkway','bridge','boardwalk','trail'],
  distances:[9,25],front:'+x',
  inspect:[
    {name:'Spike heads',point:[.02,.083,-.64],eye:[.27,.46,-.84],width:.36},
    {name:'Saw cut',point:[0,.043,.879],eye:[.135,.121,1.29],width:.34},
    {name:'Wear edge',point:[-.156,.08,.2],eye:[-.39,.14,.27],width:.3}
  ]
})

export const trailProps={
  waymark:{
    label:'Ridge waymark',tags:['trail','arrow','direction','sign','marker'],
    distances:[12,32],front:'+z',
    inspect:[
      {name:'Route face',point:[0,1.516,.134],eye:[.28,1.64,.86],width:.55},
      {name:'Rain cap',point:[0,1.842,0],eye:[-.3,2.1,-.38],width:.35},
      {name:'Footing',point:[0,.17,0],eye:[-.31,.27,.39],width:.32}
    ]
  },
  'trail-post':{
    label:'Guard post',tags:['trail','fence','guard','rail','upright'],
    distances:[11,27],front:'+z',
    inspect:[
      {name:'Cap',point:[0,1.31,0],eye:[.21,1.54,.38],width:.32},
      {name:'Through bolt',point:[0,1.21,.085],eye:[-.16,1.18,.38],width:.17},
      {name:'Heel strap',point:[0,.18,0],eye:[.35,.14,-.38],width:.27}
    ]
  },
  'trail-rail':{
    label:'Clamped handrail',tags:['trail','fence','guard','span'],
    distances:[11,27],front:'+z',
    inspect:[
      {name:'Strap and peg',point:[.85,.066,.044],eye:[.97,.124,.36],width:.2},
      {name:'Saw cut',point:[-.99,.062,0],eye:[-1.23,.158,.085],width:.18},
      {name:'Grip',point:[.16,.122,.03],eye:[.31,.24,.31],width:.36}
    ]
  },
  'trail-pile':{
    label:'Bridge timber',tags:['trail','beam','walkway','pile','brace','stringer','boardwalk'],
    distances:[12,37],front:'+z',
    inspect:[
      {name:'End grain',point:[0,3.2,0],eye:[.143,3.66,.25],width:.27},
      {name:'Chamfer',point:[-.076,2.12,.076],eye:[-.4,2.01,.31],width:.18},
      {name:'Bearing face',point:[0,0,0],eye:[.3,-.24,-.31],width:.31}
    ]
  },
  'trail-board':board('Bridge tread','timber',17413),
  'trail-board-dark':board('Bridge tread, heartwood','heart',34826),
  'trail-board-pale':board('Bridge tread, bleached','pale',52239),
  waylamp:{
    label:'Ridge waylamp',tags:['trail','lantern','lighting','copper','post'],
    distances:[13,34],front:'+z',
    inspect:[
      {name:'Lens and stays',point:[0,1.997,0],eye:[.35,1.91,-.76],width:.82},
      {name:'Enamel badge',point:[0,1.242,-.097],eye:[-.24,1.33,-.74],width:.49},
      {name:'Cast boot',point:[0,.168,0],eye:[.43,.44,-.64],width:.42}
    ]
  }
}

export function propPlan(id,name=id){
  const {label,front,distances,inspect}=trailProps[id]
  const lods=distances.map((distance,i)=>({id:name+['-mid','-far'][i],distance}))
  return {label,closed:true,front,lods,inspect}
}

export function propList(){
  return Object.entries(trailProps).map(([id,{label,tags,distances,front}])=>({
    id,label,kind:'prop',tags,distances,front,source:'stock',command:'prop '+id}))
}
