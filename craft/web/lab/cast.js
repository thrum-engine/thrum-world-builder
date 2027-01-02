// The studio gives each generation a version. The name before it can have any number of hyphens.
const version=id=>+(id.match(/-v(\d+)$/)?.[1]??0)
export const family=id=>id.replace(/-v\d+$/,'')

export function selectActor(people,id){
  if(id){
    const choices=people.filter(p=>p.id===id||p.aliases?.includes(id))
    return choices.length===1?choices[0]:undefined
  }
  const first=people.find(p=>p.featured)??people.find(p=>version(p.id))??people[0]
  if(!first||first.featured)return first
  return people.filter(p=>family(p.id)===family(first.id)).sort((a,b)=>version(b.id)-version(a.id))[0]
}

export function displayName(person){
  return person.displayName||person.name?.replace(/\s+v\d+$/i,'')||family(person.id).replaceAll('-',' ')
}

export function requireActor(people,id){
  const actor=selectActor(people,id)
  if(!actor)throw Error(id?'No published character for '+id:'No published characters')
  return actor
}

// Calibration scripts can compare a newer, installed export while the
// approved version remains the only menu choice in the explorers.
// Old bookmarks, unrelated families and unknown ids keep the usual rules.
export function calibrationCast(people,id){
  const current=id&&selectActor(people,id)
  if(!current||family(id)!==family(current.id)||version(id)<=version(current.id))return people
  return people.map(p=>p===current?{id,name:id}:p)
}
