// Preserve the measured quantities at the check that produced them.
// A library caller can catch a normal Error. Both launchers use its
// diagnostic verbatim, without reconstructing facts from the message.
export function issue(code,path,actual,limit,suggestion,extra={}){
  return {code,path,actual:actual??null,limit:limit??null,suggestion,...extra}
}
export function failure(message,first,...more){
  const error=new Error(message)
  error.diagnostic={...first,message,...(more.length?{more}:{})}
  return error
}
export function requireValue(ok,message,...args){
  if(!ok)throw failure(message,issue(...args))
}
const value=v=>['string','number','boolean'].includes(typeof v)?v:null
export function diagnostic(error,cmd='grove'){
  if(error?.diagnostic)return error.diagnostic
  const message=String(error?.message??error).slice(0,2000)
  const detail={message}
  if(String(error?.code).startsWith('ERR_PARSE_ARGS'))return issue('INVALID_ARGUMENT','argv',null,null,
    'Run describe command for valid forms and flags.',detail)
  if(['ENOENT','EACCES','EPERM','EISDIR','ENOTDIR','EEXIST','ENOSPC'].includes(error?.code)){
    const missing=error.code==='ENOENT'
    return issue(missing?'MISSING_FILE':'FILE_ACCESS',error.path??cmd,error.code,null,
      missing?'Check the path and the selected game. Run doctor to see available tools.':
        'Check the destination, permissions and free space. Preserve existing game files.',detail)
  }
  const input=error?.code==='ERR_ASSERTION'||error instanceof SyntaxError
  return issue(input?'INVALID_INPUT':'COMMAND_FAILED',cmd,value(error?.actual),value(error?.expected),
    input?'Check the indicated input against describe schema and the command example.':
      'Check the message and run doctor to confirm the game and tools.',detail)
}

const routeAdvice={
  grade:'Lengthen the climb with a switchback or lower the elevation change.',
  footing:'Move the bend onto a gentler slope or widen the graded shoulder.',
  width:'Widen the path to at least twice the player radius.',
  depth:'Move the ford to shallower water or fit a walkway above the channel.',
  bounds:'Move the path inward so both player offsets fit inside the survey.'
}
export function routeIssue({code,path,actual,limit,at}){
  return issue('PATH_'+code.toUpperCase(),'paths/'+path,actual,limit,routeAdvice[code],
    {at,unit:['grade','footing'].includes(code)?'rise/run':'m'})
}
const budgetKeys={instances:'maxInstances',bytes:'maxPlacementKiB',shapes:'maxShapes',mesh:'meshMiB',blocks:'textureMiB',rgba8:'textureMiB'}
function budgetIssue({kind,id,actual,limit,cell,largest}){
  const key=budgetKeys[kind]
  const location=id!==undefined?'devices/'+id+'/'+key:key
  const advice=kind==='mesh'?'Reduce mesh detail, variant count or game prop cost.':
    id!==undefined?'Reduce atlas size or share materials. Inspect the largest textures.':
      'Thin the busiest cell or simplify the local placement and collision data.'
  return issue('BUDGET_'+kind.toUpperCase(),'grove.json#/delivery/'+location,actual,limit,advice,
    {unit:['instances','shapes'].includes(kind)?'count':'bytes',...(cell!=null?{cell}:{}),...(largest?{largest}:{})})
}
export function checkIssues(stats){
  const result=(stats.paths??[]).flatMap(p=>p.issues.map(routeIssue))
  result.push(...stats.settlement?.issues??[])
  for(const pad of stats.pads??[])if(pad.maxError>.001)result.push(issue('PAD_LEVEL','features/'+pad.id,
    pad.maxError,.001,'Check the pad elevation and any displacement over the graded footprint.',{unit:'m'}))
  for(const p of stats.waterProfiles??[])if(!p.wet)result.push(issue('WATER_DRY','features/'+p.id,
    false,true,'Lower the bed below the river stage or move the basin downhill.'))
  for(const row of stats.budget?.failures??[])result.push(budgetIssue(row))
  for(const [name,row] of Object.entries(stats.fits??{})){
    for(const k of ['exposed','suspended'])if(row[k])result.push(issue('CONTACT_'+k.toUpperCase(),
      'fits/'+name+'/'+k,row[k],0,'Inspect the worst support with footing. Check the asset base and ground fit.',{unit:'count'}))
  }
  for(const k of ['collisions','overLimit'])if(stats.stand?.[k])result.push(issue('STAND_CLEARANCE','stand/'+k,
    stats.stand[k],0,'Inspect the reported tree positions and adjust spacing or move the obstacle.',{unit:'count'}))
  return result
}
export function rejectChecks(stats,id,report){
  const [first,...more]=checkIssues(stats)
  throw failure('The game checks failed for '+id+'. See the report before packaging.',
    {...(first??issue('CHECK_FAILED',id,false,true,'Review the check report before delivery.')),report,world:id},...more)
}
