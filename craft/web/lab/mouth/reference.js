// By default the local viewer reads the cropped regions exported by
// mouth_fit. An explicit development root still supports old studies.
export async function mouthViews(actor,root){
  if(!actor||actor==='.'||actor==='..'||/[\\/]/.test(actor))throw new Error('Invalid comparison actor')
  const crop=root==null
  const base=crop?`/.local-reference/${encodeURIComponent(actor)}/mouth/`:root
  const file=crop?'views.json':`workspace/studies/mouth/real/${encodeURIComponent(actor)}/views.json`
  const res=await fetch(base+file,{cache:'no-cache'})
  if(!res.ok||!res.headers.get('content-type')?.includes('json'))throw new Error('Run mouth_fit to prepare local mouth comparisons for '+actor)
  return (await res.json()).map(v=>{
    if(crop&&!/^[a-f0-9]{64}\.png$/.test(v.picture))throw new Error('Unexpected mouth crop filename')
    return {...v,picture:base+v.picture,sourceCorner:crop?[0,0]:v.corner}
  })
}
