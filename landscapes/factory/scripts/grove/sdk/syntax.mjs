import assert from 'node:assert/strict'

export function word(name) {
  assert(typeof name==='string' && /^[a-z][a-z0-9]*(?:-[a-z0-9]+)*$/.test(name),'Invalid SDK name '+name)
  return name.replaceAll('-', '_')
}
export function symbol(name) {
  const value = word(name)
  assert(!/^(?:self|crate|super|mod|type|async|as|break|const|continue|else|enum|extern|false|fn|for|if|impl|in|let|loop|match|move|mut|pub|ref|return|static|struct|trait|true|unsafe|use|where|while|dyn|await|gen|try|yield)$/.test(value),'Reserved SDK name '+name)
  return value
}
export function decimal(value) {
  assert(Number.isFinite(Math.fround(value)) && Number.isFinite(value),'Expected a finite number')
  const s = String(Math.round(value * 1e6) / 1e6)
  return /[.e]/.test(s) ? s : s+'.0'
}
export function xyz(values) {
  assert(Array.isArray(values)&&values.length===3,'Expected XYZ coordinates')
  return values.map(decimal).join(', ')
}
export function pose(at,yaw=0) {
  return 'Transform3d::at('+xyz(at)+')'+(yaw ? '.turned_y(Angle::degrees('+decimal(yaw)+'))':'')
}
export function offset([x,y,z],yaw,[u,v,w]) {
  const a = yaw*Math.PI/180
  return [x+u*Math.cos(a)+w*Math.sin(a),y+v,z+w*Math.cos(a)-u*Math.sin(a)]
}
