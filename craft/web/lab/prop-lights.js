// The two optional KHR_animation_pointer paths written by Fabrication.
// Standard node tracks remain the responsibility of GLTFLoader and AnimationMixer.
// Use the absolute clip time for both. Repeated scrubs should be history independent.
import { DiscreteInterpolant, LinearInterpolant } from 'three'

const intensity = /^\/extensions\/KHR_lights_punctual\/lights\/(\d+)\/intensity$/
const emission = /^\/materials\/(\d+)\/emissiveFactor$/

export async function lightTracks(asset, clipIndex=0, intensityScale=1) {
  const { parser, scene } = asset
  const { animations, nodes } = parser.json
  const clip = animations?.[clipIndex]
  const tracks = []
  for (const { target, sampler } of clip?.channels ?? []) {
    const path = target.extensions?.KHR_animation_pointer?.pointer
    if (!path) continue
    const light = intensity.exec(path)
    const material = emission.exec(path)
    if (!light && !material) continue
    const def = clip.samplers[sampler]
    if (def.interpolation && !['LINEAR','STEP'].includes(def.interpolation)) {
      throw new Error('Unsupported lighting interpolation ' + def.interpolation)
    }
    const [times, values] = await Promise.all([def.input, def.output].map(i=>parser.getDependency('accessor',i)))
    if (times.itemSize !== 1 || times.count !== values.count || values.itemSize !== (light ? 1 : 3)
        || times.isInterleavedBufferAttribute || values.isInterleavedBufferAttribute || values.normalized) {
      throw new Error('Expected contiguous floating point lighting keys at ' + path)
    }
    const Interpolant = def.interpolation === 'STEP' ? DiscreteInterpolant : LinearInterpolant
    const curve = new Interpolant(times.array, values.array, values.itemSize)
    const apply = new Set()
    if (light) {
      // Multiple nodes may refer to a single light definition. Drive every instance.
      for (let i=0; i<nodes.length; i++) {
        if (nodes[i].extensions?.KHR_lights_punctual?.light !== Number(light[1])) continue
        const node = await parser.getDependency('node',i)
        if (node.isLight) apply.add(node)
        else for (const child of node.children) if (child.isLight) apply.add(child)
      }
    } else {
      // A geometry can force a clone of the glTF material in GLTFLoader.
      // Resolve associations on the actual drawn meshes, including those clones.
      scene.traverse(o=>{
        if (!o.material) return
        for (const m of [o.material].flat()) {
          if (m.emissive && parser.associations.get(m)?.materials===Number(material[1])) apply.add(m)
        }
      })
    }
    if (!apply.size) throw new Error('No visible target for ' + path)
    tracks.push(t=>{
      const v = curve.evaluate(t)
      for (const obj of apply) {
        if (light) obj.intensity = v[0] * intensityScale
        else obj.emissive.fromArray(v)
      }
    })
  }
  return { count: tracks.length, at(t) { for (const f of tracks) f(t) } }
}
