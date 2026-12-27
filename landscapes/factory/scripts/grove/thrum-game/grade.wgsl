// The incident meter stores approximately one quarter of exposed
// radiance in the ordinary daylight range. The pivot belongs to this
// scene-referred look. No view position or image coordinates enter it.
struct Balance {
    dark: vec4<f32>,
    medium: vec4<f32>,
    bright: vec4<f32>
}
@group(2) @binding(0) var<uniform> look: Balance;
@group(1) @binding(2) var hdr: texture_2d<f32>;
@group(1) @binding(3) var graded: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8,8,1)
fn grade(@builtin(global_invocation_id) p: vec3<u32>){
    let xy=p.xy;
    if any(xy>=textureDimensions(graded)) { return; }
    let raw = textureLoad(hdr,xy,0);
    let rgb = max(raw.rgb,vec3(0.));
    let y = dot(rgb,vec3(.2126,.7152,.0722));
    let contrast = pow(clamp(y/.030, .03125, 16.), look.dark.w);
    let shadows = mix(look.dark.rgb,look.medium.rgb,smoothstep(.004,.032,y));
    let response = mix(shadows,look.bright.rgb,smoothstep(.029,.183,y));
    // Protect highly saturated leaves, fire and glints from clipping
    // one channel long before the engine's highlight roll-off.
    let hi=max(rgb.r,max(rgb.g,rgb.b));
    let lo=min(rgb.r,min(rgb.g,rgb.b));
    let chroma=(hi-lo)/max(.0001,hi);
    let sat=look.medium.w-max(0.,look.medium.w-1.)*.87*smoothstep(.34,.89,chroma);
    let colour = response*max(vec3(0.),vec3(y)+sat*(rgb-vec3(y)));
    let peak = max(colour.r,max(colour.g,colour.b))*contrast;
    let roll = mix(1.,.55,look.bright.w*smoothstep(.071,.49,peak));
    let result = min(vec3(65504.),colour*(contrast*roll));
    textureStore(graded,xy,vec4(result,raw.a));
}
