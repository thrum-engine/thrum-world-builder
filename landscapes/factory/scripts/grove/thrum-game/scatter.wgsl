// The forward lighting and material entry come from Thrum. These small
// objects supply their own support-plane transform and the matching motion.
struct ScatterFrame {
    eye_time: vec4<f32>,
    last_time: vec4<f32>,
    wind: vec4<f32>,
}
@group(3) @binding(8) var<uniform> close_frame: ScatterFrame;

struct ScatterVertex {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(6) margin: vec2<f32>,
    @location(3) root: vec4<f32>,
    @location(4) support: vec4<f32>,
    @location(5) shape: vec4<f32>,
}

fn scatter_fade(root: vec4<f32>, eye: vec3<f32>) -> f32 {
    // Let the smallest particles recede first. Retreat into their support
    // surface to avoid a band of discrete disappearances at a cell edge.
    let far = min(11.45,3.8+root.w*86.);
    return 1.-smoothstep(.64*far,far,distance(root.xyz,eye));
}

// One front passes through neighbouring clumps. Local flutter rides it
// without pulling the planted ends across their support points.
fn reed_motion(root:vec4<f32>,tip:f32,phase:f32,time:f32,wind:vec2<f32>)->vec3<f32>{
    let wave=dot(root.xz,vec2(.73,.42))-time*2.37;
    let ripple=phase*6.28+root.x*4.129-root.z*3.59+time*5.08;
    let crosswind=vec2(-wind.y,wind.x);
    let response=(.061+.057*sin(wave))*wind+.037*sin(ripple)*crosswind;
    let offset=tip*(.08+.92*tip)*root.w*response;
    let limited=offset*min(1.,.47*root.w/max(length(offset),.00001));
    return vec3(limited.x,-.14*length(limited),limited.y);
}

// The wake-up radius varies continuously across both tillers and blades.
// Each tier is degenerate before its draw retires (3.19, 5.96, 9.65 m).
fn blade_fade(radius:f32,slot:f32,phase:f32,d:f32)->f32{
    let reach=min(9.63,3.8+radius*36.);
    let band=select(select(reach,5.93,slot>=4.),3.16,slot>=8.);
    let limit=min(reach,band)*(.81+.19*phase);
    let start=mix(.56,.73,fract(phase*6.37+.14));
    return 1.-smoothstep(start*limit,limit,d);
}
fn close_grass(input: ScatterVertex) -> VertexOutput {
    let a=input.support.xy;
    let rotation=mat2x2(a,vec2(-a.y,a.x));
    let g=input.support.zw;
    let u=input.uv.y;
    let slot=floor(input.uv.x);
    let wave=fract(input.shape.w*13.97+slot*.3471+input.shape.x*7.53);
    let stretch=.612+.337*input.shape.x+wave*.41;
    let y=input.position.y*stretch;
    let tilt=rotation*(input.normal.xz-.11*input.normal.y*g);
    let skew=(input.shape.w-.5)*vec2(.31,-.39)*u*u+vec2(.14,-.098)*(wave-.5)*u;
    let spread=.816+.495*input.shape.y;
    let offset=rotation*(spread*input.position.xz+skew);
    let edge=rotation*(spread*input.margin);
    let width=input.root.w*vec3(edge.x,dot(g,edge)*(.87-.64*u),edge.y);
    let rest=input.root.w*vec3(offset.x,y+dot(g,offset)*(.87-.64*u),offset.y);
    let tip=u*u;
    let phase=input.shape.w+input.position.x*.32;
    let bend=reed_motion(input.root,u,phase,close_frame.eye_time.w,close_frame.wind.xy);
    let old=reed_motion(input.root,u,phase,close_frame.last_time.w,close_frame.wind.zw);
    let k=blade_fade(input.root.w,slot,wave,distance(input.root.xyz,close_frame.eye_time.xyz));
    let last=blade_fade(input.root.w,slot,wave,distance(input.root.xyz,close_frame.last_time.xyz));
    // Fold both edges onto their common wind-blown centreline. The tip,
    // midrib, height and planted ends no longer travel as the viewer moves.
    // As the finer blades leave the clump, the remaining ribbons
    // represent neighbouring blades too. Preserve their planted ends
    // and the existing zero-width limit at every draw boundary.
    let margin=width*smoothstep(0.,.39,u);
    let far_mix=select(.73,1.91,slot<4.)*(1.-.41*smoothstep(.15,.43,input.root.w));
    let now=far_mix*smoothstep(1.47,5.87,distance(input.root.xyz,close_frame.eye_time.xyz));
    let then=far_mix*smoothstep(1.47,5.87,distance(input.root.xyz,close_frame.last_time.xyz));
    let world=vec4(input.root.xyz+rest+bend+k*(width+now*margin),1.);
    let prior=vec4(input.root.xyz+rest+old+last*(width+then*margin),1.);
    var output:VertexOutput;
    output.position=view.view_proj*world;
    let through=tilt-1.6*tip*bend.xz/max(input.root.w,.001);
    // These paper-thin ribbons receive light on both sides, including
    // below the bend. The opaque scene contribution assumes a valid
    // visible shading normal and normally only corrects front faces.
    // Keep the smooth blade tangent and move grazing normals into the
    // visible hemisphere. Do this before interpolation on every strip.
    let blade=normalize(vec3(through.x,input.normal.y,through.y));
    let sight=view.camera_xyz_time.xyz-world.xyz;
    let outward=sight*inverseSqrt(max(dot(sight,sight),1.e-10));
    output.normal=normalize(blade+outward*max(.092-dot(blade,outward),0.));
    output.world_position=world.xyz;
    output.current_clip=view.unjittered_view_proj*world;
    output.clip_delta=view.previous_view_proj*prior-output.current_clip;
    output.history_valid=select(0u,1u,last>.001 && close_frame.last_time.w>=0.);
    let original=round(input.shape.z*255.);
    let first=select(12.,18.,original>=18.);
    let colorShift=select(select(0.,-1.,wave<.25),1.,wave>.81);
    output.material=u32(clamp(original+colorShift,first,first+5.));
    output.uv=vec2(fract(input.uv.x),input.uv.y);
    // SCATTER_TANGENT
    return output;
}

// Preserve the four terrain samples of every fallen blade. Its width
// goes to zero before the containing run retires. Both motion samples
// follow the same curve along the ground.
fn strand_fade(p: vec4<f32>,eye:vec3<f32>,bend:f32)->f32{
    let reach=min(5.85,3.54+p.w*48.+.48*bend);
    return 1.-smoothstep(.55*reach,reach,distance(p.xyz,eye));
}
fn close_needle(input:ScatterVertex)->VertexOutput{
    let t=input.position.x;
    let u=input.position.y*input.shape.x*.004;
    let n=u32(input.position.z);
    let angle=input.support.x*3.14159265;
    let forward=vec2(cos(angle),sin(angle));
    let side=vec2(-forward.y,forward.x);
    let rise=vec4(0.,input.support.yzw)*.125;
    let across=(input.shape.y-.5)*3.;
    let bend=(input.shape.w-.5)*.4;
    let offset=input.root.w*(t*forward+4.*t*(1.-t)*bend*side);
    let axis=vec3(offset.x,rise[n],offset.y);
    let width=u*vec3(side.x,across,side.y);
    let k=strand_fade(input.root,close_frame.eye_time.xyz,input.shape.w);
    let last=strand_fade(input.root,close_frame.last_time.xyz,input.shape.w);
    let rest=axis+k*width;
    let world=vec4(input.root.xyz+rest,1.);
    let prior=vec4(input.root.xyz+axis+last*width,1.);
    let along=rise.w/input.root.w;
    let slope=forward*along+side*(across+.24*(input.uv.x-.5));
    var output:VertexOutput;
    output.position=view.view_proj*world;
    output.normal=normalize(vec3(-slope.x,1.,-slope.y));
    output.world_position=world.xyz;
    output.current_clip=view.unjittered_view_proj*world;
    output.clip_delta=view.previous_view_proj*prior-output.current_clip;
    output.history_valid=select(0u,1u,last>.001 && close_frame.last_time.w>=0.);
    output.material=u32(round(input.shape.z*255.));
    output.uv=input.uv;
    // SCATTER_TANGENT
    return output;
}

@vertex fn close_surface(input: ScatterVertex) -> VertexOutput {
    if input.shape.z > .092 { return close_needle(input); }
    if input.shape.z > .045 { return close_grass(input); }
    let a=input.support.xy;
    let rotation=mat2x2(a,vec2(-a.y,a.x));
    let g=input.support.zw;
    let h=input.shape.x;
    let ratio=input.shape.y;
    let phase=input.shape.w-.5;
    let n=(input.normal-phase*input.normal.y*vec3(.32,0.,-.53))/vec3(1.,h,ratio);
    let tilt=rotation*n.xz-n.y*g;
    let anchor=input.root.xyz;
    let k=scatter_fade(input.root,close_frame.eye_time.xyz);
    let last=scatter_fade(input.root,close_frame.last_time.xyz);

    // All terms of the instance transform are linear in the attributes.
    // The projected UV, normal and position agree at every edge midpoint
    // when the two tessellations meet. Bend along the local outward normal
    // by the angular deficit, larger on worn corners than on broad faces.
    let slope=vec2(.32,-.53)*phase;
    let lift=h*(input.position.y+dot(input.position.xz,slope));
    let offset=rotation*((input.position.xz+phase*input.margin)*vec2(1.,ratio)+vec2(.31,-.23)*lift*phase);
    let centre=input.root.w*vec3(offset.x,lift+dot(offset,g),offset.y);
    let turn_out=clamp(.99998-dot(input.normal,input.normal),0.,.54)*.425;
    let bulge=input.normal*(turn_out*input.root.w);
    let rise=h*(bulge.y+dot(bulge.xz,slope));
    let spread=rotation*(bulge.xz*vec2(1.,ratio)+vec2(.31,-.23)*rise*phase);
    let delta=vec3(spread.x,rise+dot(spread,g),spread.y);
    let limit=min(3.2,input.root.w*27.);
    let blend=1.-smoothstep(vec2(.42*limit),vec2(limit),vec2(distance(anchor,close_frame.eye_time.xyz),
                                                  distance(anchor,close_frame.last_time.xyz)));
    let rest=centre+delta*blend.x;
    let world=vec4(anchor+k*rest,1.);
    let prior=vec4(anchor+last*(centre+delta*blend.y),1.);
    var output: VertexOutput;
    output.position=view.view_proj*world;
    // Thrum normalises after interpolation. Preserve the edge weights.
    output.normal=vec3(tilt.x,n.y,tilt.y);
    output.world_position=world.xyz;
    output.current_clip=view.unjittered_view_proj*world;
    output.clip_delta=view.previous_view_proj*prior-output.current_clip;
    output.history_valid=select(0u,1u,last>.001 && close_frame.last_time.w>=0.);
    output.material=u32(round(input.shape.z*255.));
    // Vary the chart and its rotation independently of shape. The
    // support point stays in the same patch through every level.
    let swatch = floor(fract(input.shape.w*5.73+.28)*4.);
    let turn = input.shape.w*72.113;
    let axis = vec2(cos(turn),sin(turn));
    let local = mat2x2(axis,vec2(-axis.y,axis.x))*input.uv;
    output.uv = .5*(local+.5+vec2(swatch%2.,floor(swatch*.5)));
    // SCATTER_TANGENT
    return output;
}
