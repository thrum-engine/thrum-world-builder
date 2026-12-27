shader_type spatial;
render_mode world_vertex_coords, cull_disabled, unshaded, fog_disabled, depth_draw_never;
uniform float fall;
uniform float phase_time;
uniform float alien;
uniform vec3 sun_axis;
uniform sampler2D drainage : filter_linear, repeat_disable;
uniform vec4 channel;
uniform sampler2D reflections : source_color, filter_linear, repeat_disable;
uniform sampler2D scene : hint_screen_texture, filter_linear, repeat_disable;
uniform sampler2D depth : hint_depth_texture, filter_nearest, repeat_disable;
varying vec3 p;
void vertex(){
    VERTEX.y=-fall*VERTEX.z;
    p=VERTEX;
}
float hash(vec2 p0) {
    vec3 a=fract(vec3(p0.xyx)*.1031);
    a+=dot(a,a.yzx+33.33);
    return fract((a.x+a.y)*a.z);
}
float noise2(vec2 p0){
    vec2 k=floor(p0),f=fract(p0);
    vec2 g=f*f*(3.-2.*f);
    return mix(mix(hash(k),hash(k+vec2(1.,0.)),g.x),mix(hash(k+vec2(0.,1.)),hash(k+vec2(1.)),g.x),g.y);
}
// Two phases of advected surface noise. Each fades before resetting, so
// adjacent velocities can bend waves around stones without long streaks.
float carried(vec2 st,vec2 speed,float phase){
    float a=fract(phase), b=fract(phase+.5);
    float gain=a*a*(3.-2.*a);
    float w=4.*gain*(1.-gain);
    return mix(noise2(st-speed*(b-.5)+vec2(7.23,1.31)),noise2(st-speed*(a-.5)),w);
}
float swell(vec2 st,float rush,vec2 flow){
    mat2 bend=mat2(vec2(.731,.682),vec2(-.682,.731));
    vec2 q=st*vec2(1.46,4.36);
    float t=phase_time;
    float a=noise2(q+vec2(.052,-.57)*t);
    float phase=t*.49;
    vec2 shift=2.04*flow;
    float b=carried(bend*q*1.73+vec2(.22,-.37)*t+a*.66,bend*(shift*vec2(2.53,7.54)),phase);
    float c=carried(q*vec2(4.37,3.54)+vec2(.21,-1.8)*t+vec2(b,a),shift*vec2(6.38,15.43),phase+.26);
    float d=noise2(bend*q*vec2(7.46,6.42)+vec2(.47,-3.9)*t+b);
    return a*.61+b*.35+c*.141+d*.056+rush*(c*.109+b*.3);
}
void fragment(){
    vec3 v=CAMERA_POSITION_WORLD-p;
    float meters=length(v);
    v=normalize(v);
    vec4 far_side=INV_PROJECTION_MATRIX*vec4(SCREEN_UV*2.-1.,texture(depth,SCREEN_UV).r,1.);
    float thickness=max(0.,length(far_side.xyz/far_side.w)-meters);
    float water_depth=thickness*max(0.,v.y);
    float shallow=1.-smoothstep(.06,.68,water_depth);
    vec2 flow=vec2(0.,.21);
    vec2 wake=vec2(0.);
    if(channel.z>0.){
        vec2 st=((p.xz-channel.xy)/channel.z+.5)/vec2(textureSize(drainage,0));
        vec4 field=texture(drainage,st);
        flow=(field.xy*255.-128.)*(channel.w/127.);
        wake=field.zw;
    }
    float strength=smoothstep(.06,.97,length(flow));
    float rush=.069+.34*smoothstep(.52,.81,noise2(p.xz*.117))+.102*shallow+.175*strength+.39*wake.x;
    float chop=(.18+1.09*rush)*(.65+.4*noise2(p.xz*.18));
    vec2 e=vec2(max(.013,meters*.00083),0.);
    float height=swell(p.xz,rush,flow);
    vec2 slope=vec2(swell(p.xz+e.xy,rush,flow),swell(p.xz+e.yx,rush,flow))-height;
    slope*=chop/(e.x*17.);
    float footprint=length(fwidth(p.xz));
    slope*=1.-.72*smoothstep(.04,.44,footprint);
    vec3 n=normalize(vec3(-slope.x,1.,fall-slope.y));
    float angle=clamp(dot(n,v),0.,1.);
    // Air to fresh water. A steep view into a very thin film should
    // show the gravel, even where an unobstructed sky fills the mirror.
    float f=.02037+.97963*pow(1.-angle,5.);
    f=mix(f,.82,smoothstep(42.,133.,meters));
    vec2 uv=vec2(SCREEN_UV.x,1.-SCREEN_UV.y);
    vec2 ripple=(mat3(VIEW_MATRIX)*vec3(slope.x,0.,slope.y)).xz;
    vec2 offset=ripple*vec2(.29,.62)*(1.-smoothstep(48.,233.,meters));
    offset*=1.-smoothstep(12.,44.,meters)*.89;
    float offset_gate=smoothstep(.04,.21,thickness)*(.2+.8*smoothstep(.01,.22,v.y));
    offset.y*=offset_gate;
    // The mirror camera is under the river. Keep its filter footprint
    // inside the wet part of the ray, especially on the opposite bank.
    float cos_bank=abs(dot(v,normalize(vec3(0.,1.,fall))));
    float room=.5*abs(PROJECTION_MATRIX[1][1])*cos_bank*thickness/(meters+thickness+.001);
    float gate=smoothstep(.0008,.012,room);
    offset*=.12+.88*gate;
    offset.y=clamp(offset.y,-.35*room,.35*room);
    vec2 sample_at=uv+offset;
    vec2 sigma=min(vec2(.00161,.00285)*(.4+1.93*smoothstep(.06,.68,footprint)),vec2(room*.45));
    vec3 reflected=texture(reflections,sample_at).rgb*.4;
    reflected+=.15*(texture(reflections,sample_at+sigma).rgb
                  +texture(reflections,sample_at-sigma).rgb
                  +texture(reflections,sample_at+vec2(-sigma.x,sigma.y)).rgb
                  +texture(reflections,sample_at+vec2(sigma.x,-sigma.y)).rgb);
    vec3 bottom=texture(scene,SCREEN_UV+offset*.075*smoothstep(.01,.34,thickness)).rgb;
    vec3 color=mix(vec3(.016,.03,.035),vec3(.008,.066,.059),alien);
    vec3 through=mix(bottom,color,1.-exp(-.67*thickness));
    vec3 highlight=normalize(v+sun_axis);
    float flash=pow(max(0.,dot(highlight,n)),1680.)*(1.-smoothstep(21.,52.,meters));
    // At a solid contact even one bilinear pixel can pick up sky from
    // behind the lip of the reflected terrain. Let the bed show through.
    float pixels=room*float(textureSize(reflections,0).y);
    float bed_weight=smoothstep(.002,.106,water_depth)*smoothstep(.012,.43,thickness);
    float contact=smoothstep(.55,2.4,pixels)*mix(bed_weight,1.,smoothstep(8.,23.,meters));
    reflected=mix(through,reflected*vec3(.84,.9,.95),contact);
    vec3 c=mix(through,reflected,f)+vec3(.24,.125,.061)*flash*(1.-smoothstep(.032,.15,footprint));
    // Broken bow waves and tiny glints in the lee. A long exposure would
    // erase these. Away from the rock they taper back into ordinary ripples.
    if(wake.y>.035){
        float bubbles=carried(p.xz*32.,flow*28.,phase_time*1.14);
        float lace=clamp(.65*bubbles+.21*height+.39*wake.y+.091*sin(p.z*31.-phase_time*5.7),0.,1.);
        float foam=wake.y*smoothstep(.69,.94,lace)*smoothstep(.015,.16,water_depth);
        c=mix(c,vec3(.385,.33,.287),foam*.54*(1.-smoothstep(.038,.127,footprint)));
    }
    // A soft shoulder preserves the hue of hot reflections.
    float peak=max(c.r,max(c.g,c.b));
    float high=max(0.,peak-.31);
    c*=1.-(high-high/(1.+high*3.1))/max(.001,peak);
    c=mix(c,mix(vec3(.183,.132,.125),vec3(.081,.16,.18),alien),smoothstep(34.,89.,meters)*.76);
    ALBEDO=mix(c,vec3(.116,.084,.085),.7*(1.-exp(-meters*.0027)));
}
