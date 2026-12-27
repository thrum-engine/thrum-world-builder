shader_type spatial;
render_mode cull_back, world_vertex_coords, diffuse_burley;
uniform sampler2D survey : filter_nearest, repeat_disable;
uniform vec2 survey_start;
uniform sampler2D climate : filter_linear, repeat_disable;
uniform float fall;
uniform float datum;
uniform float alien;
uniform float wetness;
uniform float snow;
uniform bool beyond = false;
uniform float snowline = 100000.;
uniform bool local_patch = false;
uniform float resolution;
uniform sampler2D relief : filter_nearest, repeat_disable;
uniform sampler2D deposits : filter_linear, repeat_disable;
uniform bool has_needles=false;
uniform sampler2D needles : source_color, filter_linear_mipmap_anisotropic, repeat_enable;
uniform sampler2D needles_n : hint_normal, filter_linear_mipmap_anisotropic, repeat_enable;
uniform sampler2D duff : source_color, filter_linear_mipmap_anisotropic;
uniform sampler2D moss : source_color, filter_linear_mipmap_anisotropic;
uniform sampler2D gravel : source_color, filter_linear_mipmap_anisotropic;
uniform sampler2D gneiss : source_color, filter_linear_mipmap_anisotropic;
uniform sampler2D duff_n : hint_normal, filter_linear_mipmap_anisotropic;
uniform sampler2D moss_n : hint_normal, filter_linear_mipmap_anisotropic;
uniform sampler2D gravel_n : hint_normal, filter_linear_mipmap_anisotropic;
uniform sampler2D gneiss_n : hint_normal, filter_linear_mipmap_anisotropic;
varying vec3 pos;
varying float path;
varying float fade;
varying vec2 tile_uv;
vec4 fetch(ivec2 p) { return texelFetch(survey,clamp(p,ivec2(0),textureSize(survey,0)-ivec2(1)),0); }
float height_at(ivec2 p) { return texelFetch(relief,p,0).r; }
void vertex() {
    vec2 grid = VERTEX.xz-survey_start;
    ivec2 at = ivec2(floor(grid));
    vec2 f = fract(grid);
    vec4 q = fetch(at)*(1.-max(f.x,f.y)) + fetch(at+ivec2(1))*min(f.x,f.y)
        +fetch(at+(f.x>f.y?ivec2(1,0):ivec2(0,1)))*abs(f.x-f.y);
    float h = q.r;
    vec2 slope = q.gb;
    fade=0.;
    tile_uv=vec2(0.);
    if(local_patch){
        ivec2 ij=ivec2(round(UV*resolution))+ivec2(1);
        tile_uv=(vec2(ij)+vec2(.5))/vec2(textureSize(relief,0));
        ivec2 d=ivec2(1,0);
        fade=1.-smoothstep(27.,48.,distance(VERTEX.xz,MAIN_CAM_INV_VIEW_MATRIX[3].xz));
        h=mix(h,height_at(ij),fade);
        vec2 g=vec2(height_at(ij-d.xy)-height_at(ij+d.xy),height_at(ij-d.yx)-height_at(ij+d.yx));
        slope=mix(slope,g*resolution,fade);
    }
    if (!beyond) VERTEX.y=h;
    path=beyond?100.:VERTEX.x-q.a;
    pos=VERTEX;
    NORMAL=normalize(vec3(slope.x,2.,slope.y));
    // Clip the mirror to the river plane in homogeneous coordinates.
    // Forward+ uses reversed depth. The eye is below the river, so along
    // each reflected ray stage/w increases with distance from that eye.
    vec4 clip=PROJECTION_MATRIX*VIEW_MATRIX*vec4(VERTEX,1.);
    if(CAMERA_VISIBLE_LAYERS==524289u && CAMERA_POSITION_WORLD.y+CAMERA_POSITION_WORLD.z*fall<-.018){
        clip.z=clip.w-.42*(VERTEX.y+VERTEX.z*fall+.018);
    }
    POSITION=clip;
}
// The generated normals store slopes along increasing U and V. Rotate
// each sampled layer back to XZ before blending or projecting onto a bank.
vec2 world_slope(vec2 encoded,vec2 axis){
    vec2 m=encoded*2.-1.;
    return axis*m.x+vec2(-axis.y,axis.x)*m.y;
}
void fragment(){
    vec2 p=pos.xz;
    float stage=pos.y+pos.z*fall-datum;
    vec3 n=normalize(mat3(INV_VIEW_MATRIX)*NORMAL);
    if(beyond)n=faceforward(normalize(cross(dFdx(pos),dFdy(pos))),pos-CAMERA_POSITION_WORLD,normalize(cross(dFdx(pos),dFdy(pos))));
    vec4 layer=texture(deposits,tile_uv);
    vec2 a=vec2(p.x+.7*p.y,p.y-.7*p.x)*.61;
    vec2 bed=vec2(.87*p.x+.49*p.y,.87*p.y-.49*p.x)*1.24;
    vec3 soil=texture(duff,a).rgb;
    vec3 pad=texture(moss,p*.84).rgb;
    vec3 beach=texture(gravel,p*1.25).rgb;
    vec3 stone=texture(gneiss,p*.31).rgb;
    float jitter=clamp(texture(duff,p*.081).r*4.3,.0,1.);
    float detail=clamp(soil.r*4.1,.0,1.);
    float deposit=layer.r*fade;
    float bare=mix(1.-smoothstep(.72,1.56,abs(path)),layer.g,fade);
    bare=clamp(bare+.31*(detail-.35),0.,1.);
    float shore=1.-smoothstep(.35,.91,stage+.48*(jitter-.48));
    float rock=1.-smoothstep(.49,.84,n.y+.21*(jitter-.46));
    float mossiness=clamp(3.2*pad.g,0.,1.);
    float blanket=(1.-bare)*smoothstep(.16,.88,.61*jitter+.71*mossiness+.69*deposit);
    float litter=0.;
    vec2 fib=world_slope(texture(duff_n,a).xy,normalize(vec2(1.,.7)));
    if(has_needles){
        vec3 mulch=texture(needles,bed).rgb;
        float clumps=.23*sin(.86*p.x+1.97*p.y+.48*sin(p.x*7.))+.18*sin(3.47*p.x-1.6*p.y);
        float fill=.61*jitter+.42*detail+deposit+.31*min(1.,mulch.r*3.)+clumps;
        litter=(1.-.91*bare)*smoothstep(.21,.98,fill);
        soil=mix(soil*(1.74+.23*bare),mulch*1.52,litter);
        fib=mix(fib,world_slope(texture(needles_n,bed).xy,normalize(vec2(.87,.49))),litter);
        blanket*=1.-.61*litter;
        pad*=1.83;
    }
    float channel=clamp(shore+.25*bare,0.,1.);
    vec2 sample_st=(p-survey_start+.5)/vec2(textureSize(climate,0));
    vec4 conditions=texture(climate,sample_st);
    float ao=mix(1.,layer.a,fade);
    pad=mix(pad,pad.bgr*.38,alien);
    soil=mix(soil,stone*.5,alien);
    vec3 floor_c=mix(soil,pad*.8,blanket);
    vec3 c=mix(mix(floor_c,beach,channel),stone*.71,rock);
    float wet=1.-smoothstep(.013,.23,stage);
    c*=1.-.41*wet-.21*wetness;
    // Beyond near geometry, shelter darkens the forest floor and
    // decayed organic material hints at the understorey in the distance.
    float distant=smoothstep(20.,57.,distance(p,CAMERA_POSITION_WORLD.xz));
    float shelter=clamp(conditions.b+.44*conditions.a,0.,1.);
    float edge=(1.-rock)*smoothstep(.01,.53,stage)*(1.-bare);
    vec3 canopy=mix(vec3(.016,.039,.013),vec3(.025,.034,.045),alien);
    c=mix(c,canopy*(.52+.64*jitter),(.19+.71*shelter)*edge*distant);
    c*=1.-distant*(.33+.36*shelter)*smoothstep(-.18,.15,stage);
    float snow_amount=snow;
    if(beyond){
        c*=.66;
        float accumulation=smoothstep(snowline-28.,snowline+39.,pos.y+28.*n.z+36.*(soil.r-.4));
        snow_amount=max(snow_amount,accumulation);
    }
    ALBEDO=mix(c,vec3(.79,.86,.93),snow_amount*smoothstep(.32,.84,n.y)*(1.-wet))*ao;
    vec2 wall=texture(gneiss_n,p*.31).xy*2.-1.;
    vec2 m0=mix(mix(fib,wall,alien),texture(moss_n,p*.84).xy*2.-1.,blanket);
    vec2 m=mix(mix(m0,texture(gravel_n,p*1.25).xy*2.-1.,channel),wall,rock);
    vec3 bump=vec3(m.x,0.,m.y);
    NORMAL=normalize(mat3(VIEW_MATRIX)*normalize(n+.66*(bump-n*dot(n,bump))));
    // The width of a pixel soon exceeds the pebble scale. A broad
    // rough lobe represents that unresolved mixture of slopes.
    ROUGHNESS=.89-.42*wet*(1.-.84*distant)-.21*wetness;
    SPECULAR=.39-.18*distant;
    AO=ao;
}

