shader_type spatial;
render_mode cull_disabled, world_vertex_coords, diffuse_burley, specular_schlick_ggx;
uniform sampler2D pigment : source_color, filter_linear_mipmap_anisotropic, repeat_enable, hint_default_white;
uniform sampler2D details : hint_normal, filter_linear_mipmap_anisotropic, repeat_enable;
uniform sampler2D packed_map : filter_linear_mipmap_anisotropic, repeat_enable, hint_default_white;
uniform float wind = 1.0;
uniform float fall = 0.;
uniform vec4 visitor=vec4(0.);
uniform float height_limit=0.;
uniform float bend = .11;
uniform float rough = .82;
uniform float wetness = .0;
uniform float snow = .0;
uniform float phase_time = 0.0;
uniform float leaf = 0.0;
uniform float light_emission = .0;
uniform bool mask = false;
uniform bool mapped = false;
uniform bool gills = false;
uniform bool stone = false;
uniform bool river = true;
uniform sampler2D mineral : source_color, filter_linear_mipmap_anisotropic, repeat_enable, hint_default_white;
uniform sampler2D mineral_n : hint_normal, filter_linear_mipmap_anisotropic, repeat_enable;
uniform bool proxy = false;
uniform bool conifer = false;
uniform bool needles = false;
varying float ao;
varying float level;
varying float waterline;

void vertex() {
    vec3 root = MODEL_MATRIX[3].xyz;
    float a = dot(root.xz,vec2(.82,.39));
    float cycle = CUSTOM0.w*6.2831853+a;
    float gust = sin(.96*phase_time+a*.31)+.33*sin(phase_time*1.78+a*.89);
    float flex = CUSTOM0.y*(sin(phase_time*2.21+cycle)+.47*gust);
    float flutter = CUSTOM0.z*sin(phase_time*6.17+cycle+dot(VERTEX.xz,vec2(4.12,6.3)));
    float sway = wind*(gust*bend*CUSTOM0.x+.043*flex+.015*flutter);
    level = VERTEX.y-root.y;
    waterline=VERTEX.y+fall*VERTEX.z;
    VERTEX += vec3(sway,.014*wind*(flutter+flex),.42*sway);
    if(visitor.w>0.){
        vec3 dp=VERTEX-visitor.xyz;
        dp.y-=clamp(dp.y,-height_limit,0.);
        float d=length(dp),soft=clamp(.65*CUSTOM0.x+3.1*CUSTOM0.y+3.34*CUSTOM0.z,0.,1.);
        float deflect=(1.-smoothstep(.0,visitor.w+.36,d))*soft;
        vec3 radial=dp/max(d,.168);
        VERTEX+=(radial*vec3(.39,.24,.39)-vec3(.0,.13,.0))*deflect;
    }
    // Clip the mirror to the river plane in homogeneous coordinates.
    // Forward+ uses reversed depth. The eye is below the river, so along
    // each reflected ray stage/w increases with distance from that eye.
    vec4 clip=PROJECTION_MATRIX*VIEW_MATRIX*vec4(VERTEX,1.);
    if(CAMERA_VISIBLE_LAYERS==524289u && CAMERA_POSITION_WORLD.y+CAMERA_POSITION_WORLD.z*fall<-.018){
        clip.z=clip.w-.42*(VERTEX.y+VERTEX.z*fall+.018);
    }
    POSITION=clip;
    COLOR.rgb *= INSTANCE_CUSTOM.x;
    ao = mix(.56,1.,smoothstep(-.02,.246,level));
    // Fir cards have horizontal normals. Pointing them up reflects the sun on trunks.
    if(proxy && !conifer) NORMAL=vec3(0.,1.,0.);
}
void fragment() {
    vec4 c = texture(pigment,UV);
    if(proxy){
        // Orthogonal leaf clusters collapse to a line in profile. The
        // companion projection already carries the true silhouette there.
        vec3 face=cross(dFdx(VERTEX),dFdy(VERTEX));
        float oblique=abs(dot(face,VIEW))/max(length(face),1.e-10);
        if(c.a*smoothstep(.12,.29,oblique)<.5) discard;
    }
    if(mask && c.a<.5) discard;
    vec3 orm = mapped ? texture(packed_map,UV).rgb : vec3(1.,rough,0.);
    vec3 n = normalize(NORMAL);
    if (!FRONT_FACING && (!proxy || conifer)) n = -n;
    NORMAL = n;
    vec3 world_n = mat3(INV_VIEW_MATRIX)*n;
    float dust = snow*smoothstep(.22,.86,world_n.y);
    vec3 diffuse = c.rgb * COLOR.rgb;
    ALBEDO = mix(diffuse*(1.0-.28*wetness),vec3(.85,.91,.98),dust)*ao;
    ROUGHNESS = clamp(orm.g-.36*wetness+.12*dust,.26,.99);
    if (mapped){
        NORMAL_MAP = texture(details,UV).rgb;
        NORMAL_MAP_DEPTH = .73;
    }
    if(stone){
        // Reuse the terrain's fine gneiss at a constant world scale. The
        // lower-frequency baked atlas still describes this particular rock.
        vec3 q=(INV_VIEW_MATRIX*vec4(VERTEX,1.)).xyz;
        vec3 patch=q*.928;
        vec3 g=world_n*world_n;
        g*=g*g;
        g/=max(dot(g,vec3(1.)),.0001);
        vec3 rgb=texture(mineral,patch.xz).rgb*g.y
                +texture(mineral,patch.xy).rgb*g.z
                +texture(mineral,patch.zy).rgb*g.x;
        vec2 xz=texture(mineral_n,patch.xz).xy*2.-1.;
        vec2 xy=texture(mineral_n,patch.xy).xy*2.-1.;
        vec2 zy=texture(mineral_n,patch.zy).xy*2.-1.;
        vec3 perturb=vec3(g.y*xz.x+g.z*xy.x,g.z*xy.y+g.x*zy.y,g.y*xz.y+g.x*zy.x);
        vec3 local=mat3(VIEW_MATRIX)*perturb;
        float detail=1.-smoothstep(3.,16.,length(VERTEX));
        float grit=dot(rgb,vec3(.21,.72,.07));
        ALBEDO*=1.+detail*clamp((grit-.241)*3.,-.53,.92);
        NORMAL_MAP.xy+=vec2(dot(local,TANGENT),dot(local,BINORMAL))*(.46*detail);
        // A damp band follows stage in the world, not a local mesh axis.
        float film=river?1.-smoothstep(.008,.127,waterline+.016*(orm.r-.8)):0.;
        ALBEDO*=1.-.33*film;
        ROUGHNESS=max(.285,ROUGHNESS-.275*film);
    }
    AO = orm.r;
    SPECULAR = conifer ? .032 : (needles ? .085 : .24);
    // The stipe continues into the underside texture at V=.92. Light
    // can penetrate between the radiating gills but not through the wood.
    // Fade back into the opaque upper skin across the rolled lip as well.
    float tissue=1.;
    if(gills){
        float border=UV.y+.035*sin(UV.x*18.+1.)+.017*sin(UV.x*44.);
        tissue=(1.-smoothstep(.58,.872,border))*smoothstep(.028,.115,UV.y);
        ROUGHNESS+=.10*smoothstep(.72,.91,UV.y);
    }
    BACKLIGHT = diffuse*leaf*tissue;
    EMISSION = diffuse*light_emission*tissue;
}

