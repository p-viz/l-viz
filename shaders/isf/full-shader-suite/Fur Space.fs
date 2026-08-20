/*{
    "CATEGORIES": [
        "Automatically Converted",
        "Shadertoy"
    ],
    "DESCRIPTION": "Automatically converted from https://www.shadertoy.com/view/4ddSDS by aiekick.  Based on shane shader : [url=https://www.shadertoy.com/view/ll2SRy]Transparent Cube Field[/url]",
    "IMPORTED": {
    },
    "INPUTS": [
        {
            "DEFAULT": 1.8,
            "LABEL": "input1",
            "MAX": 5,
            "MIN": 1,
            "NAME": "input1",
            "TYPE": "float"
        },
        {
            "DEFAULT": 1,
            "LABEL": "input2",
            "MAX": 1,
            "NAME": "input2",
            "TYPE": "float"
        },
        {
            "DEFAULT": 15,
            "LABEL": "input3",
            "MAX": 50,
            "MIN": 0,
            "NAME": "input3",
            "TYPE": "float"
        },
        {
            "LABEL": "input4",
            "MAX": 20,
            "MIN": 0,
            "NAME": "input4",
            "TYPE": "float"
        },
        {
            "LABEL": "input5",
            "MAX": 20,
            "MIN": 0,
            "NAME": "input5",
            "TYPE": "float"
        },
        {
            "DEFAULT": 1,
            "LABEL": "input6",
            "MAX": 1,
            "MIN": 0,
            "NAME": "input6",
            "TYPE": "float"
        },
        {
            "DEFAULT": 1,
            "LABEL": "input7",
            "MAX": 1,
            "MIN": 0,
            "NAME": "input7",
            "TYPE": "float"
        }
    ],
    "ISFVSN": "2"
}
*/


// Created by Stephane Cuillerdier - @Aiekick/2016
// License Creative Commons Attribution-NonCommercial-ShareAlike 3.0 Unported License.
// Tuned via XShade (http://www.funparadigm.com/xshade/)

/* 
	Based on shane shader : https://www.shadertoy.com/view/ll2SRy
*/

mat3 getRotZMat(float a){return mat3(cos(a),-sin(a),0.,sin(a),cos(a),0.,0.,0.,1.);}

float dstepf = 0.0;

float map(vec3 p)
{
	p.x += sin(p.z*input1);
    p.y += cos(p.z*input4) * sin(p.x*input5);
	p *= getRotZMat(p.z*0.8+sin(p.x)+cos(p.y));
    p.xy = mod(p.xy, 0.3) - 0.15;
	dstepf += 0.003;
	return length(p.xy);
}

void main() {



	vec2 uv = (gl_FragCoord.xy - RENDERSIZE.xy*.5 )/RENDERSIZE.y;
    vec3 rd = normalize(vec3(uv, (1.-dot(uv, uv)*.5)*.5)); 
    vec3 ro = vec3(0, 0, TIME*1.26*input2), col = vec3(0), sp;
	float cs = cos( TIME*0.375*input2 ), si = sin( TIME*0.375*input2 );    
    rd.xz = mat2(cs, si,-si, cs)*rd.xz;
	float t=0.06, layers=0., d=0., aD;
    float thD = 0.02;
	for(float i=0.; i<250.; i++)	
	{
        if(layers>15. || col.x > 1. || t>5.6) break;
        sp = ro + rd*t;
        d = map(sp); 
        aD = (thD-abs(d)*input3/16.)/thD;
        if(aD>0.) 
		{ 
            col += aD*aD*(3.-2.*aD)/(1. + t*t*0.25)*.2*input6; 
            layers++; 
		}
        t += max(d*.7, thD*1.5) * dstepf *input7; 
	}
    col = max(col, 0.);
    col = mix(col, vec3(min(col.x*1.5, 1.), pow(col.x, 2.5), pow(col.x, 12.)), 
              dot(sin(rd.yzx*8. + sin(rd.zxy*8.)), vec3(.1666))+0.4);
    col = mix(col, vec3(col.x*col.x*.85, col.x, col.x*col.x*0.3), 
             dot(sin(rd.yzx*4. + sin(rd.zxy*4.)), vec3(.1666))+0.25);
	gl_FragColor = vec4( clamp(col, 0., 1.), 1.0 );
}
