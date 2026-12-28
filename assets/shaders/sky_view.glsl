void main() { fragColor = vec4(textureLod(skyTex, equirectFromDir(viewRay(gl_FragCoord.xy)), 0.0).rgb * SKY_GAIN, 0.0); }
