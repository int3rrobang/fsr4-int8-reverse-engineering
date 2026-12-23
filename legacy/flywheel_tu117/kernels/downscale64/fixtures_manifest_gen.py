import pathlib, hashlib, json, random
W_IN,H_IN,C_IN = 480,270,32
W_OUT,H_OUT,C_OUT = 240,135,64
ELEMENTS_IN = W_IN*H_IN*C_IN
ELEMENTS_OUT = W_OUT*H_OUT*C_OUT
FAMILIES = ["zero","ones","sequential","seeded_random","edge_saturation","checker"]
def make_input_bytes(family, seed=0):
    n=ELEMENTS_IN
    if family=="zero":
        return bytes([0])*n
    if family=="ones":
        return bytes([1 & 0xFF])*n
    if family=="sequential":
        return bytes([(i%256) for i in range(n)])
    if family=="seeded_random":
        state = (0x9E3779B97F4A7C15 ^ seed ^ 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        out=bytearray(n)
        for i in range(n):
            state ^= (state >>12) & 0xFFFFFFFFFFFFFFFF
            state ^= (state <<25) & 0xFFFFFFFFFFFFFFFF
            state ^= (state >>27) & 0xFFFFFFFFFFFFFFFF
            state &= 0xFFFFFFFFFFFFFFFF
            r = (state*2685821657736338717) & 0xFFFFFFFFFFFFFFFF
            out[i]= r & 0xFF
        return bytes(out)
    if family=="edge_saturation":
        state = (0x9E3779B97F4A7C15 ^ seed ^ 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        out=bytearray(n)
        choices=[127,126,128,129,255,0,1]
        for i in range(n):
            state ^= (state >>12) & 0xFFFFFFFFFFFFFFFF
            state ^= (state <<25) & 0xFFFFFFFFFFFFFFFF
            state ^= (state >>27) & 0xFFFFFFFFFFFFFFFF
            state &= 0xFFFFFFFFFFFFFFFF
            r = (state*2685821657736338717) & 0xFFFFFFFFFFFFFFFF
            out[i]=choices[(r & 0xFF)%7]
        return bytes(out)
    if family=="checker":
        out=bytearray(n)
        for y in range(H_IN):
            for x in range(W_IN):
                for c in range(C_IN):
                    idx=(y*W_IN+x)*C_IN+c
                    v=64 if ((x//8 + y//8 + c)%2==0) else -64
                    out[idx]= v & 0xFF
        return bytes(out)
    raise ValueError(family)
def fixture_metadata(family, seed):
    inp = make_input_bytes(family, seed)
    h=hashlib.sha256(inp).hexdigest()[:16]
    return {"family":family,"seed":seed,"input_sha16":h,"elements":ELEMENTS_IN,"bytes":ELEMENTS_IN,"W":W_IN,"H":H_IN,"C":C_IN,"W_out":W_OUT,"H_out":H_OUT,"C_out":C_OUT,"output_bytes":ELEMENTS_OUT}
def default_dev_corpus():
    cases=[]
    cases.append({"family":"zero","seed":0})
    cases.append({"family":"ones","seed":0})
    cases.append({"family":"sequential","seed":0})
    for s in [0,1,42,123,999,2026]:
        cases.append({"family":"seeded_random","seed":s})
    for s in [0,1]:
        cases.append({"family":"edge_saturation","seed":s})
    cases.append({"family":"checker","seed":0})
    for s in [7,17,73,144,256,512,1024]:
        cases.append({"family":"seeded_random","seed":s})
    while len(cases)<20:
        cases.append({"family":"seeded_random","seed":len(cases)*13})
    return cases[:20]
cases=default_dev_corpus()
enriched=[{**c, **fixture_metadata(c["family"],c.get("seed",0))} for c in cases]
out_path=pathlib.Path("bench/kernel_harness/kernels/downscale64/fixtures/manifest.json")
out_path.parent.mkdir(parents=True, exist_ok=True)
import json
json.dump({"version":"1.0.0","W":W_OUT,"H":H_OUT,"C":C_OUT,"W_in":W_IN,"H_in":H_IN,"C_in":C_IN,"input_bytes":ELEMENTS_IN,"output_bytes":ELEMENTS_OUT,"cases":enriched}, open(out_path,"w"), indent=2)
print("wrote", out_path, "cases", len(enriched))
# also write weights scales already done
