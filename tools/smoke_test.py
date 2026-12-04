import sys, time, json
sys.path.insert(0, ".")
from riffmaker import analysis, planner, render
t=time.time()
a = analysis.analyze("test/test_song.wav")
print("analysis %.1fs tempo %.1f beats %d bars %d hits %s" % (time.time()-t, a["tempo"], len(a["beats"]), len(a["bars"]), [round(h,1) for h in a["hits"]]))
for s in a["sections"]: print(" section", s)
shots = planner.plan_shots(a)
print("shots", len(shots)); 
for s in shots[:40]: print("  %6.2f-%6.2f %s %s int=%.2f %s" % (s["start"], s["end"], s["section_label"], s["transition"], s["intensity"], s["camera"]))
t=time.time()
render.render(a, shots, "test/out_draft.mp4", draft=True, t_end=20)
print("draft 20s render %.1fs" % (time.time()-t))
t=time.time()
render.render(a, shots, "test/out_full.mp4", draft=False, t_start=15, t_end=25)
print("full 10s 1080p render %.1fs" % (time.time()-t))
