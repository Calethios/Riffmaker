import time
from gradio_client import Client, handle_file
c = Client("http://127.0.0.1:7870/", verbose=False)
t=time.time()
summary, plot, rows, proj = c.predict(handle_file("test/test_song.wav"), "4", "Automatic", api_name="/analyze_song")
print("analyze %.1fs" % (time.time()-t)); print(summary); print(rows)
pics=[handle_file(f"test/pics/test_pic_{k}.jpg") for k in range(4)]
t=time.time()
res = c.predict(proj, pics, ["16:9 full video (YouTube)","9:16 Shorts clip"], "Final (1080p, 30 fps)", 1.0, 1.0, 1.0,
                "Doom (dark, cold, desaturated)", 30, 0, api_name="/make_video")
print("render %.1fs" % (time.time()-t)); print(res)
