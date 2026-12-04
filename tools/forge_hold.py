import sys, time; sys.path.insert(0, ".")
from riffmaker import forge
forge.start(); print("FORGE_READY", flush=True)
while True: time.sleep(60)
