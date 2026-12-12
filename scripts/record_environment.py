"""Print package versions and toolbox commit; paste the output into the paper (Section 2.7)
and requirements.txt. Run in the same environment as the analysis."""
import platform, subprocess, importlib, sys, os
print("python", platform.python_version())
for p in ["numpy", "pandas", "scipy", "sklearn", "statsmodels", "torch", "cv2"]:
    try:
        m = importlib.import_module(p); print(p, getattr(m, "__version__", "?"))
    except Exception as e:
        print(p, "not installed", e)
tb = sys.argv[1] if len(sys.argv) > 1 else "/content/rPPG-Toolbox"
if os.path.isdir(tb):
    print("rPPG-Toolbox commit", subprocess.run(["git", "-C", tb, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip())
ds = sys.argv[2] if len(sys.argv) > 2 else "/content/rppg_biases"
if os.path.isdir(ds):
    print("dataset repo commit", subprocess.run(["git", "-C", ds, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip())
