"""FBS reconstruction pipeline. Run from notebook.py, or use CLI --help."""
import argparse
import contextlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
import uuid

UPSTREAM = "https://github.com/facebookresearch/vggt-omega.git"
HF_REPO = "facebook/VGGT-Omega"
HF_FILE = "vggt_omega_1b_512.pt"
VIDEO_EXT = {".mp4", ".mov", ".mkv", ".avi", ".m4v", ".webm"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp"}

def cmd(args, **kwargs):
    print("+", " ".join(map(str, args)), flush=True)
    logpath = os.getenv("FBS_LOG_FILE")
    if not logpath:
        subprocess.run(list(map(str, args)), check=True, **kwargs)
        return
    with open(logpath,"a",encoding="utf-8") as log:
        log.write("+ " + " ".join(map(str,args)) + "\n")
        with subprocess.Popen(list(map(str,args)), stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, **kwargs) as proc:
            for line in proc.stdout:
                print(line,end="",flush=True)
                log.write(line)
                log.flush()
            if proc.wait():
                raise subprocess.CalledProcessError(proc.returncode,args)

def environment(root, kind):
    """Separate pinned environments: no modification of the molab kernel."""
    uv = shutil.which("uv")
    if not uv:
        raise RuntimeError("uv is required. Install uv in molab's package manager.")
    env = root / (kind + "-py311")
    py = env / "bin/python"
    if not py.exists():
        cmd([uv, "venv", "--python", "3.11", env])
    marker = env / "fbs-env-v1"
    if not marker.exists():
        install = [uv, "pip", "install", "--python", py]
        if kind == "recon":
            cmd(install + ["torch==2.8.0", "torchvision==0.23.0",
                           "--index-url", "https://download.pytorch.org/whl/cu128"])
            cmd(install + ["numpy==1.26.4", "opencv-python==4.11.0.86",
                           "Pillow", "einops", "safetensors", "huggingface_hub",
                           "scipy"])
            source = root / "vggt-omega"
            if not source.exists():
                cmd(["git", "clone", "--depth", "1", UPSTREAM, source])
            cmd(install + ["--no-deps", str(source)])
        else:
            cmd(install + ["bpy==4.5.17"])
        marker.touch()
    return py

def drive_fs():
    from gdrive_fsspec import GoogleDriveFileSystem
    # A pre-existing private molab OAuth connection may use cached credentials.
    # Set FBS_GDRIVE_TOKEN_MODE=cache or configure the filesystem in molab.
    return GoogleDriveFileSystem(token=os.getenv("FBS_GDRIVE_TOKEN_MODE", "cache"))

def inputs_from(local, remote, stage):
    files = []
    if local:
        for part in local.splitlines():
            if not part.strip():
                continue
            p = Path(part.strip()).expanduser().resolve()
            if not p.exists():
                raise FileNotFoundError(p)
            files.extend(sorted(p.iterdir()) if p.is_dir() else [p])
    if remote:
        fs = drive_fs()
        stage.mkdir(parents=True, exist_ok=True)
        for entry in remote.splitlines():
            path = entry.strip()
            if not path:
                continue
            dest = stage / (str(len(files)) + "_" + Path(path).name)
            fs.get_file(path, str(dest))
            files.append(dest)
    files = [p for p in files if p.is_file() and p.suffix.lower() in VIDEO_EXT | IMAGE_EXT]
    if not files:
        raise ValueError("No supported video/image files. Upload files and enter their paths.")
    return files

def frame_alloc(weights, budget):
    """Distribute frame budget proportionally; each clip receives at least one."""
    if not weights or budget < len(weights):
        raise ValueError("Frame budget must cover every input clip/image group.")
    total = sum(weights)
    ideal = [budget * x / total for x in weights]
    counts = [min(w, max(1, int(v))) for w, v in zip(weights, ideal)]
    while sum(counts) < min(budget, total):
        candidates = [i for i,w in enumerate(weights) if counts[i] < w]
        i = max(candidates, key=lambda k: ideal[k]-counts[k])
        counts[i] += 1
    while sum(counts) > budget:
        i = max((i for i,n in enumerate(counts) if n > 1), key=lambda k: counts[k]-ideal[k])
        counts[i] -= 1
    return counts

def extract_frames(files, directory, limit):
    import cv2
    import numpy as np
    from PIL import Image, ImageOps
    directory.mkdir(parents=True, exist_ok=True)
    weights = []
    for path in files:
        if path.suffix.lower() in IMAGE_EXT:
            weights.append(1)
        else:
            cap = cv2.VideoCapture(str(path))
            count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            if count < 1:
                raise ValueError("Cannot read frame count: " + str(path))
            weights.append(count)
    counts = frame_alloc(weights, limit)
    names = []
    def save(frame):
        # A constant source aspect ratio is expected. Never stretch images.
        h,w = frame.shape[:2]
        factor = min(1, 1920/max(h,w))
        if factor < 1:
            frame = cv2.resize(frame, (round(w*factor),round(h*factor)), interpolation=cv2.INTER_AREA)
        target = directory / f"{len(names):06d}.jpg"
        if not cv2.imwrite(str(target), frame, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            raise IOError("Could not write frame")
        names.append(str(target))
    for path, total, n in zip(files, weights, counts):
        if path.suffix.lower() in IMAGE_EXT:
            with Image.open(path) as img:
                save(cv2.cvtColor(np.asarray(ImageOps.exif_transpose(img).convert("RGB")),cv2.COLOR_RGB2BGR))
            continue
        cap = cv2.VideoCapture(str(path))
        # Select the sharpest frame near each evenly spaced target, preserving
        # coverage rather than selecting only sharp static views.
        try:
            for target in np.linspace(0,total-1,n,dtype=int):
                best = None
                score = -1
                start = max(0,int(target)-3)
                cap.set(cv2.CAP_PROP_POS_FRAMES,start)
                for _ in range(min(7,total-start)):
                    ok, frame = cap.read()
                    if not ok:
                        break
                    gray = cv2.cvtColor(cv2.resize(frame,(480,270)),cv2.COLOR_BGR2GRAY)
                    sharp = float(cv2.Laplacian(gray,cv2.CV_64F).var())
                    if sharp > score:
                        score,best = sharp,frame
                if best is not None:
                    save(best)
        finally:
            cap.release()
    if len(names) < 3:
        raise ValueError("At least 3 usable images are required.")
    print("Extracted",len(names),"frames",flush=True)
    if len(names) < sum(counts):
        print("WARNING: some requested frames could not be decoded",flush=True)
    return names

def ply_write(path, points, colors):
    import numpy as np
    points = np.asarray(points, dtype="<f4")
    colors = np.asarray(colors, dtype="u1")
    if points.shape != colors.shape or points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("Invalid point/color arrays")
    rec = np.empty(len(points), dtype=[("x","<f4"),("y","<f4"),("z","<f4"),
                                        ("red","u1"),("green","u1"),("blue","u1")])
    for i,k in enumerate(("x","y","z")):
        rec[k] = points[:,i]
    for i,k in enumerate(("red","green","blue")):
        rec[k] = colors[:,i]
    header = ("ply\nformat binary_little_endian 1.0\n"
              f"element vertex {len(points)}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    with open(path,"wb") as f:
        f.write(header.encode("ascii"))
        rec.tofile(f)

def unproject(depth, K, E):
    import numpy as np
    y,x = np.indices(depth.shape, dtype=np.float32)
    xyz = np.stack(((x-K[0,2])*depth/K[0,0],
                    (y-K[1,2])*depth/K[1,1],depth),axis=-1)
    return (xyz-E[:3,3]) @ E[:3,:3]

def spatial_sample(points, colors, cap):
    """Spatially balanced voxel representatives, with a deterministic hard cap."""
    import numpy as np
    if len(points) <= cap:
        return points,colors
    lo,hi = np.percentile(points,[2,98],axis=0)
    extent = max(float(np.linalg.norm(hi-lo)),1e-8)
    step = extent / (cap**(1/3)*4)
    rng = np.random.default_rng(42)
    order = rng.permutation(len(points))
    for _ in range(12):
        grid = np.floor((points-lo)/step)
        grid = np.clip(grid,-2**30,2**30).astype(np.int32)
        _,idx = np.unique(grid[order],axis=0,return_index=True)
        ids = order[idx]
        if len(ids) <= cap:
            return points[ids],colors[ids]
        step *= 1.35
    ids = rng.choice(ids,cap,replace=False)
    return points[ids],colors[ids]

def reconstruct(args):
    import numpy as np
    import torch
    from huggingface_hub import hf_hub_download
    from vggt_omega.models import VGGTOmega
    from vggt_omega.utils.load_fn import load_and_preprocess_images
    from vggt_omega.utils.pose_enc import encoding_to_camera
    out = Path(args.out)
    files = sorted(Path(args.frames).glob("*.jpg"))
    if not torch.cuda.is_available():
        raise RuntimeError("Enable NVIDIA GPU in molab before reconstruction.")
    gpu = torch.cuda.get_device_properties(0)
    print("GPU",gpu.name,"VRAM GiB",gpu.total_memory/2**30,flush=True)
    try:
        from importlib.metadata import version
        print("VGGT package",version("vggt-omega"),flush=True)
    except Exception:
        pass
    print("PyTorch",torch.__version__,"CUDA",torch.version.cuda,flush=True)
    torch.zeros(1,device="cuda").add_(1)
    checkpoint = args.checkpoint or hf_hub_download(repo_id=HF_REPO,filename=HF_FILE)
    model = VGGTOmega().eval()
    model.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True))
    model = model.to("cuda")
    images = load_and_preprocess_images([str(f) for f in files], image_resolution=args.resolution,
                                        mode="balanced").to("cuda")
    print("Input shape",tuple(images.shape),flush=True)
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    with torch.inference_mode():
        pred = model(images)
        E,K = encoding_to_camera(pred["pose_enc"],pred["images"].shape[-2:])
    print("Inference seconds",round(time.monotonic()-start,2),flush=True)
    peak = torch.cuda.max_memory_allocated()/2**30
    def cpu(t):
        return t.detach().float().cpu().numpy()[0]
    extr, intr = cpu(E),cpu(K)
    # Keep large tensors on GPU until each frame is processed.
    depth, confidence, rgb = pred["depth"][0],pred["depth_conf"][0],pred["images"][0]
    rng = np.random.default_rng(123)
    pp,cc = [],[]
    per_frame = max(1, math.ceil(args.raw_points*2/len(files)))
    for i in range(len(files)):
        d = depth[i].detach().float().cpu().numpy().squeeze()
        conf = confidence[i].detach().float().cpu().numpy().squeeze()
        img = rgb[i].detach().float().cpu().numpy()
        if img.shape[0]==3:
            img = img.transpose(1,2,0)
        xyz = unproject(d,intr[i],extr[i])
        good = np.isfinite(xyz).all(axis=-1) & np.isfinite(conf) & (d>0) & (conf>1e-5)
        if good.any():
            good &= conf >= np.percentile(conf[good],args.confidence)
        # Reject depth discontinuities conservatively (mixed foreground/background).
        if args.edge_filter:
            delta = np.zeros_like(d)
            dy = np.abs(np.diff(d,axis=0))
            dx = np.abs(np.diff(d,axis=1))
            delta[:-1] = np.maximum(delta[:-1],dy)
            delta[1:] = np.maximum(delta[1:],dy)
            delta[:,:-1] = np.maximum(delta[:,:-1],dx)
            delta[:,1:] = np.maximum(delta[:,1:],dx)
            good &= delta <= np.maximum(d,1e-8)*0.08
        ids = np.flatnonzero(good)
        if len(ids)>per_frame:
            ids = rng.choice(ids,per_frame,replace=False)
        pp.append(xyz.reshape(-1,3)[ids].astype(np.float32))
        cc.append(np.clip(img.reshape(-1,3)[ids]*255,0,255).astype(np.uint8))
    del pred, model, images, depth, confidence, rgb
    torch.cuda.empty_cache()
    points, colors = np.concatenate(pp),np.concatenate(cc)
    if len(points)<100:
        raise RuntimeError("Too few valid points. Check input and confidence filter.")
    raw_p,raw_c = spatial_sample(points,colors,args.raw_points)
    lite_p,lite_c = spatial_sample(raw_p,raw_c,args.points)
    # Both clouds share the same coordinates; no fake automatic metric scale.
    # Convert initial OpenCV orientation (Y-down, Z-forward) to Z-up approximation.
    def orient(p):
        return np.ascontiguousarray(p[:,[0,2,1]] * np.array([1,1,-1],dtype=np.float32))
    raw_p,lite_p = orient(raw_p),orient(lite_p)
    ply_write(out/"FBS_room_raw.ply",raw_p,raw_c)
    ply_write(out/"FBS_room.ply",lite_p,lite_c)
    np.savez(out/"points_for_blender.npz",points=lite_p,colors=lite_c)
    report = {"frames":len(files),"resolution":args.resolution,
              "confidence_percentile":args.confidence,"depth_edge_filter":args.edge_filter,
              "raw_points":len(raw_p),"blender_points":len(lite_p),"gpu":gpu.name,
              "peak_allocated_gib":peak,"torch":torch.__version__,
              "units":"uncalibrated model units; orientation approximate",
              "scale_applied":False,
              "upstream_commit":subprocess.check_output(["git","-C",str(Path(args.upstream)),"rev-parse","HEAD"],text=True).strip() if args.upstream else "unknown"}
    (out/"reconstruction.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(report,flush=True)

def publish(out, remote):
    if not remote:
        return
    fs = drive_fs()
    folder = remote.rstrip("/")+"/"+out.name
    fs.makedirs(folder,exist_ok=True)
    for p in sorted(out.iterdir()):
        if p.is_file() and p.suffix in {".ply",".blend",".json",".txt",".zip"}:
            fs.put_file(str(p),folder+"/"+p.name)

def run(args):
    root = Path(args.cache).expanduser().resolve()
    root.mkdir(parents=True,exist_ok=True)
    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True,exist_ok=False)
    work = root / "runs" / out.name
    work.mkdir(parents=True,exist_ok=True)
    logpath = out/"run_log.txt"
    os.environ["FBS_LOG_FILE"] = str(logpath)
    try:
        # All child stdout and stderr are kept in a private local run log.
        with logpath.open("a",encoding="utf-8",buffering=1) as log:
            def child(a):
                print("+", " ".join(map(str,a)),flush=True)
                log.write("+ "+" ".join(map(str,a))+"\n")
                proc = subprocess.Popen(list(map(str,a)),stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,text=True,bufsize=1)
                for line in proc.stdout:
                    print(line,end="",flush=True)
                    log.write(line)
                if proc.wait():
                    raise RuntimeError("Stage failed; see run_log.txt")
            log.write("Code revision: "+args.revision+"\n")
            print("Preparing reconstruction environment",flush=True)
            py = environment(root,"recon")
            files = inputs_from(args.local,args.remote_input,work/"inputs")
            manifest = work/"inputs.json"
            manifest.write_text(json.dumps([str(p) for p in files]),encoding="utf-8")
            script = Path(__file__).resolve()
            frames = work/"frames"
            child([py,script,"frames","--manifest",manifest,"--frames",frames,"--limit",args.limit])
            child([py,script,"infer","--frames",frames,"--out",out,
                   "--resolution",args.resolution,"--confidence",args.confidence,
                   "--raw-points",args.raw_points,"--points",args.points,
                   "--checkpoint",args.checkpoint,"--upstream",root/"vggt-omega"]+(["--edge-filter"] if args.edge_filter else []))
            if args.blend:
                try:
                    bpy = environment(root,"blender")
                    child([bpy,script.parent/"export_blender.py",out])
                except Exception:
                    log.write("BLENDER EXPORT FAILED; PLY is available.\n"+traceback.format_exc())
                    print("Blender export failed; PLY output is preserved.",flush=True)
            status = {"status":"complete" if not args.blend or (out/"FBS_room.blend").exists() else "partial",
                      "revision":args.revision}
            (out/"status.json").write_text(json.dumps(status,indent=2))
    except Exception:
        with logpath.open("a",encoding="utf-8") as log:
            log.write(traceback.format_exc())
        (out/"status.json").write_text(json.dumps({"status":"failed","revision":args.revision}))
        raise
    finally:
        os.environ.pop("FBS_LOG_FILE",None)
        try:
            publish(out,args.remote_output)
        except Exception:
            with logpath.open("a",encoding="utf-8") as log:
                log.write("DRIVE EXPORT FAILED\n"+traceback.format_exc())
            (out/"drive_export_failed.txt").write_text("Google Drive export did not complete. See run_log.txt.",encoding="utf-8")
            print("Drive export failed; download from local output folder before session ends.",flush=True)

def main():
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(dest="action",required=True)
    f = sp.add_parser("frames")
    f.add_argument("--manifest",required=True); f.add_argument("--frames",required=True)
    f.add_argument("--limit",type=int,default=100)
    i = sp.add_parser("infer")
    i.add_argument("--frames",required=True); i.add_argument("--out",required=True)
    i.add_argument("--resolution",type=int,default=512)
    i.add_argument("--confidence",type=float,default=20)
    i.add_argument("--raw-points",type=int,default=3000000)
    i.add_argument("--points",type=int,default=750000)
    i.add_argument("--checkpoint",default="")
    i.add_argument("--upstream",default="")
    i.add_argument("--edge-filter",action="store_true")
    r = sp.add_parser("run")
    r.add_argument("--local",default=""); r.add_argument("--remote-input",default="")
    r.add_argument("--remote-output",default=""); r.add_argument("--out",required=True)
    r.add_argument("--cache",required=True); r.add_argument("--revision",default="unknown")
    r.add_argument("--limit",type=int,default=100); r.add_argument("--resolution",type=int,default=512)
    r.add_argument("--confidence",type=float,default=20)
    r.add_argument("--raw-points",type=int,default=3000000); r.add_argument("--points",type=int,default=750000)
    r.add_argument("--checkpoint",default=""); r.add_argument("--edge-filter",action="store_true")
    r.add_argument("--blend",action="store_true")
    a = p.parse_args()
    if a.action=="frames":
        extract_frames([Path(x) for x in json.loads(Path(a.manifest).read_text())],Path(a.frames),a.limit)
    elif a.action=="infer":
        reconstruct(a)
    else:
        if not 3 <= a.limit <= 500 or not 0 <= a.confidence < 100 or not 100 <= a.points <= a.raw_points <= 10000000:
            p.error("Invalid reconstruction settings")
        run(a)

if __name__=="__main__":
    main()
